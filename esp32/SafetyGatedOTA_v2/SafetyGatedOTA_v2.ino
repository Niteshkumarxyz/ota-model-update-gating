/*
  SafetyGatedOTA_v2.ino - on-device experiment for safety-gated AI model updates, version 2 (ESP32-S3, Arduino core)

  For each release in releases.txt (served by ota_server.py on the laptop) the update agent:
    1. checks the HMAC-SHA256 tag of the release metadata (authenticity),
    2. skips releases that the cloud release gate rejected,
    3. rejects any version that is not newer than the persistent anti-rollback counter (replay protection),
    4. downloads the model blob into the inactive A/B slot on LittleFS while hashing it (SHA-256),
    5. rejects the blob if size or SHA-256 differ from the signed metadata,
    6. activates the candidate and runs a two-part acceptance test:
         a) accuracy on 100 embedded GTSRB test images (as in version 1),
         b) recall on 60 embedded images of the five safety-critical classes (new),
    7. commits it (anti-rollback counter := version) or rolls back to the previous model kept on flash.
  Test hook: a release whose model name starts with 'D' is interrupted once per repetition by a software reset when
  half of the file has been written, emulating a power loss during download. After the reset the agent restores the
  committed model from flash, verifies its hash and resumes the release list where it stopped.
  Every step is timed with esp_timer (microseconds) and logged as CSV lines (UPD, INF, MEM, BOOT, INTR), which are also
  POSTed to the laptop server.
*/
#include <Arduino.h>
#include <stdarg.h>
#include <WiFi.h>
#include <HTTPClient.h>
#include <LittleFS.h>
#include "mbedtls/md.h"
#include "esp_timer.h"
#include "config.h"
#include "exp_config.h"
#include "sg_cnn.h"
#include "selftest_data.h"
#include "crit_data.h"

struct Release { int rep; int version; String model; String file; uint32_t size; String sha; String gate; String mac; };
struct Prev { char slot; int ver; char sha[65]; float acc, crit; };

static sg_model_t g_active;
static bool  g_has_active = false;
static int   g_active_version = 0;
static char  g_active_slot = 'B';
static float g_active_acc = 0.0f, g_active_crit = 0.0f;
static char  g_active_sha[65] = {0};
static int   g_counter = 0;                 /* anti-rollback counter: highest committed version */
static int   g_rep = 1;
static String g_log;

static void elog(const char *fmt, ...) {
  char buf[512];
  va_list ap; va_start(ap, fmt); vsnprintf(buf, sizeof(buf), fmt, ap); va_end(ap);
  Serial.print(buf); g_log += buf;
}

static void flush_log() {
  if (g_log.length() == 0 || WiFi.status() != WL_CONNECTED) return;
  HTTPClient http; WiFiClient client;
  String url = String("http://") + SERVER_IP + ":" + String(SERVER_PORT) + "/log";
  if (!http.begin(client, url)) return;
  http.addHeader("Content-Type", "text/plain");
  int code = http.POST(g_log);
  http.end();
  if (code == 200) g_log = "";
}

static inline int64_t now_us() { return esp_timer_get_time(); }

static void to_hex(const uint8_t *in, size_t n, char *out) {
  static const char *h = "0123456789abcdef";
  for (size_t i = 0; i < n; i++) { out[2 * i] = h[in[i] >> 4]; out[2 * i + 1] = h[in[i] & 15]; }
  out[2 * n] = 0;
}

static void print_mem(const char *stage) {
  elog("MEM,%s,free,%u,min_free,%u,max_alloc,%u\n", stage, (unsigned)ESP.getFreeHeap(),
       (unsigned)ESP.getMinFreeHeap(), (unsigned)ESP.getMaxAllocHeap());
}

static void sha256_buf(const uint8_t *buf, size_t n, uint8_t out[32]) {
  mbedtls_md_context_t c; mbedtls_md_init(&c);
  mbedtls_md_setup(&c, mbedtls_md_info_from_type(MBEDTLS_MD_SHA256), 0);
  mbedtls_md_starts(&c); mbedtls_md_update(&c, buf, n); mbedtls_md_finish(&c, out); mbedtls_md_free(&c);
}

/* HMAC-SHA256 (RFC 2104) built on the hashing API */
static void hmac_sha256(const uint8_t *key, size_t klen, const uint8_t *msg, size_t mlen, uint8_t out[32]) {
  uint8_t k0[64], ipad[64], opad[64], inner[32];
  memset(k0, 0, sizeof(k0));
  if (klen > 64) sha256_buf(key, klen, k0); else memcpy(k0, key, klen);
  for (int i = 0; i < 64; i++) { ipad[i] = k0[i] ^ 0x36; opad[i] = k0[i] ^ 0x5c; }
  mbedtls_md_context_t c; mbedtls_md_init(&c);
  mbedtls_md_setup(&c, mbedtls_md_info_from_type(MBEDTLS_MD_SHA256), 0);
  mbedtls_md_starts(&c); mbedtls_md_update(&c, ipad, 64); mbedtls_md_update(&c, msg, mlen); mbedtls_md_finish(&c, inner);
  mbedtls_md_starts(&c); mbedtls_md_update(&c, opad, 64); mbedtls_md_update(&c, inner, 32); mbedtls_md_finish(&c, out);
  mbedtls_md_free(&c);
}

static bool hmac_ok(const String &msg, const String &expected_hex) {
  uint8_t mac[32]; char hx[65];
  hmac_sha256((const uint8_t *)HMAC_KEY, strlen(HMAC_KEY), (const uint8_t *)msg.c_str(), msg.length(), mac);
  to_hex(mac, 32, hx);
  return expected_hex.equalsIgnoreCase(hx);
}

static int load_model_file(const char *path, sg_model_t *m, char *hex_out) {
  File f = LittleFS.open(path, "r");
  if (!f) return -10;
  size_t n = f.size();
  uint8_t *buf = (uint8_t *)malloc(n);
  if (!buf) { f.close(); return -11; }
  size_t got = f.read(buf, n); f.close();
  if (got != n) { free(buf); return -12; }
  if (hex_out) { uint8_t d[32]; sha256_buf(buf, n, d); to_hex(d, 32, hex_out); }
  int rc = sg_load(m, buf, n);
  free(buf);
  return rc;
}

/* ---------- persistent state (written atomically: temp file + rename) ---------- */
static void write_file_atomic(const char *path, const String &body) {
  String tmp = String(path) + ".tmp";
  File f = LittleFS.open(tmp, "w"); if (!f) return;
  f.print(body); f.close();
  LittleFS.remove(path); LittleFS.rename(tmp, path);
}

static void save_state(bool pending, const Prev &p) {
  char b[400];
  snprintf(b, sizeof(b), "%c,%d,%s,%.4f,%.4f,%d,%c,%d,%s,%.4f,%.4f,%d\n", g_active_slot, g_active_version,
           g_active_sha[0] ? g_active_sha : "-", (double)g_active_acc, (double)g_active_crit, pending ? 1 : 0,
           p.slot, p.ver, p.sha[0] ? p.sha : "-", (double)p.acc, (double)p.crit, g_counter);
  write_file_atomic("/state.txt", String(b));
}

static void save_progress(int rep, int idx) { write_file_atomic("/prog.txt", String(rep) + "," + String(idx) + "\n"); }

static bool read_line(const char *path, String &out) {
  File f = LittleFS.open(path, "r"); if (!f) return false;
  out = f.readStringUntil('\n'); f.close(); out.trim(); return out.length() > 0;
}

static int split_csv(const String &line, String *f, int maxf) {
  int k = 0, p = 0;
  while (k < maxf) {
    int q = line.indexOf(',', p);
    if (q < 0) { f[k++] = line.substring(p); break; }
    f[k++] = line.substring(p, q); p = q + 1;
  }
  return k;
}

/* After a reset: reload the committed model (or the previous one if an activation was pending) and verify its hash. */
static void restore_after_reset(int64_t t_boot) {
  String s; String f[12];
  if (!read_line("/state.txt", s) || split_csv(s, f, 12) < 12) { elog("BOOT,%d,no_state\n", g_rep); return; }
  bool pending = f[5].toInt() == 1;
  char slot = pending ? f[6][0] : f[0][0];
  int ver = pending ? f[7].toInt() : f[1].toInt();
  String sha = pending ? f[8] : f[2];
  float acc = pending ? f[9].toFloat() : f[3].toFloat();
  float crit = pending ? f[10].toFloat() : f[4].toFloat();
  g_counter = f[11].toInt();
  char path[16]; snprintf(path, sizeof(path), "/slot_%c.bin", slot);
  char other[16]; snprintf(other, sizeof(other), "/slot_%c.bin", slot == 'A' ? 'B' : 'A');
  bool partial = LittleFS.exists(other);
  int64_t a = now_us();
  char hx[65] = {0};
  int rc = load_model_file(path, &g_active, hx);
  bool ok = (rc == 0) && sha.equalsIgnoreCase(hx);
  int64_t t_restore = now_us() - a;
  if (partial) LittleFS.remove(other);                 /* discard the incomplete download in the inactive slot */
  g_has_active = ok; g_active_slot = slot; g_active_version = ver; g_active_acc = acc; g_active_crit = crit;
  strncpy(g_active_sha, sha.c_str(), 64); g_active_sha[64] = 0;
  Prev none = {slot, ver, "", acc, crit}; strcpy(none.sha, g_active_sha);
  save_state(false, none);
  elog("BOOT,%d,restored,%c,%d,%s,%d,%lld,%lld,%d,%d\n", g_rep, slot, ver, ok ? "hash_ok" : "hash_bad", pending ? 1 : 0,
       (long long)t_restore, (long long)(now_us() - t_boot), partial ? 1 : 0, g_counter);
}

/* ---------- acceptance test ---------- */
static float run_set(const sg_model_t *m, int n, const uint8_t (*img)[1024], const uint8_t *lbl, int64_t *t_us) {
  float logits[SG_K]; int correct = 0;
  int64_t a = now_us();
  for (int i = 0; i < n; i++) {
    if (sg_infer(m, img[i], logits, NULL) == lbl[i]) correct++;
    if ((i % 10) == 9) yield();
  }
  *t_us = now_us() - a;
  return (float)correct / n;
}

static void bench(int rep, int version) {
  static uint32_t t[ST_N]; float logits[SG_K];
  for (int i = 0; i < ST_N; i++) {
    int64_t a = now_us(); sg_infer(&g_active, ST_IMG[i], logits, NULL); t[i] = (uint32_t)(now_us() - a);
    if ((i % 10) == 9) yield();
  }
  for (int i = 1; i < ST_N; i++) { uint32_t v = t[i]; int j = i - 1; while (j >= 0 && t[j] > v) { t[j + 1] = t[j]; j--; } t[j + 1] = v; }
  uint64_t sum = 0; for (int i = 0; i < ST_N; i++) sum += t[i];
  elog("INF,%d,%d,%d,%.1f,%u,%u,%u,%u\n", rep, version, ST_N, (double)sum / ST_N,
       (unsigned)t[0], (unsigned)t[ST_N / 2], (unsigned)t[(ST_N * 95) / 100 - 1], (unsigned)t[ST_N - 1]);
}

/* returns 0 ok, <0 error, 1 = interrupted (never returns: the device resets) */
static int download_file(const Release &r, const char *path, uint8_t digest[32], bool interrupt,
                         int64_t *t_net, int64_t *t_hash, int64_t *t_write, uint32_t *bytes) {
  HTTPClient http; WiFiClient client;
  *t_net = 0; *t_hash = 0; *t_write = 0; *bytes = 0;
  String url = String("http://") + SERVER_IP + ":" + String(SERVER_PORT) + r.file;
  int64_t a = now_us();
  if (!http.begin(client, url)) return -1;
  int code = http.GET();
  if (code != HTTP_CODE_OK) { http.end(); return -2; }
  int len = http.getSize();
  WiFiClient *s = http.getStreamPtr();
  *t_net += now_us() - a;
  File f = LittleFS.open(path, "w");
  if (!f) { http.end(); return -3; }
  mbedtls_md_context_t c; mbedtls_md_init(&c);
  mbedtls_md_setup(&c, mbedtls_md_info_from_type(MBEDTLS_MD_SHA256), 0);
  mbedtls_md_starts(&c);
  static uint8_t buf[2048];
  int64_t deadline = now_us() + 20000000LL;
  while (len < 0 || *bytes < (uint32_t)len) {
    a = now_us();
    int avail = s->available();
    if (avail > 0) {
      size_t want = ((size_t)avail < sizeof(buf)) ? (size_t)avail : sizeof(buf);
      size_t rd = s->readBytes(buf, want);
      int64_t b = now_us(); *t_net += b - a;
      if (rd > 0) {
        mbedtls_md_update(&c, buf, rd);
        int64_t c2 = now_us(); *t_hash += c2 - b;
        f.write(buf, rd); *t_write += now_us() - c2; *bytes += rd;
        if (interrupt && *bytes >= r.size / 2) {
          f.flush();
          write_file_atomic((String("/intr_") + String(r.rep) + ".done").c_str(), "1\n");
          elog("INTR,%d,%d,%s,%u,%u\n", r.rep, r.version, r.model.c_str(), (unsigned)*bytes, (unsigned)r.size);
          flush_log();
          delay(50);
          esp_restart();                                   /* emulated power loss: file left open, mid-write */
        }
      }
    } else {
      if (!http.connected()) break;
      delay(1); *t_net += now_us() - a;
    }
    if (now_us() > deadline) break;
  }
  mbedtls_md_finish(&c, digest); mbedtls_md_free(&c);
  f.close(); http.end();
  return (len >= 0 && *bytes != (uint32_t)len) ? -4 : 0;
}

static void process_release(const Release &r) {
  int64_t T0 = now_us();
  int64_t t_auth = 0, t_dl = 0, t_net = 0, t_hash = 0, t_write = 0, t_load = 0, t_act = 0, t_st = 0, t_ct = 0, t_rb = 0;
  float acc = -1.0f, crit = -1.0f; int acc_ok = -1, crit_ok = -1; uint32_t bytes = 0; const char *result = "";
  int64_t a = now_us();
  String msg = String(r.version) + "|" + r.model + "|" + r.file + "|" + String(r.size) + "|" + r.sha + "|" + r.gate;
  bool auth = hmac_ok(msg, r.mac);
  t_auth = now_us() - a;
  if (!auth) {
    result = "AUTH_FAIL_REJECTED";
  } else if (r.gate != "approved") {
    result = "GATE_REJECTED_SKIPPED";
  } else if (r.version <= g_counter) {
    result = "ANTI_ROLLBACK_REJECTED";
  } else {
    char slot = (g_active_slot == 'A') ? 'B' : 'A';
    char path[16], prev_path[16];
    snprintf(path, sizeof(path), "/slot_%c.bin", slot);
    snprintf(prev_path, sizeof(prev_path), "/slot_%c.bin", g_active_slot);
    bool interrupt = r.model.startsWith("D") && !LittleFS.exists((String("/intr_") + String(r.rep) + ".done").c_str());
    uint8_t dg[32]; char dhex[65];
    a = now_us();
    int rc = download_file(r, path, dg, interrupt, &t_net, &t_hash, &t_write, &bytes);
    t_dl = now_us() - a;
    to_hex(dg, 32, dhex);
    if (rc != 0) {
      result = "DOWNLOAD_FAIL"; LittleFS.remove(path);
    } else if (bytes != r.size || !r.sha.equalsIgnoreCase(dhex)) {
      result = "HASH_MISMATCH_REJECTED"; LittleFS.remove(path);
    } else {
      sg_model_t cand;
      a = now_us(); rc = load_model_file(path, &cand, NULL); t_load = now_us() - a;
      if (rc != 0) {
        result = "LOAD_FAIL"; LittleFS.remove(path);
      } else {
        Prev p = {g_active_slot, g_active_version, "", g_active_acc, g_active_crit}; strcpy(p.sha, g_active_sha);
        bool had_prev = g_has_active;
        a = now_us();
        if (g_has_active) sg_free(&g_active);
        g_active = cand; g_has_active = true; g_active_slot = slot; g_active_version = r.version; strcpy(g_active_sha, dhex);
        save_state(true, p);
        t_act = now_us() - a;
        acc = run_set(&g_active, ST_N, ST_IMG, ST_LBL, &t_st);
        crit = run_set(&g_active, CT_N, CT_IMG, CT_LBL, &t_ct);
        float need_acc = had_prev ? fmaxf(ST_MIN_ACC, p.acc - ST_MAX_DROP) : ST_MIN_ACC;
        float need_crit = had_prev ? fmaxf(CT_MIN, p.crit - CT_MAX_DROP) : CT_MIN;
        acc_ok = acc >= need_acc; crit_ok = crit >= need_crit;
        if (acc_ok && crit_ok) {
          g_active_acc = acc; g_active_crit = crit; g_counter = r.version;
          save_state(false, p);
          result = "INSTALLED";
        } else if (had_prev) {
          a = now_us();
          sg_free(&g_active);
          char hx[65] = {0};
          int rc2 = load_model_file(prev_path, &g_active, hx);
          bool ok = (rc2 == 0) && (strcmp(hx, p.sha) == 0);
          g_active_slot = p.slot; g_active_version = p.ver; g_active_acc = p.acc; g_active_crit = p.crit; strcpy(g_active_sha, p.sha);
          save_state(false, p);
          t_rb = now_us() - a;
          LittleFS.remove(path);
          g_has_active = ok;
          result = !ok ? "ROLLBACK_ERROR" : (!acc_ok && !crit_ok) ? "BOTH_TESTS_FAIL_ROLLED_BACK"
                 : (!acc_ok ? "ACC_TEST_FAIL_ROLLED_BACK" : "CRIT_TEST_FAIL_ROLLED_BACK");
        } else {
          sg_free(&g_active); g_has_active = false; g_active_version = 0; g_active_sha[0] = 0;
          LittleFS.remove(path);
          result = "TEST_FAIL_NO_PREVIOUS";
        }
      }
    }
  }
  long long total = (long long)(now_us() - T0);
  elog("UPD,%d,%d,%s,%s,%s,%lld,%lld,%lld,%lld,%lld,%lld,%lld,%lld,%lld,%lld,%.3f,%.3f,%u,%d,%lld,%d,%d,%d\n",
       r.rep, r.version, r.model.c_str(), r.gate.c_str(), result, total,
       (long long)t_auth, (long long)t_dl, (long long)t_net, (long long)t_hash, (long long)t_write,
       (long long)t_load, (long long)t_act, (long long)t_st, (long long)t_rb,
       (double)acc, (double)crit, (unsigned)bytes, g_active_version, (long long)t_ct, acc_ok, crit_ok, g_counter);
  if (strcmp(result, "INSTALLED") == 0) bench(r.rep, r.version);
  flush_log();
}

static int fetch_releases(Release *out, int maxn) {
  HTTPClient http; WiFiClient client;
  String url = String("http://") + SERVER_IP + ":" + String(SERVER_PORT) + "/releases.txt";
  if (!http.begin(client, url)) return -1;
  int code = http.GET();
  if (code != HTTP_CODE_OK) { elog("ERR,releases_http,%d\n", code); http.end(); return -2; }
  String body = http.getString(); http.end();
  int n = 0, start = 0;
  while (start < (int)body.length() && n < maxn) {
    int end = body.indexOf('\n', start); if (end < 0) end = body.length();
    String line = body.substring(start, end); line.trim(); start = end + 1;
    if (line.length() == 0 || line[0] == '#') continue;
    String f[8];
    if (split_csv(line, f, 8) < 8) continue;
    out[n].rep = f[0].toInt(); out[n].version = f[1].toInt(); out[n].model = f[2]; out[n].file = f[3];
    out[n].size = (uint32_t)f[4].toInt(); out[n].sha = f[5]; out[n].gate = f[6]; out[n].mac = f[7];
    n++;
  }
  return n;
}

void setup() {
  int64_t t_boot = now_us();
  Serial.begin(115200);
  delay(1500);
  if (!LittleFS.begin(true)) { Serial.println("ERR,littlefs_mount"); return; }
  String prog; int start_idx = 0; bool resumed = false;
  if (read_line("/prog.txt", prog)) {
    String f[2];
    if (split_csv(prog, f, 2) == 2) { g_rep = f[0].toInt(); start_idx = f[1].toInt(); resumed = true; }
  }
  if (!resumed) elog("=== SAFETY-GATED OTA EXPERIMENT V2 START ===\n");
  elog("INFO,chip,%s,rev,%d,cores,%d,cpu_mhz,%d,flash_mb,%u,sdk,%s,payload_bytes,%u,selftest_n,%d,crit_n,%d,resumed,%d\n",
       ESP.getChipModel(), (int)ESP.getChipRevision(), (int)ESP.getChipCores(), (int)ESP.getCpuFreqMHz(),
       (unsigned)(ESP.getFlashChipSize() / (1024 * 1024)), ESP.getSdkVersion(), (unsigned)sg_payload_bytes(), ST_N, CT_N,
       resumed ? 1 : 0);
  if (resumed) restore_after_reset(t_boot);
  print_mem("boot");
  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, WIFI_PASS);
  int64_t a = now_us();
  while (WiFi.status() != WL_CONNECTED) {
    delay(250);
    if (now_us() - a > 30000000LL) { Serial.println("ERR,wifi_timeout (check WIFI_SSID/WIFI_PASS, 2.4 GHz)"); return; }
  }
  elog("NET,ip,%s,rssi,%d,connect_ms,%lld\n", WiFi.localIP().toString().c_str(), (int)WiFi.RSSI(), (long long)((now_us() - a) / 1000));
  flush_log();
  static Release rel[96];
  int n = fetch_releases(rel, 96);
  elog("INFO,releases,%d\n", n);
  if (n <= 0) { Serial.println("ERR,no_releases (is ota_server.py running? is SERVER_IP right?)"); flush_log(); return; }
  for (int rep = g_rep; rep <= N_REP; rep++) {
    g_rep = rep;
    int idx0 = (resumed && rep == g_rep) ? start_idx : 0;
    if (idx0 == 0) {
      if (g_has_active) sg_free(&g_active);
      g_has_active = false; g_active_version = 0; g_active_slot = 'B'; g_active_acc = 0.0f; g_active_crit = 0.0f;
      g_active_sha[0] = 0; g_counter = 0;
      LittleFS.remove("/slot_A.bin"); LittleFS.remove("/slot_B.bin"); LittleFS.remove("/state.txt");
      LittleFS.remove((String("/intr_") + String(rep) + ".done").c_str());
      elog("REP,%d,start\n", rep);
    }
    int k = 0;
    for (int i = 0; i < n; i++) {
      if (rel[i].rep != rep) continue;
      if (k >= idx0) { save_progress(rep, k); process_release(rel[i]); }
      k++;
    }
    resumed = false;
    save_progress(rep + 1, 0);
    print_mem("rep_end");
  }
  LittleFS.remove("/prog.txt");
  elog("=== END OF LOG ===\n");
  flush_log();
}

void loop() { delay(1000); }
