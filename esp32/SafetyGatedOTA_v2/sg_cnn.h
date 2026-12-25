/* sg_cnn.h - plain-C inference for the safety-gated traffic-sign CNN.
 * Architecture (must match fl_sim.Net): input 1x32x32 in [0,1]
 *   conv3x3(1->16)+ReLU+maxpool2 -> conv3x3(16->32)+ReLU+maxpool2 -> conv3x3(32->32)+ReLU+maxpool2
 *   -> dense(512->32)+ReLU -> dense(32->43)
 * Weights are int8 with one float32 scale per output channel (weight = q * scale); activations are float32.
 * Model blob (little-endian): "FLM1" | uint32 model_tag | uint32 payload_bytes |
 *   for each layer (c1, c2, c3, f1, f2): int8 w[out*fan_in] | float32 scale[out] | float32 bias[out]
 */
#ifndef SG_CNN_H
#define SG_CNN_H
#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <stdlib.h>
#include <math.h>

#define SG_C1 16
#define SG_C2 32
#define SG_C3 32
#define SG_HID 32
#define SG_K 43
#define SG_FLAT (SG_C3 * 4 * 4)

typedef struct { int8_t *w; float *s; float *b; int out; int fan_in; } sg_layer_t;
typedef struct { sg_layer_t c1, c2, c3, f1, f2; uint32_t tag; uint8_t *mem; } sg_model_t;

static size_t sg_layer_bytes(int out, int fan_in) { return (size_t)out * (size_t)fan_in + (size_t)out * 8u; }
static size_t sg_payload_bytes(void) {
  return sg_layer_bytes(SG_C1, 9) + sg_layer_bytes(SG_C2, SG_C1 * 9) + sg_layer_bytes(SG_C3, SG_C2 * 9)
       + sg_layer_bytes(SG_HID, SG_FLAT) + sg_layer_bytes(SG_K, SG_HID);
}

static const uint8_t *sg_take(sg_layer_t *L, int out, int fan_in, const uint8_t *p, uint8_t **dst) {
  size_t nw = (size_t)out * (size_t)fan_in;
  L->out = out; L->fan_in = fan_in;
  L->s = (float *)(*dst); memcpy(L->s, p + nw, (size_t)out * 4u); *dst += (size_t)out * 4u;
  L->b = (float *)(*dst); memcpy(L->b, p + nw + (size_t)out * 4u, (size_t)out * 4u); *dst += (size_t)out * 4u;
  L->w = (int8_t *)(*dst); memcpy(L->w, p, nw); *dst += nw;
  { uintptr_t a = (uintptr_t)(*dst); if (a & 3u) *dst += 4u - (a & 3u); }
  return p + nw + (size_t)out * 8u;
}

static void sg_free(sg_model_t *m) { if (m && m->mem) { free(m->mem); } if (m) memset(m, 0, sizeof(*m)); }

/* returns 0 on success, negative on a malformed blob or no memory */
static int sg_load(sg_model_t *m, const uint8_t *blob, size_t len) {
  uint32_t tag, pb; uint8_t *dst; const uint8_t *p;
  if (len < 12u || memcmp(blob, "FLM1", 4) != 0) return -1;
  memcpy(&tag, blob + 4, 4); memcpy(&pb, blob + 8, 4);
  if ((size_t)pb != sg_payload_bytes() || len != 12u + (size_t)pb) return -2;
  memset(m, 0, sizeof(*m));
  m->mem = (uint8_t *)malloc((size_t)pb + 64u);
  if (!m->mem) return -3;
  m->tag = tag; dst = m->mem; p = blob + 12;
  p = sg_take(&m->c1, SG_C1, 9, p, &dst);
  p = sg_take(&m->c2, SG_C2, SG_C1 * 9, p, &dst);
  p = sg_take(&m->c3, SG_C3, SG_C2 * 9, p, &dst);
  p = sg_take(&m->f1, SG_HID, SG_FLAT, p, &dst);
  p = sg_take(&m->f2, SG_K, SG_HID, p, &dst);
  (void)p;
  return 0;
}

/* 3x3 conv (padding 1) + ReLU + 2x2 max-pool, fused. in: C x H x W, out: L->out x H/2 x W/2 */
static void sg_conv_relu_pool(const float *in, int C, int H, int W, const sg_layer_t *L, float *out) {
  int o, py, px, dy, dx, c, ky, kx;
  for (o = 0; o < L->out; o++) {
    const int8_t *wo = L->w + (size_t)o * (size_t)C * 9u;
    const float sc = L->s[o], bias = L->b[o];
    for (py = 0; py < H / 2; py++) {
      for (px = 0; px < W / 2; px++) {
        float best = 0.0f; /* ReLU then max-pool == max(0, conv values) */
        for (dy = 0; dy < 2; dy++) {
          for (dx = 0; dx < 2; dx++) {
            int y = 2 * py + dy, x = 2 * px + dx;
            float acc = 0.0f;
            for (c = 0; c < C; c++) {
              const float *ic = in + (size_t)c * (size_t)H * (size_t)W;
              const int8_t *wc = wo + c * 9;
              for (ky = 0; ky < 3; ky++) {
                int yy = y + ky - 1;
                if (yy < 0 || yy >= H) continue;
                for (kx = 0; kx < 3; kx++) {
                  int xx = x + kx - 1;
                  if (xx < 0 || xx >= W) continue;
                  acc += ic[yy * W + xx] * (float)wc[ky * 3 + kx];
                }
              }
            }
            { float v = acc * sc + bias; if (v > best) best = v; }
          }
        }
        out[(size_t)o * (size_t)(H / 2) * (size_t)(W / 2) + (size_t)py * (size_t)(W / 2) + (size_t)px] = best;
      }
    }
  }
}

static void sg_dense(const float *in, const sg_layer_t *L, float *out, int relu) {
  int o, i;
  for (o = 0; o < L->out; o++) {
    const int8_t *w = L->w + (size_t)o * (size_t)L->fan_in;
    float acc = 0.0f, v;
    for (i = 0; i < L->fan_in; i++) acc += in[i] * (float)w[i];
    v = acc * L->s[o] + L->b[o];
    out[o] = (relu && v < 0.0f) ? 0.0f : v;
  }
}

static float sg_inp[32 * 32];
static float sg_b1[SG_C1 * 16 * 16];
static float sg_b2[SG_C2 * 8 * 8];
static float sg_b3[SG_C3 * 4 * 4];
static float sg_h[SG_HID];

/* img: 32x32 uint8 grayscale (row-major). logits: SG_K floats. msp (optional): max softmax prob. */
static int sg_infer(const sg_model_t *m, const uint8_t *img, float *logits, float *msp) {
  int i, k, best = 0; float mx, sum = 0.0f;
  for (i = 0; i < 32 * 32; i++) sg_inp[i] = (float)img[i] / 255.0f;
  sg_conv_relu_pool(sg_inp, 1, 32, 32, &m->c1, sg_b1);
  sg_conv_relu_pool(sg_b1, SG_C1, 16, 16, &m->c2, sg_b2);
  sg_conv_relu_pool(sg_b2, SG_C2, 8, 8, &m->c3, sg_b3);
  sg_dense(sg_b3, &m->f1, sg_h, 1);
  sg_dense(sg_h, &m->f2, logits, 0);
  mx = logits[0];
  for (k = 1; k < SG_K; k++) if (logits[k] > mx) { mx = logits[k]; best = k; }
  for (k = 0; k < SG_K; k++) sum += expf(logits[k] - mx);
  if (msp) *msp = 1.0f / sum;
  return best;
}
#endif
