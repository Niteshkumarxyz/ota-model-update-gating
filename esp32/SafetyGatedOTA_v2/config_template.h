#pragma once
/* Copy this file to config.h in the same folder and fill in the first three values. */
#define WIFI_SSID   "YOUR_WIFI_NAME"          /* 2.4 GHz Wi-Fi or mobile hotspot */
#define WIFI_PASS   "YOUR_WIFI_PASSWORD"
#define SERVER_IP   "192.168.1.100"           /* laptop IP printed by ota_server.py */
#define SERVER_PORT 8765
/* Demo key shared with the release signer (make_releases.py). Not for production use. */
#define HMAC_KEY    "sg-demo-key-2026-not-for-production"
#define N_REP       5        /* repetitions of the full update sequence */
#define ST_MIN_ACC  0.75f    /* absolute floor of the 100-image accuracy test */
#define ST_MAX_DROP 0.03f    /* allowed accuracy drop versus the model in control */
