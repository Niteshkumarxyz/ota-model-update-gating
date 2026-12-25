"""Laptop-side release server for the ESP32 experiment (Python 3, standard library only).

usage:  python ota_server.py            (serves ./www on port 8765; python ota_server.py PORT for another port)
Keep this window open while the ESP32 runs. Every request is printed with a timestamp.
"""
import http.server, os, socket, socketserver, sys, datetime, threading

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8765  # 8000 is taken on some laptops
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "www")


def local_ips():
    ips = set()
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); s.connect(("8.8.8.8", 80)); ips.add(s.getsockname()[0]); s.close()
    except OSError:
        pass
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ips.add(info[4][0])
    except OSError:
        pass
    return sorted(ip for ip in ips if not ip.startswith("127."))


LOG_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "esp32_log.txt")
_lock = threading.Lock()


class Handler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *a, **k):
        super().__init__(*a, directory=ROOT, **k)

    def do_POST(self):
        """The ESP32 posts its result lines to /log; they are appended to esp32_log.txt."""
        if self.path != "/log":
            self.send_response(404); self.end_headers(); return
        n = int(self.headers.get("Content-Length", "0") or 0)
        body = self.rfile.read(n).decode("utf-8", "replace")
        with _lock:
            with open(LOG_FILE, "a", encoding="utf-8") as f:
                f.write(body)
        sys.stdout.write(body); sys.stdout.flush()
        self.send_response(200); self.send_header("Content-Type", "text/plain"); self.end_headers()
        self.wfile.write(b"ok")

    def log_message(self, fmt, *args):
        ts = datetime.datetime.now().strftime("%H:%M:%S.%f")[:-3]
        sys.stdout.write(f"[{ts}] {self.client_address[0]} {fmt % args}\n"); sys.stdout.flush()


if __name__ == "__main__":
    if not os.path.exists(os.path.join(ROOT, "releases.txt")):
        sys.exit("www/releases.txt not found - run this script from the 'server' folder of the kit")
    ips = local_ips()
    print("Serving", ROOT, "on port", PORT)
    print("Put ONE of these laptop IP addresses in config.h as SERVER_IP:", ", ".join(ips) or "(check ipconfig / ifconfig)")
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "server_info.txt"), "w") as f:
        f.write("started " + datetime.datetime.now().isoformat() + "\nips " + " ".join(ips) + "\n")
    socketserver.TCPServer.allow_reuse_address = True
    with socketserver.ThreadingTCPServer(("0.0.0.0", PORT), Handler) as httpd:
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("stopped")
