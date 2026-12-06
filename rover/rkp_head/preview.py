#!/usr/bin/env python3
"""Preview the RKP head phone UI on a laptop, without the ESP32-S3.

It serves the *actual* HTML embedded in ``rkp_head/rkp_head.ino`` and fakes the
same JSON API, so you can check the layout, joystick and buttons before
flashing.

    python preview.py                # http://127.0.0.1:8091/
    python preview.py --mode dc      # preview the DC/H-bridge variant
    python preview.py --host 0.0.0.0 # open it on your phone (same Wi-Fi)

The simulation is deliberately simple: joystick moves at the configured
degrees/second, absolute moves ramp straight to the target.
"""
import argparse
import json
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

HERE = Path(__file__).resolve().parent
INO = HERE / "rkp_head.ino"
START = time.time()
LOCK = threading.Lock()
JOG = [0.0, 0.0]


def extract_html():
    src = INO.read_text(encoding="utf-8")
    try:
        return src.split('R"rawliteral(', 1)[1].split(')rawliteral";', 1)[0]
    except IndexError:
        raise SystemExit(f"no embedded HTML found in {INO}")


HTML = extract_html()
MODE = "stepper"
AXES = [
    {"name": "pan", "deg": 0.0, "target": 0.0, "min": -90.0, "max": 90.0, "maxspeed": 90.0},
    {"name": "tilt", "deg": 0.0, "target": 0.0, "min": -45.0, "max": 45.0, "maxspeed": 60.0},
]


def clamp(v, lo, hi):
    return lo if v < lo else hi if v > hi else v


def simulate():
    last = time.time()
    while True:
        time.sleep(0.02)
        now = time.time()
        dt = min(0.05, now - last)
        last = now
        with LOCK:
            for i, a in enumerate(AXES):
                v = JOG[i] * a["maxspeed"]
                if abs(v) > 0.01:
                    a["deg"] = clamp(a["deg"] + v * dt, a["min"], a["max"])
                    a["target"] = a["deg"]
                else:
                    d = a["target"] - a["deg"]
                    if abs(d) > 0.02:
                        step = min(abs(d), a["maxspeed"] * dt)
                        a["deg"] += step if d > 0 else -step


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send_body(self, code, body, ctype="application/json"):
        raw = body.encode("utf-8") if isinstance(body, str) else body
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        url = urlparse(self.path)
        path, q = url.path, parse_qs(url.query)

        if path in ("/", "/index.html"):
            return self.send_body(200, HTML, "text/html; charset=utf-8")
        if path == "/favicon.ico":
            return self.send_body(204, b"", "text/plain")

        if path == "/api/state":
            with LOCK:
                axes = []
                for i, a in enumerate(AXES):
                    if MODE == "stepper":
                        axes.append({
                            "name": a["name"],
                            "deg": round(a["deg"], 2),
                            "target": round(a["target"], 2),
                            "min": a["min"],
                            "max": a["max"],
                            "moving": abs(a["deg"] - a["target"]) > 0.05 or JOG[i] != 0,
                        })
                    else:
                        axes.append({"name": a["name"], "dutyPct": round(JOG[i] * 100.0, 1)})
                body = {
                    "mode": MODE,
                    "ip": self.headers.get("Host", "127.0.0.1"),
                    "ssid": "PREVIEW",
                    "uptime": int(time.time() - START),
                    "axes": axes,
                }
            return self.send_body(200, json.dumps(body))

        if path == "/api/jog":
            with LOCK:
                for i, key in enumerate(("pan", "tilt")):
                    if key in q:
                        v = clamp(float(q[key][0]), -1.0, 1.0)
                        if abs(v) < 0.08:
                            JOG[i] = 0.0
                            AXES[i]["target"] = AXES[i]["deg"]
                        else:
                            JOG[i] = v
            return self.send_body(200, "ok", "text/plain")

        if path in ("/api/goto", "/api/center") and MODE != "stepper":
            return self.send_body(400, "needs steppers", "text/plain")

        if path == "/api/goto" and MODE == "stepper":
            with LOCK:
                for i, key in enumerate(("pan", "tilt")):
                    if key in q:
                        JOG[i] = 0.0
                        AXES[i]["target"] = clamp(float(q[key][0]), AXES[i]["min"], AXES[i]["max"])
            return self.send_body(200, "ok", "text/plain")

        if path == "/api/center" and MODE == "stepper":
            with LOCK:
                for i, a in enumerate(AXES):
                    JOG[i] = 0.0
                    a["target"] = 0.0
            return self.send_body(200, "ok", "text/plain")

        if path == "/api/stop":
            with LOCK:
                for i, a in enumerate(AXES):
                    JOG[i] = 0.0
                    a["target"] = a["deg"]
            return self.send_body(200, "ok", "text/plain")

        self.send_body(404, "not found", "text/plain")


def lan_ip():
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except OSError:
        return "127.0.0.1"


def main():
    global MODE
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8091)
    ap.add_argument("--mode", choices=("stepper", "dc"), default="stepper")
    args = ap.parse_args()
    MODE = args.mode

    threading.Thread(target=simulate, daemon=True).start()
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    shown = lan_ip() if args.host == "0.0.0.0" else args.host
    print(f"RKP head preview ({MODE}) -> http://{shown}:{args.port}/")
    if args.host == "0.0.0.0":
        print("Open that URL on your phone (same Wi-Fi). Ctrl+C to stop.")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nbye")


if __name__ == "__main__":
    main()
