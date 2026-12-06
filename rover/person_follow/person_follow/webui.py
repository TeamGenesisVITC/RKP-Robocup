"""HTTP server on port 8099: UI, MJPEG stream, status and control endpoints."""

from __future__ import annotations

import json
import logging
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

from .pipeline import Pipeline

log = logging.getLogger(__name__)


INDEX_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Person Follower</title>
<style>
  :root {
    --bg: #0e1116; --panel: #171c24; --panel2: #1e242e; --line: #2b3341;
    --text: #e7eaf0; --muted: #93a0b4; --accent: #ff9f43; --ok: #4ade80;
    --warn: #fbbf24; --bad: #f87171; --blue: #60a5fa;
  }
  * { box-sizing: border-box; }
  body { margin: 0; background: var(--bg); color: var(--text);
         font: 14px/1.45 "Segoe UI", system-ui, -apple-system, sans-serif; }
  header { display: flex; align-items: center; gap: 14px; flex-wrap: wrap;
           padding: 12px 18px; border-bottom: 1px solid var(--line);
           background: #121720; position: sticky; top: 0; z-index: 5; }
  h1 { font-size: 17px; margin: 0; font-weight: 650; letter-spacing: .2px; }
  h1 small { color: var(--muted); font-weight: 400; margin-left: 6px; font-size: 12px; }
  .chips { display: flex; gap: 7px; flex-wrap: wrap; margin-left: auto; }
  .chip { background: var(--panel2); border: 1px solid var(--line); border-radius: 999px;
          padding: 4px 10px; font-size: 12px; color: var(--muted); white-space: nowrap; }
  .chip b { color: var(--text); font-weight: 600; }
  .chip.ok { border-color: #235c38; } .chip.ok b { color: var(--ok); }
  .chip.warn { border-color: #6b5214; } .chip.warn b { color: var(--warn); }
  .chip.bad { border-color: #6b2525; } .chip.bad b { color: var(--bad); }
  main { display: grid; grid-template-columns: minmax(0, 1fr) 350px;
         gap: 16px; padding: 16px; align-items: start; max-width: 1500px; margin: 0 auto; }
  .viewer { background: var(--panel); border: 1px solid var(--line); border-radius: 12px;
            padding: 10px; min-width: 0; }
  .wrap { position: relative; background: #05070a; border-radius: 8px; overflow: hidden; }
  #stream { display: block; width: 100%; height: auto; cursor: crosshair; }
  .stream-hint { color: var(--muted); font-size: 12px; padding: 8px 4px 2px; }
  .overlay-msg { position: absolute; inset: 0; display: none; place-items: center;
                 background: rgba(8, 10, 14, .72); color: var(--warn);
                 font-weight: 600; letter-spacing: .5px; pointer-events: none; }
  aside { display: flex; flex-direction: column; gap: 12px; min-width: 0; }
  .card { background: var(--panel); border: 1px solid var(--line); border-radius: 12px;
          padding: 12px 13px; }
  .card h2 { margin: 0 0 10px; font-size: 12px; text-transform: uppercase;
             letter-spacing: .9px; color: var(--muted); font-weight: 600; }
  .row { display: flex; justify-content: space-between; gap: 8px; margin: 5px 0; }
  .row span:first-child { color: var(--muted); }
  .row b { font-weight: 600; }
  .pill { border-radius: 999px; padding: 1px 8px; font-size: 12px; background: #222a35; }
  .pill.acquired { background: #3b2a12; color: var(--accent); }
  .pill.lost { background: #402020; color: var(--bad); }
  .pill.none { background: #252c36; color: var(--muted); }
  label { display: block; font-size: 12px; color: var(--muted); margin: 8px 0 4px; }
  input[type=text], input[type=number], select {
    width: 100%; background: #0f141b; color: var(--text); border: 1px solid var(--line);
    border-radius: 7px; padding: 7px 8px; font: inherit; font-size: 13px;
  }
  input[type=range] { width: 100%; accent-color: var(--accent); }
  button { background: var(--panel2); color: var(--text); border: 1px solid var(--line);
           border-radius: 7px; padding: 7px 11px; font: inherit; cursor: pointer; }
  button:hover { border-color: #465268; background: #26303d; }
  button.primary { background: var(--accent); border-color: var(--accent); color: #1a1306;
                   font-weight: 650; }
  button.primary:hover { filter: brightness(1.08); }
  button.danger { border-color: #6b2525; color: #ffb4b4; }
  .btnrow { display: flex; gap: 8px; margin-top: 10px; flex-wrap: wrap; }
  .grid2 { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }
  .detlist { display: flex; flex-direction: column; gap: 6px; max-height: 190px; overflow: auto; }
  .det { display: flex; align-items: center; gap: 8px; background: #10151c;
         border: 1px solid var(--line); border-radius: 7px; padding: 6px 8px; font-size: 12px; }
  .det .id { font-weight: 700; color: var(--blue); min-width: 34px; }
  .det.target { border-color: var(--accent); box-shadow: inset 0 0 0 1px var(--accent); }
  .det button { margin-left: auto; padding: 2px 8px; font-size: 11px; }
  .muted { color: var(--muted); }
  .slider-val { float: right; color: var(--text); font-variant-numeric: tabular-nums; }
  #toast { position: fixed; left: 50%; bottom: 24px; transform: translateX(-50%);
           background: #232b36; border: 1px solid #3b4554; color: var(--text);
           padding: 9px 16px; border-radius: 9px; opacity: 0; transition: opacity .2s;
           pointer-events: none; z-index: 20; max-width: 80vw; }
  #toast.show { opacity: 1; } #toast.err { border-color: #6b2525; color: #ffc4c4; }
  a { color: var(--blue); }
  @media (max-width: 900px) {
    main { grid-template-columns: 1fr; padding: 10px; }
    header { padding: 10px; }
    .chips { margin-left: 0; }
  }
</style>
</head>
<body>
<header>
  <h1>Person Follower <small>detect · track · re-ID (prototype)</small></h1>
  <div class="chips">
    <div class="chip" id="chipSource">source <b>...</b></div>
    <div class="chip" id="chipFps">fps <b>--</b></div>
    <div class="chip" id="chipBackend">backend <b>...</b></div>
    <div class="chip" id="chipTarget">target <b>none</b></div>
  </div>
</header>
<main>
  <section class="viewer">
    <div class="wrap">
      <img id="stream" src="/stream" alt="live stream">
      <div class="overlay-msg" id="noSignal">WAITING FOR CAMERA</div>
    </div>
    <div class="stream-hint">Click a person to enroll and lock them. Press Esc or use Clear to unlock.
      The overlay shows tracker IDs; the target is orange.</div>
  </section>
  <aside>
    <div class="card">
      <h2>Target</h2>
      <div class="row"><span>State</span><span class="pill none" id="tState">none</span></div>
      <div class="row"><span>Track ID</span><b id="tId">--</b></div>
      <div class="row"><span>Similarity</span><b id="tSim">--</b></div>
      <div class="row"><span>Distance</span><b id="tDist">--</b></div>
      <div class="row"><span>Lost for</span><b id="tLost">--</b></div>
      <div class="row"><span>Re-ID count</span><b id="tReid">0</b></div>
      <div class="row"><span>Modalities</span><b id="tMods">hsv</b></div>
      <div class="btnrow">
        <button class="danger" id="btnClear">Clear target (Esc)</button>
      </div>
    </div>

    <div class="card">
      <h2>Source</h2>
      <label for="srcKind">Input</label>
      <select id="srcKind">
        <option value="http">MJPEG / JPEG URL (phone)</option>
        <option value="webcam">Webcam index</option>
        <option value="video">Video file</option>
        <option value="test">Synthetic test scene</option>
        <option value="realsense">RealSense D435</option>
      </select>
      <div id="fUrl">
        <label for="srcUrl">Camera URL</label>
        <input type="text" id="srcUrl" value="http://172.20.10.1:8080/video">
      </div>
      <div id="fIndex" style="display:none">
        <label for="srcIndex">Webcam index</label>
        <input type="number" id="srcIndex" value="0" min="0" max="16">
      </div>
      <div id="fPath" style="display:none">
        <label for="srcPath">Video path</label>
        <input type="text" id="srcPath" placeholder="C:\videos\walk.mp4">
      </div>
      <div id="fCycle" style="display:none">
        <label for="srcCycle">Test cycle (seconds)</label>
        <input type="number" id="srcCycle" value="24" min="2" max="600" step="1">
      </div>
      <div id="fRs" style="display:none">
        <label>RealSense stream</label>
        <div class="grid2">
          <input type="number" id="rsWidth" value="640" min="160" max="1920" step="2" title="width">
          <input type="number" id="rsHeight" value="480" min="120" max="1080" step="2" title="height">
        </div>
        <label for="rsFps">FPS</label>
        <input type="number" id="rsFps" value="30" min="1" max="90" step="1">
        <label style="display:flex;align-items:center;gap:7px;margin-top:9px">
          <input type="checkbox" id="rsDepth" checked style="width:auto;accent-color:var(--accent)">
          aligned depth (target distance)
        </label>
        <label for="rsSerial">Serial (blank = first device)</label>
        <input type="text" id="rsSerial" placeholder="optional, no hard-coded serial">
      </div>
      <div class="btnrow">
        <button class="primary" id="btnSource">Apply source</button>
        <span class="muted" id="srcInfo" style="align-self:center;font-size:12px"></span>
      </div>
    </div>

    <div class="card">
      <h2>Tuning</h2>
      <label>Re-ID threshold <span class="slider-val" id="vThr">0.55</span></label>
      <input type="range" id="thr" min="0.20" max="0.95" step="0.01" value="0.55">
      <label>Appearance floor <span class="slider-val" id="vFloor">0.35</span></label>
      <input type="range" id="floor" min="0" max="0.90" step="0.01" value="0.35">
      <label>YOLO confidence (HOG ignores) <span class="slider-val" id="vConf">0.35</span></label>
      <input type="range" id="conf" min="0.05" max="0.95" step="0.01" value="0.35">
      <label>Max processing FPS <span class="slider-val" id="vFps">15</span></label>
      <input type="range" id="fps" min="1" max="30" step="1" value="15">
      <div class="btnrow">
        <button id="btnSettings">Apply tuning</button>
        <a href="/api/status" target="_blank" style="align-self:center;font-size:12px">status JSON</a>
      </div>
    </div>

    <div class="card">
      <h2>Visible people</h2>
      <div class="detlist" id="detList"><span class="muted">no detections yet</span></div>
    </div>
  </aside>
</main>
<div id="toast"></div>
<script>
(function () {
  const $ = (id) => document.getElementById(id);
  const state = { specLoaded: false, initialized: false };
  let toastTimer = null;

  function toast(msg, isErr) {
    const el = $('toast');
    el.textContent = msg;
    el.className = 'show' + (isErr ? ' err' : '');
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => { el.className = ''; }, 2400);
  }

  async function api(path, body) {
    const opt = body === undefined ? {} : {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body)
    };
    const resp = await fetch(path, opt);
    if (!resp.ok) throw new Error('HTTP ' + resp.status);
    return await resp.json();
  }

  function fmt(v, digits) {
    return (typeof v === 'number' && isFinite(v)) ? v.toFixed(digits === undefined ? 2 : digits) : '--';
  }

  function setChip(el, label, value, cls) {
    el.className = 'chip' + (cls ? ' ' + cls : '');
    el.innerHTML = label + ' <b></b>';
    el.querySelector('b').textContent = value;
  }

  function updateSourceFields() {
    const kind = $('srcKind').value;
    $('fUrl').style.display = kind === 'http' ? '' : 'none';
    $('fIndex').style.display = kind === 'webcam' ? '' : 'none';
    $('fPath').style.display = kind === 'video' ? '' : 'none';
    $('fCycle').style.display = kind === 'test' ? '' : 'none';
    $('fRs').style.display = kind === 'realsense' ? '' : 'none';
  }
  $('srcKind').addEventListener('change', updateSourceFields);

  function fillSourceForm(spec) {
    if (!spec || state.specLoaded) return;
    $('srcKind').value = spec.kind || 'http';
    if (spec.url) $('srcUrl').value = spec.url;
    if (spec.index !== undefined) $('srcIndex').value = spec.index;
    if (spec.path) $('srcPath').value = spec.path;
    if (spec.test_cycle) $('srcCycle').value = spec.test_cycle;
    if (spec.rs_width !== undefined) $('rsWidth').value = spec.rs_width;
    if (spec.rs_height !== undefined) $('rsHeight').value = spec.rs_height;
    if (spec.rs_fps !== undefined) $('rsFps').value = spec.rs_fps;
    if (spec.rs_depth !== undefined) $('rsDepth').checked = !!spec.rs_depth;
    if (spec.rs_serial !== undefined) $('rsSerial').value = spec.rs_serial;
    updateSourceFields();
    state.specLoaded = true;
  }

  function fillSettings(s) {
    if (!s || state.initialized) return;
    $('thr').value = s.similarity_threshold;
    $('floor').value = s.appearance_floor;
    $('conf').value = s.conf;
    $('fps').value = s.max_proc_fps;
    ['thr', 'floor', 'conf', 'fps'].forEach(updateSliderLabel);
    state.initialized = true;
  }

  function updateSliderLabel(id) {
    const map = { thr: ['vThr', 2], floor: ['vFloor', 2], conf: ['vConf', 2], fps: ['vFps', 0] };
    const [target, digits] = map[id];
    $(target).textContent = parseFloat($(id).value).toFixed(digits);
  }
  ['thr', 'floor', 'conf', 'fps'].forEach(id =>
    $(id).addEventListener('input', () => updateSliderLabel(id)));

  async function refresh() {
    try {
      const s = await api('/api/status');
      const t = s.target || {};
      const src = s.source || {};
      const p = s.pipeline || {};
      const det = p.detector || {};
      setChip($('chipSource'), 'source',
        (src.kind || '?') + (src.connected ? ' · live' : ' · down'),
        src.connected ? 'ok' : 'bad');
      setChip($('chipFps'), 'fps', fmt(p.fps, 1), p.fps > 0 ? 'ok' : 'warn');
      setChip($('chipBackend'), 'backend', det.backend || '--',
        det.backend === 'none' ? 'bad' : '');
      const tcls = t.state === 'acquired' ? 'ok' : (t.state === 'lost' ? 'bad' : 'warn');
      setChip($('chipTarget'), 'target',
        t.state === 'acquired' ? ('locked #' + t.track_id) : (t.state || 'none'), tcls);

      const pill = $('tState');
      pill.textContent = t.state || 'none';
      pill.className = 'pill ' + (t.state || 'none');
      $('tId').textContent = t.track_id !== null && t.track_id !== undefined ? t.track_id : '--';
      $('tSim').textContent = fmt(t.similarity);
      const depthSource = src.kind === 'realsense';
      if (typeof t.distance_m === 'number' && isFinite(t.distance_m)) {
        $('tDist').textContent = fmt(t.distance_m, 2) + ' m';
      } else if (depthSource) {
        $('tDist').textContent = 'no depth';
      } else {
        $('tDist').textContent = '--';
      }
      $('tLost').textContent = t.state === 'lost' ? fmt(t.lost_seconds, 1) + ' s' : '--';
      $('tReid').textContent = t.reid_count || 0;
      $('tMods').textContent = (t.modalities || ['hsv']).join(' + ');
      $('srcInfo').textContent = src.connected
        ? ('live' + (src.kind === 'realsense' && src.depth === false ? ' · no depth' : ''))
        : (src.last_error || 'disconnected');
      fillSourceForm(src.spec);
      fillSettings(s.settings);

      const list = $('detList');
      const dets = s.detections || [];
      if (!dets.length) {
        list.innerHTML = '<span class="muted">no detections yet</span>';
      } else {
        list.innerHTML = '';
        dets.forEach(d => {
          const row = document.createElement('div');
          row.className = 'det' + (d.is_target ? ' target' : '');
          const id = document.createElement('span');
          id.className = 'id';
          id.textContent = '#' + d.id;
          const meta = document.createElement('span');
          meta.className = 'muted';
          meta.textContent = (d.label || 'person') + ' · ' + fmt(d.score) +
            (d.stale_s > 0.05 ? ' · stale' : '');
          const btn = document.createElement('button');
          btn.textContent = d.is_target ? 'locked' : 'lock';
          btn.disabled = !!d.is_target || !d.confirmed || !d.fresh;
          btn.addEventListener('click', async () => {
            try {
              const r = await api('/api/enroll_track', { id: d.id });
              toast(r.ok ? 'locked track ' + r.track_id : (r.error || 'lock failed'), !r.ok);
            } catch (e) { toast('lock failed: ' + e.message, true); }
            refresh();
          });
          row.appendChild(id); row.appendChild(meta); row.appendChild(btn);
          list.appendChild(row);
        });
      }

      $('noSignal').style.display = p.stale ? 'grid' : 'none';
      if (p.stale) $('noSignal').textContent = src.connected ? 'STALE FRAME' : 'NO CAMERA SIGNAL';
    } catch (e) {
      setChip($('chipSource'), 'server', 'offline', 'bad');
    }
  }

  const img = $('stream');
  img.addEventListener('click', async (ev) => {
    const rect = img.getBoundingClientRect();
    if (!img.naturalWidth || !rect.width) return;
    const x = (ev.clientX - rect.left) * img.naturalWidth / rect.width;
    const y = (ev.clientY - rect.top) * img.naturalHeight / rect.height;
    toast('locking person at ' + Math.round(x) + ',' + Math.round(y) + '...');
    try {
      const r = await api('/api/enroll', { x: x, y: y });
      toast(r.ok ? ('locked track ' + r.track_id + ' (' + (r.modalities || []).join('+') + ')')
                 : (r.error || 'no person there'), !r.ok);
    } catch (e) { toast('lock failed: ' + e.message, true); }
    refresh();
  });
  img.addEventListener('error', () => {
    setTimeout(() => { img.src = '/stream?t=' + Date.now(); }, 1200);
  });

  async function clearTarget() {
    try {
      const r = await api('/api/clear', {});
      toast(r.ok ? 'target cleared' : 'clear failed', !r.ok);
    } catch (e) { toast('clear failed: ' + e.message, true); }
    refresh();
  }
  $('btnClear').addEventListener('click', clearTarget);
  document.addEventListener('keydown', (e) => { if (e.key === 'Escape') clearTarget(); });

  $('btnSource').addEventListener('click', async () => {
    const kind = $('srcKind').value;
    const payload = { kind };
    if (kind === 'http') payload.url = $('srcUrl').value.trim();
    if (kind === 'webcam') payload.index = parseInt($('srcIndex').value, 10);
    if (kind === 'video') payload.path = $('srcPath').value.trim();
    if (kind === 'test') payload.test_cycle = parseFloat($('srcCycle').value);
    if (kind === 'realsense') {
      payload.rs_width = parseInt($('rsWidth').value, 10);
      payload.rs_height = parseInt($('rsHeight').value, 10);
      payload.rs_fps = parseInt($('rsFps').value, 10);
      payload.rs_depth = $('rsDepth').checked;
      payload.rs_serial = $('rsSerial').value.trim();
    }
    try {
      const r = await api('/api/source', payload);
      toast(r.ok ? 'switching source...' : (r.error || 'source rejected'), !r.ok);
      if (r.ok) state.specLoaded = false;
    } catch (e) { toast('source switch failed: ' + e.message, true); }
    setTimeout(refresh, 400);
  });

  $('btnSettings').addEventListener('click', async () => {
    try {
      const r = await api('/api/settings', {
        similarity_threshold: parseFloat($('thr').value),
        appearance_floor: parseFloat($('floor').value),
        conf: parseFloat($('conf').value),
        max_proc_fps: parseFloat($('fps').value)
      });
      toast(r.ok ? 'tuning applied' : (r.error || 'tuning rejected'), !r.ok);
    } catch (e) { toast('settings failed: ' + e.message, true); }
    refresh();
  });

  updateSourceFields();
  refresh();
  setInterval(refresh, 500);
})();
</script>
</body>
</html>
"""


class _ReusableServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


class WebServer:
    def __init__(self, pipeline: Pipeline, host: str, port: int):
        self.pipeline = pipeline
        self.stop_event = threading.Event()
        self.httpd = _ReusableServer((host, port), _make_handler(pipeline, self.stop_event))
        self.httpd.request_queue_size = 32
        self._thread = threading.Thread(target=self.httpd.serve_forever,
                                        kwargs={"poll_interval": 0.2},
                                        name="http", daemon=True)

    def start(self) -> None:
        self._thread.start()
        log.info("web UI on http://%s:%s/", *self.httpd.server_address[:2])

    def stop(self) -> None:
        self.stop_event.set()
        try:
            self.httpd.shutdown()
        except Exception:
            pass
        try:
            self.httpd.server_close()
        except Exception:
            pass
        self._thread.join(timeout=3.0)
        log.info("web server stopped")


def _make_handler(pipeline: Pipeline, stop_event: threading.Event):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        server_version = "PersonFollower/1.0"

        def log_message(self, fmt, *args):  # quiet by default
            log.debug("%s - %s", self.address_string(), fmt % args)

        def handle_one_request(self):
            # Browsers reset keep-alive/MJPEG connections on tab close or
            # shutdown; that is not an application error worth a traceback.
            try:
                super().handle_one_request()
            except (ConnectionResetError, BrokenPipeError, OSError):
                self.close_connection = True

        # -- helpers -----------------------------------------------------
        def _send(self, code: int, body: bytes, ctype: str,
                  extra: dict | None = None) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store, max-age=0")
            for key, value in (extra or {}).items():
                self.send_header(key, value)
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass

        def _json(self, data: dict, code: int = 200) -> None:
            body = json.dumps(data, indent=2).encode("utf-8")
            self._send(code, body, "application/json; charset=utf-8")

        def _read_json(self) -> dict:
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                length = 0
            if length <= 0:
                return {}
            if length > 1_000_000:
                raise ValueError("request body too large")
            raw = self.rfile.read(length)
            try:
                data = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ValueError(f"invalid JSON: {exc}") from exc
            if not isinstance(data, dict):
                raise ValueError("JSON object expected")
            return data

        # -- routes ------------------------------------------------------
        def do_GET(self) -> None:  # noqa: N802
            path = urlparse(self.path).path
            if path in ("/", "/index.html"):
                self._send(200, INDEX_HTML.encode("utf-8"), "text/html; charset=utf-8")
            elif path in ("/api/status", "/status.json"):
                try:
                    self._json(pipeline.status())
                except Exception as exc:
                    log.exception("status failed")
                    self._json({"ok": False, "error": f"{type(exc).__name__}: {exc}"}, 500)
            elif path in ("/api/frame.jpg", "/snapshot.jpg"):
                jpeg = pipeline.latest_jpeg()
                if jpeg is None:
                    self._json({"ok": False, "error": "no frame yet"}, 503)
                else:
                    self._send(200, jpeg, "image/jpeg")
            elif path in ("/stream", "/video"):
                self._stream()
            elif path == "/healthz":
                self._json({"ok": True})
            elif path == "/favicon.ico":
                self._send(204, b"", "image/x-icon")
            else:
                self._json({"ok": False, "error": "not found"}, 404)

        def do_POST(self) -> None:  # noqa: N802
            path = urlparse(self.path).path
            try:
                payload = self._read_json()
            except ValueError as exc:
                self._json({"ok": False, "error": str(exc)}, 400)
                return
            try:
                if path == "/api/enroll":
                    x, y = payload.get("x"), payload.get("y")
                    if not isinstance(x, (int, float)) or not isinstance(y, (int, float)):
                        self._json({"ok": False, "error": "x and y numbers required"}, 400)
                        return
                    self._json(pipeline.enroll_at(float(x), float(y)))
                elif path == "/api/enroll_track":
                    tid = payload.get("id")
                    if not isinstance(tid, (int, float)):
                        self._json({"ok": False, "error": "id required"}, 400)
                        return
                    self._json(pipeline.enroll_track(int(tid)))
                elif path == "/api/clear":
                    self._json(pipeline.clear_target())
                elif path == "/api/source":
                    self._json(pipeline.request_source(payload))
                elif path == "/api/settings":
                    self._json(pipeline.update_settings(payload))
                else:
                    self._json({"ok": False, "error": "not found"}, 404)
            except Exception as exc:
                log.exception("POST %s failed", path)
                self._json({"ok": False, "error": f"{type(exc).__name__}: {exc}"}, 500)

        # -- MJPEG -------------------------------------------------------
        def _stream(self) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store, max-age=0")
            self.send_header("Pragma", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            seq = -1
            try:
                while not stop_event.is_set():
                    seq, jpeg = pipeline.wait_jpeg(seq, timeout=0.5)
                    if jpeg is None:
                        continue
                    self.wfile.write(b"--frame\r\n")
                    self.wfile.write(b"Content-Type: image/jpeg\r\n")
                    self.wfile.write(f"Content-Length: {len(jpeg)}\r\n\r\n".encode("ascii"))
                    self.wfile.write(jpeg)
                    self.wfile.write(b"\r\n")
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass

    return Handler
