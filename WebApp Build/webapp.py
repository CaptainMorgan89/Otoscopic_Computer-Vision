"""The otoscopy prototype as a small local web app.

It starts a web server that only this computer can reach (127.0.0.1), opens the page in the browser at once and
loads the model in the background (the page shows "Loading" until it is ready).
The program quits when the browser tab is closed or when "Quit program" is pressed.
The same file is packed into the .exe by build_exe.bat (no black window).

Run it for a test:  python webapp.py
"""
import json
import os
import sys
import threading
import time
import traceback
import urllib.request
import warnings
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

LOG_DIR = Path(os.environ.get("LOCALAPPDATA") or Path.home()) / "OtoscopyPrototype"
BYE_GRACE = 8                                                          # seconds after the page closed before the program quits
IDLE_LIMIT = 600                                                       # seconds without any sign of the page (browser crashed)
NEVER_OPENED = 180                                                     # seconds to wait for a first page after the start
WATCH_INTERVAL = 2


def setup_logging():
    """Without a console window (the .exe) sys.stdout is None. Everything goes to a log file then."""
    if sys.stdout is None or sys.stderr is None:
        try:
            LOG_DIR.mkdir(parents=True, exist_ok=True)
            log = open(LOG_DIR / "log.txt", "w", encoding="utf-8", buffering=1)
            sys.stdout = sys.stdout or log
            sys.stderr = sys.stderr or log
        except OSError:
            pass


def show_error(title, text):
    """A message the user can read: a message box in the .exe, the console otherwise."""
    print("\n" + title + "\n" + text)
    if getattr(sys, "frozen", False) and sys.platform == "win32":
        try:
            import ctypes
            ctypes.windll.user32.MessageBoxW(0, text[-900:] + "\n\nLog file: " + str(LOG_DIR / "log.txt"), title, 0x10)
        except Exception:
            pass


setup_logging()
warnings.filterwarnings("ignore", category=FutureWarning)              # torch.jit.load is deprecated, it still works
OtoPredictor = None                                                    # imported in load_model(): importing torch is the slow part
load_image = None

BASE = Path(getattr(sys, "_MEIPASS", Path(__file__).parent))          # inside the .exe the files are unpacked here
EXPORT_DIR = BASE / "export"
MAX_UPLOAD = 40 * 1024 * 1024                                          # 40 MB per photo
LOCK = threading.Lock()                                                # one photo at a time goes through the network
predictor = None                                                       # filled by load_model() in the background
load_error = None
STATE = {"started": time.time(), "last_seen": time.time(), "bye_at": None, "page_loaded": False}

PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Otoscopic Image Classifier</title>
<style>
* { box-sizing: border-box; }
body { margin: 0; background: #f4f8fa; color: #16303a; font-family: "Segoe UI", system-ui, -apple-system, sans-serif; }
.wrap { max-width: 980px; margin: 0 auto; padding: 22px 16px 40px; }
.hero { background: linear-gradient(135deg, #0f8b8d 0%, #145c9e 100%); padding: 24px 28px; border-radius: 18px; margin-bottom: 14px; }
.hero h1 { color: #fff; font-size: 1.7rem; margin: 0 0 4px; }
.hero p { color: rgba(255,255,255,0.9); margin: 0; font-size: 0.96rem; }
.notice { background: #fff7e6; border: 1px solid #f1d9a6; color: #7a5200; padding: 9px 14px; border-radius: 10px; font-size: 0.85rem; margin-bottom: 16px; }
.drop { display: block; background: #fff; border: 2px dashed #9db6c4; border-radius: 16px; padding: 30px 16px; text-align: center; cursor: pointer; color: #38525e; transition: all .15s; }
.drop:hover, .drop.over { border-color: #0f8b8d; background: #eefafa; }
.drop b { color: #0f8b8d; }
.drop .sub { font-size: 0.82rem; color: #7a909b; margin-top: 4px; }
.bar { display: flex; flex-wrap: wrap; gap: 14px 24px; align-items: center; background: #fff; border-radius: 14px; padding: 12px 18px; margin: 14px 0; box-shadow: 0 2px 10px rgba(20,60,90,0.07); font-size: 0.9rem; }
.bar input[type=range] { accent-color: #0f8b8d; vertical-align: middle; }
.bar .meta { margin-left: auto; color: #6a808c; font-size: 0.82rem; }
button { background: #0f8b8d; color: #fff; border: 0; border-radius: 10px; padding: 8px 16px; font-size: 0.9rem; cursor: pointer; }
button.light { background: #e8eef2; color: #38525e; }
button:hover { filter: brightness(1.08); }
.item { display: grid; grid-template-columns: 300px 1fr; gap: 18px; margin-top: 18px; }
.imgbox img { width: 100%; max-height: 300px; object-fit: contain; background: #e9eff3; border-radius: 14px; display: block; }
.fname { color: #6a808c; font-size: 0.82rem; margin-top: 5px; word-break: break-all; }
.card { background: #fff; border-radius: 16px; padding: 18px 20px; box-shadow: 0 2px 10px rgba(20,60,90,0.09); }
.chip { display: inline-block; padding: 3px 12px; border-radius: 999px; font-size: 0.78rem; font-weight: 600; }
.chip.ok { background: #e3f6ea; color: #176b3a; }
.chip.warn { background: #fff0d6; color: #8a5a00; }
.chip.err { background: #fde4e4; color: #9b1c1c; }
.label { color: #6a808c; font-size: 0.74rem; text-transform: uppercase; letter-spacing: 0.06em; margin-top: 12px; }
.big { font-size: 1.5rem; font-weight: 700; line-height: 1.2; margin: 2px 0 4px; }
.note { font-size: 0.82rem; color: #6a808c; margin-top: 6px; }
.row { display: flex; justify-content: space-between; font-size: 0.88rem; margin: 9px 0 3px; }
.track { background: #e8eef2; border-radius: 999px; height: 9px; overflow: hidden; }
.fill { height: 100%; border-radius: 999px; background: #b7c9d4; }
.fill.top { background: linear-gradient(90deg, #0f8b8d, #145c9e); }
h2 { font-size: 1.15rem; margin: 28px 0 10px; }
table { width: 100%; border-collapse: collapse; background: #fff; border-radius: 12px; overflow: hidden; font-size: 0.88rem; box-shadow: 0 2px 10px rgba(20,60,90,0.07); }
th, td { text-align: left; padding: 9px 12px; border-bottom: 1px solid #edf2f5; }
th { background: #eef4f7; color: #38525e; }
.foot { color: #7a909b; font-size: 0.8rem; margin-top: 26px; }
#overlay { position: fixed; inset: 0; background: rgba(244,248,250,0.97); display: flex; align-items: center; justify-content: center; z-index: 10; padding: 16px; }
#overlay[hidden] { display: none; }
#overlay .box { background: #fff; border-radius: 18px; padding: 28px 34px; box-shadow: 0 6px 30px rgba(20,60,90,0.15); text-align: center; max-width: 560px; }
#overlay .spin { width: 34px; height: 34px; border: 4px solid #d5e3ea; border-top-color: #0f8b8d; border-radius: 50%; margin: 0 auto 14px; animation: spin 0.9s linear infinite; }
@keyframes spin { to { transform: rotate(360deg); } }
#overlay pre { text-align: left; white-space: pre-wrap; font-size: 0.74rem; max-height: 220px; overflow: auto; background: #f4f8fa; padding: 8px; border-radius: 8px; }
@media (max-width: 640px) { .item { grid-template-columns: 1fr; } }
</style></head><body><div class="wrap">
<div class="hero"><h1>Otoscopic Image Classifier</h1><p>Upload an ear photo and see the most likely condition with its probability.</p></div>
<div class="notice">Research prototype, not a medical device. The result is a computer suggestion for study purposes and does not replace an examination by a doctor.</div>
<label class="drop" id="drop"><input type="file" id="file" accept="image/*" multiple hidden>
<div><b>Click to choose photos</b> or drop them here</div><div class="sub">JPG, PNG, BMP, TIFF or WEBP. You can choose several at once.</div></label>
<div class="bar">
<span>Confidence needed for an answer: <b id="thv"></b> <input type="range" id="th" min="0.3" max="0.95" step="0.05" value="0.6"></span>
<label><input type="checkbox" id="showall" checked> Show every class</label>
<button class="light" id="clear" type="button">Clear all</button>
<button class="light" id="quit" type="button">Quit program</button>
<span class="meta" id="meta"></span>
</div>
<div id="results"></div>
<div id="summary" hidden><h2>Summary</h2>
<table><thead><tr><th>File</th><th>Predicted condition</th><th>Confidence</th><th>Answer</th></tr></thead><tbody id="tbody"></tbody></table>
<p><button id="csv" type="button">Download the summary as CSV</button></p></div>
<div class="foot">The photos are processed on this computer and are not saved.</div>
</div>
<div id="overlay"><div class="box"><div class="spin" id="spin"></div><div id="ovtext">Loading the model, this takes a few seconds...</div><pre id="ovdetail" hidden></pre></div></div>
<script>
const $ = id => document.getElementById(id);
const items = [];
let info = null;
const pct = p => (p * 100).toFixed(1) + '%';
const esc = s => { const d = document.createElement('div'); d.textContent = s; return d.innerHTML; };

function cardHtml(it, th, showAll) {
  if (it.error) return '<div class="card"><span class="chip err">Could not read this image</span><div class="note">' + esc(it.error) + '</div></div>';
  if (!it.res) return '<div class="card"><span class="chip warn">Analysing...</span></div>';
  const r = it.res, unsure = r.confidence < th;
  let h = '<div class="card">';
  h += unsure ? '<span class="chip warn">Not sure</span>' : '<span class="chip ok">Confident answer</span>';
  h += '<div class="label">' + (unsure ? 'Closest class' : 'Predicted condition') + '</div>';
  h += '<div class="big">' + esc(r.name) + '</div><div>Confidence ' + pct(r.confidence) + '</div>';
  if (unsure) h += '<div class="note">The confidence is below ' + pct(th) + '. The photo may be unclear, or may show something the model was not trained on.</div>';
  if (showAll) {
    h += '<div class="label">All classes</div>';
    r.ranking.forEach((c, i) => {
      h += '<div class="row"><span>' + esc(c.name) + '</span><span>' + pct(c.prob) + '</span></div>';
      h += '<div class="track"><div class="fill' + (i === 0 ? ' top' : '') + '" style="width:' + (c.prob * 100).toFixed(1) + '%"></div></div>';
    });
  }
  return h + '</div>';
}

function render() {
  const th = parseFloat($('th').value), showAll = $('showall').checked;
  $('thv').textContent = pct(th);
  const box = $('results'); box.innerHTML = '';
  const body = $('tbody'); body.innerHTML = '';
  let done = 0;
  items.forEach(it => {
    const div = document.createElement('div'); div.className = 'item';
    div.innerHTML = '<div class="imgbox"><img alt=""><div class="fname">' + esc(it.name) + '</div></div>' + cardHtml(it, th, showAll);
    div.querySelector('img').src = it.url;
    box.appendChild(div);
    if (it.res) {
      done++;
      const tr = document.createElement('tr');
      [it.name, it.res.name, pct(it.res.confidence), it.res.confidence < th ? 'not sure' : 'answered'].forEach(t => {
        const td = document.createElement('td'); td.textContent = t; tr.appendChild(td);
      });
      body.appendChild(tr);
    }
  });
  $('summary').hidden = done === 0;
}

async function handle(files) {
  for (const f of files) {
    const it = { name: f.name, url: URL.createObjectURL(f), res: null, error: null };
    items.push(it); render();
    try {
      const resp = await fetch('/predict?name=' + encodeURIComponent(f.name), { method: 'POST', body: f });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.error || resp.statusText);
      it.res = data;
    } catch (e) { it.error = String(e.message || e); }
    render();
  }
}

function csvText() {
  const th = parseFloat($('th').value);
  const q = s => '"' + String(s).replace(/"/g, '""') + '"';
  const rows = [['File', 'Predicted condition', 'Confidence', 'Answer']];
  items.filter(it => it.res).forEach(it => rows.push([it.name, it.res.name, it.res.confidence.toFixed(4), it.res.confidence < th ? 'not sure' : 'answered']));
  return rows.map(r => r.map(q).join(',')).join('\r\n');
}

$('file').addEventListener('change', e => { handle(Array.from(e.target.files)); e.target.value = ''; });
const drop = $('drop');
['dragenter', 'dragover'].forEach(n => drop.addEventListener(n, e => { e.preventDefault(); drop.classList.add('over'); }));
['dragleave', 'drop'].forEach(n => drop.addEventListener(n, e => { e.preventDefault(); drop.classList.remove('over'); }));
drop.addEventListener('drop', e => handle(Array.from(e.dataTransfer.files).filter(f => f.type.startsWith('image/') || /\.(tif|tiff|bmp)$/i.test(f.name))));
$('th').addEventListener('input', render);
$('showall').addEventListener('change', render);
$('clear').addEventListener('click', () => { items.length = 0; render(); });
$('csv').addEventListener('click', () => {
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob(['\ufeff' + csvText()], { type: 'text/csv' }));
  a.download = 'otoscopy_results.csv'; a.click();
});

function overlay(text, detail, spin) {
  $('overlay').hidden = false; $('ovtext').textContent = text;
  $('spin').style.display = spin ? 'block' : 'none';
  $('ovdetail').hidden = !detail; $('ovdetail').textContent = detail || '';
}
function init() {
  fetch('/info').then(r => r.json()).then(d => {
    if (d.status === 'loading') { overlay('Loading the model, this takes a few seconds...', '', true); setTimeout(init, 1000); return; }
    if (d.status === 'error') { overlay('The model could not be loaded.', d.error, false); return; }
    $('overlay').hidden = true;
    $('th').value = d.threshold;
    const tm = d.test_metrics;
    $('meta').textContent = 'Network: ' + d.arch + (tm ? '   Test balanced accuracy ' + tm.balanced_accuracy.toFixed(3) + '   Test F1 ' + tm.macro_f1.toFixed(3) : '');
    render();
  }).catch(() => overlay('The program is not running. You can close this tab.', '', false));
}
$('quit').addEventListener('click', () => {
  if (!confirm('Quit the program?')) return;
  fetch('/quit', { method: 'POST' }).finally(() => overlay('The program has stopped. You can close this tab.', '', false));
});
setInterval(() => fetch('/ping').catch(() => {}), 5000);                         // tells the program that this page is still open
window.addEventListener('pagehide', () => navigator.sendBeacon('/bye'));          // closing the tab lets the program quit
render(); init();
</script></body></html>
"""


def load_model():
    """Runs in the background after the page is already open: imports torch, then loads the model."""
    global predictor, load_error, OtoPredictor, load_image
    try:
        t0 = time.time()
        from predictor import OtoPredictor as _predictor_class, load_image as _load_image        # imports torch and torchvision
        OtoPredictor, load_image = _predictor_class, _load_image
        t1 = time.time()
        predictor = OtoPredictor(EXPORT_DIR)
        t2 = time.time()
        print("Start-up times: server and page {:.1f} s, libraries (torch) {:.1f} s, model {:.1f} s, total {:.1f} s".format(
            t0 - STATE["started"], t1 - t0, t2 - t1, t2 - STATE["started"]))
    except Exception:
        load_error = traceback.format_exc()
        show_error("Otoscopy prototype: the model could not be loaded", load_error)


def shutdown_app():
    print("Quitting.")
    sys.stdout.flush() if sys.stdout else None
    os._exit(0)


def watchdog():
    """Quits the program when the page is gone, so it does not keep running unseen in the background."""
    while True:
        time.sleep(WATCH_INTERVAL)
        now = time.time()
        gone = STATE["bye_at"] is not None and now - STATE["bye_at"] > BYE_GRACE
        idle = STATE["page_loaded"] and now - STATE["last_seen"] > IDLE_LIMIT
        never = (not STATE["page_loaded"]) and now - STATE["started"] > NEVER_OPENED
        if gone or idle or never:
            shutdown_app()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):                                      # no request lines in the log
        pass

    def _send(self, code, body, ctype="application/json; charset=utf-8"):
        if not isinstance(body, bytes):
            body = json.dumps(body).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _touch(self):
        STATE["last_seen"] = time.time()
        STATE["bye_at"] = None                                         # a reload or a second page cancels the quit

    def do_GET(self):
        path = urlparse(self.path).path
        self._touch()
        if path == "/":
            STATE["page_loaded"] = True
            self._send(200, PAGE.encode("utf-8"), "text/html; charset=utf-8")
        elif path == "/ping":
            self._send(200, {"app": "otoscopy", "ready": predictor is not None})
        elif path == "/info":
            if load_error:
                self._send(500, {"status": "error", "error": load_error[-1500:]})
            elif predictor is None:
                self._send(503, {"status": "loading"})
            else:
                cfg = predictor.cfg
                self._send(200, {"status": "ready", "arch": cfg["arch"], "threshold": predictor.threshold,
                                 "test_metrics": cfg.get("test_metrics")})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        path = urlparse(self.path).path
        self._touch()
        if path == "/bye":                                             # sent by the page when its tab is closed
            STATE["bye_at"] = time.time()
            return self._send(204, b"", "text/plain")
        if path == "/quit":
            self._send(200, {"ok": True})
            threading.Timer(0.4, shutdown_app).start()
            return
        if path != "/predict":
            return self._send(404, {"error": "not found"})
        if predictor is None:
            return self._send(503, {"error": "the model is still loading, try again in a moment"})
        size = int(self.headers.get("Content-Length") or 0)
        if size <= 0:
            return self._send(400, {"error": "empty upload"})
        if size > MAX_UPLOAD:
            return self._send(413, {"error": "the file is larger than 40 MB"})
        data = self.rfile.read(size)
        try:
            image = load_image(data)
            with LOCK:
                result = predictor.predict(image)
            self._send(200, result)
        except Exception as e:                                         # a broken file must not stop the program
            self._send(400, {"error": "this file is not an image the program can read ({})".format(type(e).__name__)})


def find_running():
    """Port of an otoscopy program that is already running, so a second click opens the same one."""
    for port in range(8501, 8521):
        try:
            with urllib.request.urlopen("http://127.0.0.1:{}/ping".format(port), timeout=1) as r:
                if json.loads(r.read()).get("app") == "otoscopy":
                    return port
        except Exception:
            continue
    return None


def main():
    running = find_running()
    if running:
        webbrowser.open("http://127.0.0.1:{}".format(running))
        return
    server = None
    for port in range(8501, 8521):                                     # the first free port
        try:
            server = ThreadingHTTPServer(("127.0.0.1", port), Handler)  # 127.0.0.1 = reachable from this computer only
            break
        except OSError:
            continue
    if server is None:
        show_error("Otoscopy prototype could not start", "No free port between 8501 and 8520. Close other programs and try again.")
        return
    url = "http://127.0.0.1:{}".format(port)
    print("Otoscopy prototype is running at {}  (the libraries and the model load in the background)".format(url))
    threading.Thread(target=load_model, daemon=True).start()
    threading.Thread(target=watchdog, daemon=True).start()
    threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
