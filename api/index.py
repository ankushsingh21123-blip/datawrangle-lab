import os, sys, json
from http.server import BaseHTTPRequestHandler
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import wrangle

PAGE = """<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>datawrangle-lab</title>
<style>body{font:16px/1.5 system-ui;max-width:720px;margin:30px auto;padding:0 16px}pre{background:#f1f1f1;padding:10px;overflow:auto}</style>
<h1>datawrangle-lab</h1><p>Cleans a tiny <b>synthetic</b> dataset, profiles it, and compares a majority baseline with a nearest-centroid classifier. The sample is far too small to prove either is better.</p>
<p id="status" role="status"></p><button id="retry" hidden>Retry experiment</button>
<pre id="o"></pre><script>
const retry = document.getElementById('retry');
const message = document.getElementById('status');
async function run() {
  retry.hidden = true;
  message.textContent = 'Loading results…';
  try {
    const response = await fetch('/api/experiment');
    if (!response.ok) throw Error();
    const data = await response.json();
    message.textContent = data.train_rows + ' training rows and ' + data.test_rows + ' test rows. ' + data.preprocessing;
    document.getElementById('o').textContent = JSON.stringify(data, null, 2);
  } catch {
    message.textContent = 'The experiment could not load.';
    retry.hidden = false;
  }
}
retry.onclick = run;
run();
</script>"""


class handler(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype):
        b = body.encode()
        self.send_response(code); self.send_header("Content-Type", ctype); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)

    def do_GET(self):
        if self.path == "/api/experiment":
            return self._send(200, json.dumps(wrangle.experiment()), "application/json")
        if self.path == "/health":
            return self._send(200, '{"status":"ok","synthetic":true}', "application/json")
        if self.path == "/":
            return self._send(200, PAGE, "text/html; charset=utf-8")
        return self._send(404, '{"error":"Not found"}', "application/json")
