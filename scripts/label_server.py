"""Tiny local labelling UI for preference pairs (test 6). Saves each click to data/labels_user.json.

python label_server.py [pairs.jsonl] -> open http://localhost:8765
Keys: 1 / ← = A better, 2 / → = B better, 0 / ↓ = tie, Backspace = previous.
"""

import json
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAIRS = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data/pairs_t06.jsonl"
OUT = ROOT / "data/labels_user.json"
pairs = [json.loads(l) for l in PAIRS.read_text().splitlines()]
public = [{k: p[k] for k in ("pair_id", "title", "abstract", "A", "B")} for p in pairs]

PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>Preference labels</title>
<style>
:root{--bg:#fafaf8;--fg:#1d1d1b;--muted:#6b6b66;--card:#fff;--line:#deded8;--accent:#2a9d8f}
@media (prefers-color-scheme:dark){:root{--bg:#161615;--fg:#ececea;--muted:#a3a39d;--card:#20201e;--line:#3a3a36;--accent:#4cc3b3}}
body{background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,sans-serif;margin:0;padding:16px}
main{max-width:1100px;margin:auto} .top{display:flex;justify-content:space-between;color:var(--muted)}
.abs{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:12px;margin:10px 0;color:var(--muted);font-size:14px}
.row{display:grid;grid-template-columns:1fr 1fr;gap:12px} @media(max-width:700px){.row{grid-template-columns:1fr}}
.ans{background:var(--card);border:2px solid var(--line);border-radius:8px;padding:12px;white-space:pre-wrap;cursor:pointer}
.ans:hover{border-color:var(--accent)} .ans.sel{border-color:var(--accent);box-shadow:0 0 0 2px var(--accent) inset}
.btns{display:flex;gap:8px;margin-top:12px} button{font:inherit;padding:8px 14px;border-radius:6px;border:1px solid var(--line);background:var(--card);color:var(--fg);cursor:pointer}
h2{font-size:17px;margin:6px 0} .done{font-size:18px;margin-top:40px;text-align:center}
</style></head><body><main id="app"></main><script>
const P = __PAIRS__; let L = __LABELS__; let i = P.findIndex(p => !(p.pair_id in L)); if (i < 0) i = P.length;
const esc = s => s.replace(/[&<>]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]));
function save(v){ L[P[i].pair_id] = v; fetch('/label',{method:'POST',body:JSON.stringify({pair_id:P[i].pair_id,label:v})}); i++; draw(); }
function draw(){ const app = document.getElementById('app'); const n = Object.keys(L).length;
  if (i >= P.length){ app.innerHTML = `<div class="done">Done — ${n}/${P.length} labelled. Saved. You can close this tab.<br><br><button onclick="i=0;draw()">Review</button></div>`; return; }
  const p = P[i], cur = L[p.pair_id];
  app.innerHTML = `<div class="top"><span>Pair ${i+1} / ${P.length}</span><span>${n} labelled</span></div>
  <h2>${esc(p.title)}</h2><details class="abs" open><summary>Abstract</summary>${esc(p.abstract)}</details>
  <p style="color:var(--muted);margin:4px 0">Which explanation is better for a newcomer? (accuracy, clarity, right method)</p>
  <div class="row"><div class="ans ${cur==='A'?'sel':''}" onclick="save('A')"><b>A</b>\\n${esc(p.A)}</div>
  <div class="ans ${cur==='B'?'sel':''}" onclick="save('B')"><b>B</b>\\n${esc(p.B)}</div></div>
  <div class="btns"><button onclick="save('A')">A better (1)</button><button onclick="save('tie')">Tie (0)</button>
  <button onclick="save('B')">B better (2)</button><span style="flex:1"></span><button onclick="if(i>0){i--;draw()}">← Back</button></div>`; }
document.addEventListener('keydown', e => { if (i >= P.length) return;
  if (e.key==='1'||e.key==='ArrowLeft') save('A'); else if (e.key==='2'||e.key==='ArrowRight') save('B');
  else if (e.key==='0'||e.key==='ArrowDown') save('tie'); else if (e.key==='Backspace' && i>0){ i--; draw(); } });
draw();
</script></body></html>"""


def load_labels():
    return json.loads(OUT.read_text()) if OUT.exists() else {}


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        body = PAGE.replace("__PAIRS__", json.dumps(public)).replace("__LABELS__", json.dumps(load_labels())).encode()
        self.send_response(200); self.send_header("Content-Type", "text/html; charset=utf-8"); self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        d = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        labels = load_labels(); labels[d["pair_id"]] = d["label"]
        OUT.write_text(json.dumps(labels, indent=1))
        self.send_response(204); self.end_headers()


print(f"{len(pairs)} pairs; labels -> {OUT}; open http://localhost:8765", flush=True)
HTTPServer(("127.0.0.1", 8765), H).serve_forever()
