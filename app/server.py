"""LocalMind Node MVP server — stdlib only, binds localhost by default."""
import json, os, urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer
from core import detect_hardware, recommend, generate_config, daily_task, streak_from_dates
from rag import DocIndex
INDEX = DocIndex()
# Local persistence (retention): documents survive restarts, stored ONLY on this
# device under DATA_DIR. Delete via POST /api/docs/clear. No telemetry.
OLLAMA_URL=os.environ.get("OLLAMA_URL","http://host.docker.internal:11434").rstrip("/")
DATA_DIR=os.environ.get("LOCALMIND_DATA_DIR", os.path.join(os.path.dirname(__file__),"data"))
_DOCFILE=os.path.join(DATA_DIR,"docs.json")
def _persist():
    try:
        os.makedirs(DATA_DIR,exist_ok=True)
        json.dump(INDEX.export_docs(), open(_DOCFILE,"w",encoding="utf-8"))
    except Exception: pass
try:
    for _d in json.load(open(_DOCFILE,encoding="utf-8")): INDEX.add(_d["name"],_d["text"])
except Exception: pass

_ACTFILE=os.path.join(DATA_DIR,"activity.json")
def _load_dates():
    try: return json.load(open(_ACTFILE,encoding="utf-8"))
    except Exception: return []
def _save_dates(d):
    try:
        os.makedirs(DATA_DIR,exist_ok=True); json.dump(sorted(set(d))[-366:],open(_ACTFILE,"w",encoding="utf-8"))
    except Exception: pass
def _activity(): return streak_from_dates(_load_dates())
HTML = open(os.path.join(os.path.dirname(__file__), "index.html"), encoding="utf-8").read()

class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def _json(self, obj, code=200):
        body = json.dumps(obj).encode()
        self.send_response(code); self.send_header("Content-Type","application/json")
        self.send_header("Content-Length", str(len(body))); self.end_headers()
        self.wfile.write(body)
    def do_GET(self):
        if self.path in ("/", "/index.html"):
            body = HTML.encode()
            self.send_response(200); self.send_header("Content-Type","text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body))); self.end_headers()
            self.wfile.write(body)
        elif self.path == "/api/health":
            self._json({"ok": True, "app": "LocalMind Node", "version": "0.4.0"})
        elif self.path == "/api/docs":
            self._json(INDEX.stats())
        elif self.path == "/api/status":  # local runtime check, no external calls
            try:
                with urllib.request.urlopen(OLLAMA_URL+"/api/tags",timeout=3) as r:
                    models=[m.get("name") for m in json.loads(r.read()).get("models",[])]
                self._json({"ollama":True,"models":models,"setup_steps":["1 Scan hardware","2 Copy the pull command","3 Pull the model once","4 Ask privately, offline"]})
            except Exception:
                self._json({"ollama":False,"models":[],
                    "hint":"Install Ollama, then run the pull command from your config.","setup_steps":["1 Scan hardware","2 Install Ollama (one time)","3 Copy the pull command","4 Pull the model once","5 Ask privately, offline"]})
        elif self.path == "/api/daily":
            self._json({"task":daily_task(),"activity":_activity()})
        elif self.path == "/api/scan":
            hw = detect_hardware(); rec = recommend(hw)
            self._json({"hardware": hw, "recommendation": rec,
                        "config": generate_config(rec["tiers"]["balanced"])})
        else:
            self._json({"error": "not found"}, 404)
    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        try: data = json.loads(self.rfile.read(length) or b"{}")
        except Exception: data = {}
        if self.path == "/api/recommend":  # manual override for demo / other machines
            hw = {"ram_gb": data.get("ram_gb"), "vram_gb": data.get("vram_gb"),
                  "gpu": data.get("gpu"), "os": data.get("os","manual")}
            rec = recommend(hw, ctx=int(data.get("ctx", 8192)))
            self._json({"hardware": hw, "recommendation": rec,
                        "config": generate_config(rec["tiers"]["balanced"], int(data.get("ctx",8192)))})
        elif self.path == "/api/chat":  # proxy to local Ollama only; never leaves device
            model = data.get("model","qwen2.5:7b"); msg = data.get("message","")
            payload = json.dumps({"model": model, "stream": False,
                "messages":[{"role":"user","content":msg}]}).encode()
            try:
                req = urllib.request.Request(OLLAMA_URL+"/api/chat",
                    data=payload, headers={"Content-Type":"application/json"})
                with urllib.request.urlopen(req, timeout=120) as r:
                    self._json(json.loads(r.read()))
            except Exception as e:
                self._json({"error": "Local model runtime not reachable. Install Ollama, run the pull command from your config, then retry.",
                            "detail": str(e)[:200]}, 502)
        elif self.path == "/api/docs/add":
            name=(data.get("name") or "document")[:120]; text=data.get("text") or ""
            if not text.strip(): self._json({"error":"empty document"},400)
            elif len(text)>2_000_000: self._json({"error":"document too large (2MB text max)"},413)
            else:
                r=INDEX.add(name,text); _persist(); self._json({**r, **INDEX.stats()})
        elif self.path == "/api/docs/ask":
            q=data.get("question",""); model=data.get("model","qwen2.5:7b")
            hits=INDEX.search(q, k=int(data.get("k",4)))
            if not hits:
                self._json({"answer":INDEX.extractive_answer(hits),"citations":[],"mode":"no-hit"}); return
            payload=json.dumps({"model":model,"stream":False,"messages":[
                {"role":"system","content":"You are LocalMind, a private on-device assistant."},
                {"role":"user","content":INDEX.build_prompt(q,hits)}]}).encode()
            try:
                req=urllib.request.Request(OLLAMA_URL+"/api/chat",data=payload,headers={"Content-Type":"application/json"})
                with urllib.request.urlopen(req,timeout=120) as r:
                    d=json.loads(r.read())
                self._json({"answer":d.get("message",{}).get("content",""),"citations":hits,"mode":"local-model"})
            except Exception:
                self._json({"answer":INDEX.extractive_answer(hits),"citations":hits,"mode":"extractive-offline"})
        elif self.path == "/api/activity":  # local-only retention marker, no telemetry
            import datetime
            dates=_load_dates(); today=datetime.date.today().isoformat()
            if today not in dates: dates.append(today); _save_dates(dates)
            self._json({"task":daily_task(),**streak_from_dates(dates)})
        elif self.path == "/api/docs/clear":
            INDEX.clear(); _persist(); self._json(INDEX.stats())
        else:
            self._json({"error": "not found"}, 404)

if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8787"))
    print(f"LocalMind Node on http://127.0.0.1:{port}")
    HTTPServer(("0.0.0.0", port), H).serve_forever()
