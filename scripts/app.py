"""Phase 13 - the drug explorer: a small local web app. Pick a medicine, see its reviews and the analysis.

Standard library only (no new dependency). It serves on 127.0.0.1, so it can be opened only from this computer; no review
text leaves the machine. Stop it with Ctrl+C.

Usage:
    python scripts/app.py                 # then open http://127.0.0.1:8765
    python scripts/app.py --port 9000 --no-browser
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from adr import config
from adr.explorer import Explorer

PAGE = config.ROOT / "app" / "index.html"
MAX_BODY = 20_000


class State:
    explorer: Explorer | None = None
    artifacts: dict | None = None
    artifacts_error: str = ""
    lock = threading.Lock()


def get_artifacts():
    with State.lock:
        if State.artifacts is None and not State.artifacts_error:
            try:
                from adr import inference
                State.artifacts = inference.load_artifacts()
            except Exception as e:   # models not trained yet, or an optional package missing
                State.artifacts_error = f"{type(e).__name__}: {e}"
        return State.artifacts


def analyze_text(body: dict) -> dict:
    text = str(body.get("text", "")).strip()
    if len(text) < 3:
        return {"error": "Paste a review first."}
    if len(text) > MAX_BODY:
        return {"error": f"Review too long (limit {MAX_BODY:,} characters)."}
    art = get_artifacts()
    if art is None:
        return {"error": f"The trained models could not be loaded ({State.artifacts_error}). Run scripts/12_train.py first."}
    from adr import inference
    r = inference.analyze(text, str(body.get("drug", "")), str(body.get("condition", "")) or "Unknown", art)
    r["mentions"] = [{k: (bool(v) if k in ("negated", "matches_condition") else v) for k, v in m.items()} for m in r["mentions"]]
    return r


class Handler(BaseHTTPRequestHandler):
    server_version = "ADRExplorer"

    def log_message(self, fmt, *a):          # keep the console quiet
        pass

    def _send(self, code: int, payload, ctype="application/json; charset=utf-8"):
        raw = payload if isinstance(payload, bytes) else json.dumps(payload, default=str).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def _host_ok(self) -> bool:
        """Only requests addressed to this computer (blocks DNS-rebinding from a web page)."""
        host = (self.headers.get("Host") or "").split(":")[0].lower()
        return host in ("127.0.0.1", "localhost")

    def do_GET(self):
        if not self._host_ok():
            return self._send(403, {"error": "local access only"})
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        ex = State.explorer
        try:
            if u.path in ("/", "/index.html"):
                return self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            if u.path == "/api/drugs":
                return self._send(200, ex.drugs())
            if u.path == "/api/profile":
                return self._send(200, ex.profile(q.get("drug", "")))
            if u.path == "/api/reviews":
                return self._send(200, ex.reviews_of(q.get("drug", ""), q.get("adr", ""), q.get("flagged", ""), q.get("q", ""),
                                                     int(q.get("page", 1)), int(q.get("per_page", 15))))
            if u.path == "/api/walkthrough":
                name = q.get("drug", "")
                ex_ = ex.pick_example(name, int(q.get("i", 0)))
                out = {"drug": name, "example": ex_, "funnel": ex.funnel(name), "profile": ex.profile(name)}
                art = get_artifacts()
                if art is not None and ex_ is not None:
                    from adr import inference
                    an = inference.analyze(ex_["raw"], name, ex_["condition"], art)
                    an["mentions"] = [{k: (bool(v) if k in ("negated", "matches_condition") else v) for k, v in m.items()} for m in an["mentions"]]
                    out["analysis"] = an
                else:
                    out["analysis_error"] = State.artifacts_error or "models not loaded"
                return self._send(200, out)
            if u.path == "/api/status":
                return self._send(200, {"drugs": len(ex.by_drug), "reviews": len(ex.reviews), "models": get_artifacts() is not None,
                                        "models_error": State.artifacts_error})
            return self._send(404, {"error": "not found"})
        except KeyError:
            return self._send(404, {"error": "unknown drug"})
        except ValueError as e:
            return self._send(400, {"error": str(e)})

    def do_POST(self):
        if not self._host_ok():
            return self._send(403, {"error": "local access only"})
        if urlparse(self.path).path != "/api/analyze":
            return self._send(404, {"error": "not found"})
        n = int(self.headers.get("Content-Length", 0))
        if n > MAX_BODY * 3:
            return self._send(413, {"error": "too large"})
        try:
            body = json.loads(self.rfile.read(n) or b"{}")
        except json.JSONDecodeError:
            return self._send(400, {"error": "bad request"})
        return self._send(200, analyze_text(body))


def make_server(port: int = 8765) -> ThreadingHTTPServer:
    if State.explorer is None:
        t = time.time()
        State.explorer = Explorer.from_disk()
        print(f"loaded {len(State.explorer.reviews):,} reviews in {time.time() - t:.0f}s", flush=True)
    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()
    needed = [config.DATA_INTERIM / n for n in ("reviews_clean.parquet", "sentiment.parquet", "adr_flags.parquet", "adr_mentions.parquet")]
    miss = [p.name for p in needed if not p.exists()]
    if miss:
        print(f"STOPPED: run the earlier steps first (python scripts/run_all.py). Missing: {miss}")
        return 1
    srv = make_server(args.port)
    url = f"http://127.0.0.1:{args.port}"
    print(f"Drug explorer running at {url}  (Ctrl+C to stop)", flush=True)
    if not args.no_browser:
        webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")
    return 0


if __name__ == "__main__":
    sys.exit(main())
