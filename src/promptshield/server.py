"""Local dashboard server. Serves metrics and classifies text. Never serves dataset rows."""
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

STATIC_DIR = Path(__file__).resolve().parent / "static"
MAX_BODY = 20_000


def _read_json(path):
    path = Path(path)
    if not path.is_file():
        return None
    return json.loads(path.read_text())


def dashboard_payload(root):
    root = Path(root)
    reports = root / "reports"
    manifest = _read_json(root / "data" / "split_manifest.json") or {}
    bag_ready = all((root / "artifacts" / "bag" / name).is_file() for name in ("model.pt", "vocab.json", "config.json"))
    bert_ready = (root / "artifacts" / "bert" / "promptshield.json").is_file()
    return {
        "project": "PromptShield",
        "note": "Portfolio prototype. Not a production security control.",
        "split_id": manifest.get("split_id"),
        "used_rows": manifest.get("used_rows"),
        "class_counts": manifest.get("class_counts"),
        "source": manifest.get("source"),
        "models": {
            "bag": {"ready": bag_ready, "artifact": "artifacts/bag"},
            "bert": {"ready": bert_ready, "artifact": "artifacts/bert"},
        },
        "baseline": _read_json(reports / "baseline.json"),
        "bag_val": _read_json(reports / "bag-0.1.0_val.json"),
        "bag_test": _read_json(reports / "bag-0.1.0_test.json"),
        "bert_val": _read_json(reports / "bert-0.1.0_val.json"),
        "bert_test": _read_json(reports / "bert-0.1.0_test.json"),
        "history": _read_json(reports / "history.json"),
        "bert_history": _read_json(reports / "bert_history.json"),
        "runtime": _read_json(reports / "runtime.json"),
        "errors": _read_json(reports / "error_stats.json"),
        "bert_errors": _read_json(reports / "bert_error_stats.json"),
    }


def classify_text(root, text, model):
    root = Path(root)
    from .review import apply_review

    if model == "bert":
        from .finetune_bert import BertClassifier

        result = BertClassifier(root / "artifacts" / "bert").classify(text)
    else:
        from .predict import Classifier

        result = Classifier(root / "artifacts" / "bag").classify(text)
    return apply_review(result, text)


class DashboardHandler(BaseHTTPRequestHandler):
    root = Path(".")

    def log_message(self, format, *args):
        return

    def _send(self, code, body, content_type):
        data = body if isinstance(body, bytes) else body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _json(self, code, obj):
        self._send(code, json.dumps(obj), "application/json; charset=utf-8")

    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/api/dashboard":
            self._json(200, dashboard_payload(self.root))
            return
        if path == "/":
            path = "/index.html"
        file_path = (STATIC_DIR / path.lstrip("/")).resolve()
        if STATIC_DIR not in file_path.parents and file_path != STATIC_DIR:
            self._json(403, {"error": "Forbidden"})
            return
        if not file_path.is_file():
            self._json(404, {"error": "Not found"})
            return
        types = {".html": "text/html; charset=utf-8", ".css": "text/css; charset=utf-8", ".js": "text/javascript; charset=utf-8"}
        self._send(200, file_path.read_bytes(), types.get(file_path.suffix, "application/octet-stream"))

    def do_POST(self):
        if urlparse(self.path).path != "/api/predict":
            self._json(404, {"error": "Not found"})
            return
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0 or length > MAX_BODY:
            self._json(400, {"error": "Request body is missing or too large"})
            return
        try:
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            text = payload.get("text", "")
            model = payload.get("model", "bag")
            if model not in {"bag", "bert"}:
                raise ValueError("model must be 'bag' or 'bert'")
            self._json(200, classify_text(self.root, text, model))
        except (FileNotFoundError, ValueError, KeyError, json.JSONDecodeError) as e:
            self._json(400, {"error": str(e)})


def serve(root=".", host="127.0.0.1", port=8765):
    handler = type("BoundDashboardHandler", (DashboardHandler,), {"root": Path(root).resolve()})
    httpd = ThreadingHTTPServer((host, port), handler)
    print(json.dumps({"url": f"http://{host}:{port}", "root": str(Path(root).resolve())}))
    httpd.serve_forever()
