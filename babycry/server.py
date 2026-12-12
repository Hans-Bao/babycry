"""零依赖 HTTP 服务（标准库）。

POST /v1/analyze   body: WAV 二进制；可选查询参数 minutes_since_feed / minutes_awake /
                   minutes_since_diaper / age_weeks / top_k  → JSON 结果
GET  /v1/health    → {"status": "ok", "version": ...}
GET  /v1/manifest  → 组件清单
"""
from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from . import __version__
from .analyzer import Analyzer
from .plugin import get_manifest

MAX_BYTES = 10 * 1024 * 1024
CONTEXT_KEYS = ("minutes_since_feed", "minutes_awake", "minutes_since_diaper", "age_weeks")


def make_handler(analyzer: Analyzer):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, obj: dict):
            body = json.dumps(obj, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(body)

        def do_OPTIONS(self):  # CORS 预检
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.end_headers()

        def do_GET(self):
            path = urlparse(self.path).path
            if path == "/v1/health":
                self._send(200, {"status": "ok", "version": __version__})
            elif path == "/v1/manifest":
                self._send(200, get_manifest())
            else:
                self._send(404, {"status": "error", "error": "not found"})

        def do_POST(self):
            u = urlparse(self.path)
            if u.path != "/v1/analyze":
                return self._send(404, {"status": "error", "error": "not found"})
            n = int(self.headers.get("Content-Length") or 0)
            if n <= 0 or n > MAX_BYTES:
                return self._send(413 if n > MAX_BYTES else 400,
                                  {"status": "error", "error": "需要 WAV 请求体（≤10MB）"})
            body = self.rfile.read(n)
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            try:
                ctx = {k: float(q[k]) for k in CONTEXT_KEYS if k in q}
                top_k = int(q.get("top_k", 3))
                self._send(200, analyzer.analyze(body, top_k=top_k, context=ctx))
            except ValueError as e:
                self._send(400, {"status": "error", "error": str(e)})

        def log_message(self, *args):  # 安静
            pass

    return Handler


def make_server(host: str = "127.0.0.1", port: int = 8765, analyzer: Analyzer | None = None) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), make_handler(analyzer or Analyzer()))


def serve(host: str = "127.0.0.1", port: int = 8765):
    srv = make_server(host, port)
    print(f"babycry {__version__} 正在监听 http://{host}:{srv.server_address[1]}")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
