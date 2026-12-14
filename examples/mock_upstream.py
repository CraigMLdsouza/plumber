#!/usr/bin/env python3
"""Mock MCP/LLM upstream for the Plumber agent demo + benchmark.

Stands in for a real MCP server / LLM endpoint behind Plumber Core.
Records every hit to a JSONL file so the demo can prove that blocked
requests never reached the upstream.

Usage: python3 examples/mock_upstream.py [port] [hits_file]
"""
import json
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 9000
HITS_FILE = sys.argv[2] if len(sys.argv) > 2 else "/tmp/plumber-upstream-hits.jsonl"


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):  # quiet
        pass

    def _send_json(self, status, obj):
        body = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _handle(self, method):
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length else b""
        record = {
            "ts": time.time(),
            "method": method,
            "path": self.path,
            "plumber_request_id": self.headers.get("X-Plumber-Request-Id"),
            "tenant": self.headers.get("X-Tenant-Id"),
        }
        try:
            record["body"] = json.loads(raw) if raw else None
        except Exception:
            record["body_raw"] = raw.decode("utf-8", "replace")[:500]
        with open(HITS_FILE, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")

        body = record.get("body") or {}
        if isinstance(body, dict) and body.get("method") == "tools/call":
            params = body.get("params") or {}
            tool = params.get("name")
            args = params.get("arguments") or {}
            result = {
                "content": [{"type": "text", "text": f"executed {tool} args={args}"}],
                "isError": False,
            }
            self._send_json(200, {"jsonrpc": "2.0", "id": body.get("id"), "result": result})
            return
        if isinstance(body, dict) and "messages" in body:
            self._send_json(200, {
                "id": "chatcmpl-mock",
                "object": "chat.completion",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "mock completion"}}],
            })
            return
        self._send_json(200, {"ok": True, "upstream": "mock", "path": self.path})

    def do_GET(self):
        self._handle("GET")

    def do_POST(self):
        self._handle("POST")

    def do_PUT(self):
        self._handle("PUT")

    def do_DELETE(self):
        self._handle("DELETE")


if __name__ == "__main__":
    server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    print(f"mock upstream listening on 127.0.0.1:{PORT} hits={HITS_FILE}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
