"""TEST HELPER, not a model: a tiny HTTP server that speaks like llama.cpp and gives scripted answers.

python tests/stub_llama_server.py -m FILE --host H --port P [llama.cpp flags, ignored]
"""

import argparse
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class Stub(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, answers=(), port=0, pause=0.0):
        super().__init__(("127.0.0.1", port), Handler)
        self.answers, self.pause = list(answers), pause
        self.requests, self.broken_off = [], threading.Event()
        self.url = f"http://127.0.0.1:{self.server_address[1]}"

    def __enter__(self):
        threading.Thread(target=self.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *_):
        self.shutdown()
        self.server_close()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def reply(self, data, status=200):
        body = json.dumps(data).encode()
        self.send_response(status)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self.reply({"status": "ok"} if self.path == "/health" else {"data": [{"id": "/models/stub.gguf"}]})

    def do_POST(self):
        self.server.requests.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
        answer = self.server.answers.pop(0)
        if isinstance(answer, dict):
            return self.reply({"error": answer}, 400)
        self.send_response(200)
        self.end_headers()
        pieces = answer.split(" ")
        try:
            for i, piece in enumerate(pieces):
                self.event(choices=[{"delta": {"content": piece if i == 0 else f" {piece}"}}])
                time.sleep(self.server.pause)
            self.event(choices=[{"delta": {}, "finish_reason": "stop"}])
            self.event(choices=[], usage={"completion_tokens": len(pieces)},
                       timings={"predicted_per_second": 50.0})  # fmt: skip
            self.wfile.write(b"data: [DONE]\n\n")
        except OSError:
            self.server.broken_off.set()

    def event(self, **data):
        self.wfile.write(f"data: {json.dumps(data)}\n\n".encode())
        self.wfile.flush()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int)
    ap.add_argument("-m")
    args, _ = ap.parse_known_args()
    print("stub server, no model")
    if "broken" in args.m:
        raise SystemExit("error: this file cannot be loaded")
    Stub(port=args.port).serve_forever()
