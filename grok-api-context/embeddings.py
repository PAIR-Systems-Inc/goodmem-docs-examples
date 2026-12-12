"""Small, deterministic local test double for the OpenAI embeddings endpoint."""
import hashlib
import json
import math
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

DIM = 384
MODEL = "fixture-token-counts"
BASE = "http://probe:8089/v1"


def vector(text):
    counts = [0] * DIM
    for token in re.findall(r"\w+", text.casefold()):
        index = int(hashlib.sha256(token.encode()).hexdigest(), 16) % DIM
        counts[index] += 1
    norm = math.sqrt(sum(c * c for c in counts)) or 1
    return [c / norm for c in counts]


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        if self.path != "/v1/embeddings":
            self.send_error(404)
            return
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        texts = body["input"]
        if isinstance(texts, str):
            texts = [texts]
        data = [{"object": "embedding", "index": i, "embedding": vector(text)}
                for i, text in enumerate(texts)]
        response = json.dumps({
            "object": "list", "model": body["model"], "data": data,
            "usage": {"prompt_tokens": 0, "total_tokens": 0},
        }).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(response)))
        self.end_headers()
        self.wfile.write(response)


def serve():
    server = ThreadingHTTPServer(("0.0.0.0", 8089), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


if __name__ == "__main__":
    ThreadingHTTPServer(("0.0.0.0", 8089), Handler).serve_forever()
