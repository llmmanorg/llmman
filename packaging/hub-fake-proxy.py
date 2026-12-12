#!/usr/bin/env python3
"""A forward proxy that sends every request to one upstream, whatever host it names.

Lets a client that insists on a fixed registry name (ollama's hf.co/OWNER/REPO:QUANT) reach a
test hub through HTTP_PROXY, with no change to /etc/hosts or any system setting.
Usage: hub-fake-proxy.py LISTEN_PORT UPSTREAM_HOST:PORT
"""
import http.client
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

PORT, UPSTREAM = int(sys.argv[1]), sys.argv[2]


class Proxy(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def handle_any(self):
        parts = urlsplit(self.path)
        path = parts.path + ("?" + parts.query if parts.query else "")
        host = parts.netloc or self.headers.get("Host", "")
        conn = http.client.HTTPConnection(UPSTREAM, timeout=120)
        headers = {k: v for k, v in self.headers.items() if k.lower() not in ("proxy-connection", "connection")}
        headers["Host"] = host
        length = int(self.headers.get("Content-Length", 0) or 0)
        body = self.rfile.read(length) if length else None
        conn.request(self.command, path, body=body, headers=headers)
        r = conn.getresponse()
        self.send_response(r.status)
        for k, v in r.getheaders():
            if k.lower() not in ("connection", "transfer-encoding"):
                self.send_header(k, v)
        self.send_header("Connection", "close")
        self.end_headers()
        if self.command != "HEAD":
            while chunk := r.read(1 << 20):
                self.wfile.write(chunk)
        self.close_connection = True

    do_GET = do_HEAD = do_POST = do_PUT = handle_any

    def log_message(self, fmt, *args):
        sys.stderr.write("proxy: " + fmt % args + "\n")


ThreadingHTTPServer(("127.0.0.1", PORT), Proxy).serve_forever()
