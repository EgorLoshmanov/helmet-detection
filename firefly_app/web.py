from __future__ import annotations

import ipaddress
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import re
from urllib.parse import urlsplit


SOCKET_TIMEOUT_SECONDS = 5
HOST_HEADER = re.compile(r"(?:[A-Za-z0-9.-]+|\[[0-9A-Fa-f:.]+\])(?::[0-9]{1,5})?")


def host_allowed(header: str | None, allowed: frozenset[str]) -> bool:
    """Reject DNS rebinding: a rebound page always sends the attacker's name.

    IP literals and localhost cannot be rebound, so they are always accepted;
    any other name must be listed explicitly. The port is not compared, so an
    SSH tunnel on a different local port keeps working.
    """
    if header is None:
        return True  # HTTP/1.0 only; the handler requires Host for HTTP/1.1
    if not HOST_HEADER.fullmatch(header):
        return False
    try:
        # Rejects what the pattern lets through, such as "[127.0.0.1]".
        name = (urlsplit("//" + header).hostname or "").rstrip(".")
    except ValueError:
        return False
    if name == "localhost" or name in allowed:
        return True
    try:
        ipaddress.ip_address(name)
    except ValueError:
        return False
    return True


def make_server(monitor, host: str, port: int, allowed_hosts: tuple[str, ...] = ()) -> ThreadingHTTPServer:
    index = (Path(__file__).parent / "static" / "index.html").read_bytes()
    allowed = {name.lower().rstrip(".") for name in allowed_hosts}
    try:
        ipaddress.ip_address(host)
    except ValueError:
        if host:
            allowed.add(host.lower().rstrip("."))
    allowed = frozenset(allowed)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args) -> None:
            pass

        def setup(self) -> None:
            super().setup()
            self.connection.settimeout(SOCKET_TIMEOUT_SECONDS)

        def reply(self, body: bytes, content_type: str, status: int = 200) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def json(self, value, status=200) -> None:
            self.reply(json.dumps(value, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8", status)

        def host_rejected(self) -> bool:
            hosts = self.headers.get_all("Host") or []
            # RFC 9112: an HTTP/1.1 request needs exactly one Host. A second one
            # would let a client have one value checked and another acted on.
            if len(hosts) > 1 or (not hosts and self.request_version != "HTTP/1.0"):
                self.json({"error": "Exactly one Host header is required"}, 400)
                return True
            if host_allowed(hosts[0] if hosts else None, allowed):
                return False
            self.json({"error": "Host not allowed; see --allowed-host"}, 403)
            return True

        def do_GET(self) -> None:
            if self.host_rejected():
                return
            route = urlsplit(self.path).path
            if route == "/":
                self.reply(index, "text/html; charset=utf-8")
            elif route == "/api/status":
                self.json(monitor.snapshot()[0])
            elif route == "/api/settings":
                self.json(monitor.settings())
            elif route == "/api/events":
                self.json(monitor.journal.recent())
            elif route == "/api/metrics.csv":
                self.reply(monitor.metrics_csv().encode("utf-8"), "text/csv; charset=utf-8")
            elif route == "/frame.jpg":
                jpeg = monitor.snapshot()[1]
                if jpeg is None:
                    self.json({"error": "Frame unavailable"}, 503)
                else:
                    self.reply(jpeg, "image/jpeg")
            elif match := re.fullmatch(r"/snapshots/([1-9][0-9]{0,18})\.jpg", route):
                jpeg = monitor.journal.snapshot(int(match[1]))
                if jpeg is None:
                    self.json({"error": "Snapshot not found"}, 404)
                else:
                    self.reply(jpeg, "image/jpeg")
            else:
                self.json({"error": "Not found"}, 404)

        def do_POST(self) -> None:
            if self.host_rejected():
                return
            if self.path != "/api/settings":
                self.json({"error": "Not found"}, 404)
                return
            # Browser writes must originate from this panel, with JSON content.
            origin = self.headers.get("Origin")
            if origin and origin != f"http://{self.headers.get('Host')}":
                self.json({"error": "Cross-origin write rejected"}, 403)
                return
            if self.headers.get("Content-Type", "").split(";")[0] != "application/json":
                self.json({"error": "Expected application/json"}, 415)
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 8192:
                    raise ValueError("Body must be between 1 and 8192 bytes")
            except ValueError as exc:
                self.json({"error": str(exc)}, 400)
                return
            # A slow or vanished client is not a storage failure, so read errors
            # get their own status instead of the 500 reserved for save_config.
            try:
                body = self.rfile.read(length)
            except OSError as exc:
                self.close_connection = True
                try:
                    self.json({"error": f"Could not read the request body: {exc}"}, 408)
                except OSError:
                    pass
                return
            if len(body) != length:
                self.json({"error": "Request body is shorter than Content-Length"}, 400)
                return
            try:
                self.json(monitor.configure(json.loads(body)))
            except (ValueError, RecursionError) as exc:
                self.json({"error": str(exc)}, 400)
            except OSError as exc:
                self.json({"error": f"Could not save settings: {exc}"}, 500)

    return ThreadingHTTPServer((host, port), Handler)
