import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import pytest
from src import config
from src.fetcher import FetchError, MAX_BYTES, _decode, fetch_html


class _MockHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass  # Keep test output clean

    def do_GET(self):
        if self.path == "/utf8-no-charset":
            body = "<p>Booking fee £3.50</p>".encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/latin1":
            body = "<p>Total £10.00</p>".encode("latin-1")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=latin-1")
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/redirect":
            # allow_redirects=False in fetch_html prevents contacting example.com
            self.send_response(302)
            self.send_header("Location", "http://example.com")
            self.end_headers()
        elif self.path == "/json":
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"ok": true}')
        elif self.path == "/too-big":
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.end_headers()
            self.wfile.write(b"a" * (MAX_BYTES + 10))
        elif self.path == "/slow":
            time.sleep(1.5)
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.end_headers()
            self.wfile.write(b"<p>late</p>")
        else:
            self.send_response(404)
            self.end_headers()


@pytest.fixture(scope="module")
def local_server():
    server = ThreadingHTTPServer(("127.0.0.1", 0), _MockHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{port}"
    server.shutdown()


def test_pound_sign_survives_without_charset(local_server):
    assert "£3.50" in fetch_html(f"{local_server}/utf8-no-charset")


def test_declared_latin1_decodes_correctly(local_server):
    assert "£10.00" in fetch_html(f"{local_server}/latin1")


def test_external_host_is_blocked(monkeypatch):
    monkeypatch.setattr(config, "ALLOW_EXTERNAL_SITES", False)
    with pytest.raises(FetchError, match="not allowed"):
        fetch_html("https://example.com")


def test_redirect_raises_fetch_error(local_server):
    with pytest.raises(FetchError, match="Redirects"):
        fetch_html(f"{local_server}/redirect")


def test_non_html_raises_fetch_error(local_server):
    with pytest.raises(FetchError, match="Not an HTML page"):
        fetch_html(f"{local_server}/json")


def test_404_raises_fetch_error(local_server):
    with pytest.raises(FetchError):
        fetch_html(f"{local_server}/missing")


def test_oversize_page_raises_fetch_error(local_server):
    with pytest.raises(FetchError, match="larger than"):
        fetch_html(f"{local_server}/too-big")


def test_refused_connection_raises_fetch_error():
    with pytest.raises(FetchError):
        fetch_html("http://127.0.0.1:1")


def test_slow_server_raises_fetch_error(local_server):
    with pytest.raises(FetchError):
        fetch_html(f"{local_server}/slow", timeout=(1, 0.3))


def test_localhost_name_is_allowed(local_server):
    url = local_server.replace("127.0.0.1", "localhost")
    assert "£3.50" in fetch_html(f"{url}/utf8-no-charset")


def test_decode_unknown_charset_falls_back_to_utf8():
    assert _decode("£".encode("utf-8"), "text/html; charset=nonsense") == "£"


def test_decode_invalid_utf8_falls_back_to_cp1252():
    assert _decode("£".encode("cp1252"), "text/html") == "£"