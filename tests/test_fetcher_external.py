import gzip
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from src import config, fetcher
from src.fetcher import BlockedAddress, FetchError, fetch_html, is_public_ip

PAGE = "<html><body><p>Booking fee £3.50</p></body></html>".encode("utf-8")
STATE = {
    "robots_status": 200,
    "robots_body": "User-agent: *\nDisallow: /private\n",
    "agents": [],
    "port": 0,
}


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, ctype, body, extra=None):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        STATE["agents"].append(self.headers.get("User-Agent"))
        port = STATE["port"]
        if self.path == "/robots.txt":
            self._send(STATE["robots_status"], "text/plain", STATE["robots_body"].encode())
        elif self.path in ("/page", "/private"):
            self._send(200, "text/html; charset=utf-8", PAGE)
        elif self.path == "/redir-ok":
            self.send_response(302)
            self.send_header("Location", "/page")
            self.end_headers()
        elif self.path == "/redir-local":
            self.send_response(302)
            self.send_header("Location", f"http://127.0.0.1:{port}/page")
            self.end_headers()
        elif self.path == "/redir-loop":
            self.send_response(302)
            self.send_header("Location", "/redir-loop")
            self.end_headers()
        elif self.path == "/bomb":
            self._send(200, "text/html", gzip.compress(b"a" * 200_000), {"Content-Encoding": "gzip"})
        elif self.path == "/drip":
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.end_headers()
            try:
                for _ in range(10):
                    self.wfile.write(b"<p>x</p>")
                    self.wfile.flush()
                    time.sleep(0.3)
            except OSError:
                pass
        else:
            self._send(404, "text/html", b"nope")

    def log_message(self, *args):
        pass


@pytest.fixture()
def shop(monkeypatch):
    """A fake 'public' site: shop.test resolves to our local server, which we pretend is public."""
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_port
    threading.Thread(target=server.serve_forever, daemon=True).start()
    STATE.update(robots_status=200, robots_body="User-agent: *\nDisallow: /private\n", agents=[], port=port)

    real_resolve = fetcher._resolve
    monkeypatch.setattr(
        fetcher,
        "_resolve",
        lambda host, p: [(socket.AF_INET, ("127.0.0.1", p))] if host == "shop.test" else real_resolve(host, p),
    )
    real_public = fetcher.is_public_ip
    monkeypatch.setattr(fetcher, "is_public_ip", lambda ip: ip == "127.0.0.1" or real_public(ip))
    monkeypatch.setattr(fetcher, "EXTERNAL_PORTS", {80, 443, port})
    monkeypatch.setattr(config, "ALLOW_EXTERNAL_SITES", True)
    monkeypatch.setattr(config, "EXTERNAL_MIN_SECONDS", 0.0)
    fetcher._robots_cache.clear()
    fetcher._last_hit.clear()
    yield f"http://shop.test:{port}"
    server.shutdown()


@pytest.mark.parametrize(
    "address",
    [
        "127.0.0.1", "10.0.0.1", "172.16.5.4", "192.168.1.1", "169.254.169.254", "100.64.0.1",
        "0.0.0.0", "224.0.0.1", "240.0.0.1", "::1", "fe80::1", "fc00::1",
        "::ffff:127.0.0.1", "::ffff:10.0.0.1", "2002:7f00:1::", "64:ff9b::a00:1", "2001::1",
    ],
)
def test_non_public_addresses_are_rejected(address):
    assert is_public_ip(address) is False


@pytest.mark.parametrize("address", ["8.8.8.8", "93.184.216.34", "2606:4700:4700::1111"])
def test_public_addresses_are_accepted(address):
    assert is_public_ip(address) is True


def test_public_sites_are_off_by_default(monkeypatch):
    monkeypatch.setattr(config, "ALLOW_EXTERNAL_SITES", False)
    with pytest.raises(FetchError, match="not allowed.*ALLOW_EXTERNAL_SITES"):
        fetch_html("https://example.com/")


@pytest.mark.parametrize(
    "url, message",
    [
        ("file:///etc/passwd", "http and https"),
        ("ftp://example.com/x", "http and https"),
        ("http://user:pass@example.com/", "user name or password"),
        ("http://example.com:22/", "Port 22"),
        ("http://example.com:3306/", "Port 3306"),
        ("http://192.168.1.1/", "not a public address"),
        ("http://169.254.169.254/latest/meta-data/", "not a public address"),
        ("http://[::1]/", "not a public address"),
        ("http://10.0.0.5:80/admin", "not a public address"),
    ],
)
def test_unsafe_urls_are_refused_when_public_sites_are_on(monkeypatch, url, message):
    monkeypatch.setattr(config, "ALLOW_EXTERNAL_SITES", True)
    with pytest.raises(FetchError, match=message):
        fetch_html(url)


@pytest.mark.parametrize(
    "resolved",
    [
        ["169.254.169.254"],            # cloud metadata address
        ["127.0.0.1"],                  # a public-looking name that points at this machine
        ["10.0.0.5"],
        ["8.8.8.8", "192.168.0.10"],    # a mixed answer is refused too
        ["::ffff:127.0.0.1"],
    ],
)
def test_a_name_that_resolves_to_a_private_address_is_blocked_before_connecting(monkeypatch, resolved):
    monkeypatch.setattr(config, "ALLOW_EXTERNAL_SITES", True)
    monkeypatch.setattr(
        fetcher,
        "_resolve",
        lambda host, port: [(socket.AF_INET6 if ":" in ip else socket.AF_INET, (ip, port)) for ip in resolved],
    )
    fetcher._robots_cache.clear()
    with pytest.raises(BlockedAddress, match="non-public"):
        fetch_html("http://evil.test/")


def test_public_page_is_fetched_with_an_honest_user_agent(shop, monkeypatch):
    monkeypatch.setattr(config, "FETCH_CONTACT", "https://example.org/contact")
    assert "£3.50" in fetch_html(f"{shop}/page")
    agents = STATE["agents"]
    assert all("DarkPatternGuard" in a for a in agents) and "example.org/contact" in agents[-1]


def test_robots_txt_disallow_is_obeyed(shop):
    with pytest.raises(FetchError, match="robots"):
        fetch_html(f"{shop}/private")
    assert "£3.50" in fetch_html(f"{shop}/page")


@pytest.mark.parametrize("status, allowed", [(404, True), (403, False), (401, False)])
def test_robots_status_rules(shop, status, allowed):
    STATE["robots_status"] = status
    if allowed:
        assert "£3.50" in fetch_html(f"{shop}/page")
    else:
        with pytest.raises(FetchError, match="robots"):
            fetch_html(f"{shop}/page")


def test_unreadable_robots_means_do_not_fetch(shop):
    STATE["robots_status"] = 503
    with pytest.raises(FetchError, match="robots.txt"):
        fetch_html(f"{shop}/page")


def test_crawl_delay_and_spacing_between_requests(shop, monkeypatch):
    slept = []
    monkeypatch.setattr(fetcher.time, "sleep", lambda s: slept.append(s))
    monkeypatch.setattr(config, "EXTERNAL_MIN_SECONDS", 5.0)
    fetch_html(f"{shop}/page")
    assert slept == []                       # the first request goes straight through
    fetch_html(f"{shop}/page")
    assert len(slept) == 1 and 4.0 < slept[0] <= 5.0
    STATE["robots_body"] = "User-agent: *\nCrawl-delay: 12\n"
    fetcher._robots_cache.clear()
    fetcher._last_hit.clear()
    slept.clear()
    fetch_html(f"{shop}/page")
    fetch_html(f"{shop}/page")
    assert 11.0 < slept[0] <= 12.0           # the site's own crawl-delay wins


def test_refuses_to_queue_for_too_long(shop, monkeypatch):
    monkeypatch.setattr(fetcher.time, "sleep", lambda s: None)
    monkeypatch.setattr(config, "EXTERNAL_MIN_SECONDS", 100.0)
    fetch_html(f"{shop}/page")
    with pytest.raises(FetchError, match="Too soon"):
        fetch_html(f"{shop}/page")


def test_redirect_within_the_site_is_followed(shop):
    assert "£3.50" in fetch_html(f"{shop}/redir-ok")


def test_redirect_to_a_local_address_is_blocked(shop):
    with pytest.raises(BlockedAddress, match="local address"):
        fetch_html(f"{shop}/redir-local")


def test_redirect_loop_stops(shop):
    with pytest.raises(FetchError, match="Too many redirects"):
        fetch_html(f"{shop}/redir-loop")


def test_decompressed_size_is_capped(shop, monkeypatch):
    monkeypatch.setattr(fetcher, "MAX_BYTES", 10_000)
    with pytest.raises(FetchError, match="larger than"):
        fetch_html(f"{shop}/bomb")


def test_slow_drip_server_hits_the_overall_deadline(shop, monkeypatch):
    monkeypatch.setattr(fetcher, "MAX_SECONDS", 1)
    with pytest.raises(FetchError, match="longer than 1 seconds"):
        fetch_html(f"{shop}/drip")


def test_http_404_is_an_error(shop):
    with pytest.raises(FetchError, match="HTTP 404"):
        fetch_html(f"{shop}/missing")


def test_proxy_environment_variables_are_ignored(shop, monkeypatch):
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:9")
    monkeypatch.setenv("http_proxy", "http://127.0.0.1:9")
    assert "£3.50" in fetch_html(f"{shop}/page")