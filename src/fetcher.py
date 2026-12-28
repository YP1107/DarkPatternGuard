"""
Fetch HTML for the watcher.

- Local mock shops (127.0.0.1 / localhost) are always allowed.
- Public websites are allowed only when ALLOW_EXTERNAL_SITES=true, and then:
  every connection is checked, so a name that points at a private address is refused;
  robots.txt is obeyed; requests to one site are spaced out; size, time and redirects are capped.
- It reads plain HTML only. It does not run JavaScript, log in, or get around bot protection.
"""
import ipaddress
import socket
import threading
import time
from urllib import robotparser
from urllib.parse import urljoin, urlparse

import requests
from requests.adapters import HTTPAdapter
from urllib3.connection import HTTPConnection, HTTPSConnection
from urllib3.connectionpool import HTTPConnectionPool, HTTPSConnectionPool
from urllib3.exceptions import ConnectTimeoutError, NewConnectionError

from src import config

USER_AGENT_TOKEN = "DarkPatternGuard"
TIMEOUT = (5, 10)  # (connect, read) seconds
MAX_BYTES = 2_000_000
MAX_SECONDS = 30          # total time allowed for one page, however slowly it arrives
MAX_REDIRECTS = 5
LOCAL_HOSTS = {"127.0.0.1", "localhost"}
EXTERNAL_PORTS = {80, 443}
ROBOTS_MAX_BYTES = 500_000
ROBOTS_TTL = 3600
MAX_WAIT = 30             # longest we will pause to space out requests
_NAT64 = ipaddress.ip_network("64:ff9b::/96")
_robots_cache: dict = {}
_last_hit: dict = {}
_lock = threading.Lock()


class FetchError(Exception):
    """Raised when a page cannot be fetched safely."""


class BlockedAddress(FetchError):
    """Raised when a destination is not allowed."""


def user_agent() -> str:
    contact = f"; {config.FETCH_CONTACT}" if config.FETCH_CONTACT else ""
    return f"{USER_AGENT_TOKEN}/0.1 (personal research project{contact})"


# ---------- address checks ----------
def is_public_ip(address: str) -> bool:
    """True only for addresses on the public internet."""
    ip = ipaddress.ip_address(address)
    if isinstance(ip, ipaddress.IPv6Address):
        if ip.ipv4_mapped:
            ip = ip.ipv4_mapped
        elif ip.sixtofour:
            ip = ip.sixtofour
        elif ip.teredo is not None or ip in _NAT64:
            return False  # these can wrap a private IPv4 address
    return ip.is_global and not ip.is_multicast


def _resolve(host: str, port: int):
    infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    return [(family, sockaddr) for family, _, _, _, sockaddr in infos]


def _safe_create_connection(address, timeout, source_address=None, socket_options=None):
    """Resolve the name ONCE, check every address, then connect to one of those same addresses."""
    host, port = address
    host = host.strip("[]")
    infos = _resolve(host, port)
    if not infos:
        raise OSError(f"{host} did not resolve to any address")

    local_name = host.lower() in LOCAL_HOSTS
    for _, sockaddr in infos:
        ip = sockaddr[0]
        if local_name:
            if not ipaddress.ip_address(ip).is_loopback:
                raise BlockedAddress(f"{host} resolved to a non-loopback address ({ip}); blocked.")
        elif not is_public_ip(ip):
            raise BlockedAddress(f"{host} resolves to a non-public address ({ip}); blocked.")

    last_error = None
    for family, sockaddr in infos:
        sock = None
        try:
            sock = socket.socket(family, socket.SOCK_STREAM)
            for option in socket_options or ():
                sock.setsockopt(*option)
            if isinstance(timeout, (int, float)):
                sock.settimeout(timeout)
            if source_address:
                sock.bind(source_address)
            sock.connect(sockaddr)
            return sock
        except OSError as exc:
            last_error = exc
            if sock is not None:
                sock.close()
    raise last_error


def _new_conn(self):
    try:
        return _safe_create_connection(
            (self._dns_host, self.port), self.timeout, self.source_address, self.socket_options
        )
    except socket.timeout as exc:
        raise ConnectTimeoutError(self, f"Connection to {self.host} timed out.") from exc
    except FetchError:
        raise
    except OSError as exc:
        raise NewConnectionError(self, f"Failed to establish a new connection: {exc}") from exc


class _SafeHTTPConnection(HTTPConnection):
    _new_conn = _new_conn


class _SafeHTTPSConnection(HTTPSConnection):
    _new_conn = _new_conn


class _SafeHTTPPool(HTTPConnectionPool):
    ConnectionCls = _SafeHTTPConnection


class _SafeHTTPSPool(HTTPSConnectionPool):
    ConnectionCls = _SafeHTTPSConnection


class _SafeAdapter(HTTPAdapter):
    def init_poolmanager(self, connections, maxsize, block=False, **pool_kwargs):
        super().init_poolmanager(connections, maxsize, block, **pool_kwargs)
        self.poolmanager.pool_classes_by_scheme = {"http": _SafeHTTPPool, "https": _SafeHTTPSPool}


def _make_session() -> requests.Session:
    session = requests.Session()
    session.trust_env = False  # ignore proxy settings: a proxy would bypass the address checks
    adapter = _SafeAdapter(max_retries=0)
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    session.headers["User-Agent"] = user_agent()
    return session


# ---------- URL policy ----------
def _check_url(url: str, hop: int) -> str:
    """Return 'local' or 'external', or raise. hop > 0 means we arrived here by a redirect."""
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise FetchError("Only http and https links are allowed.")
    host = parsed.hostname
    if not host:
        raise FetchError("The URL has no host name.")
    if parsed.username or parsed.password:
        raise FetchError("URLs containing a user name or password are not allowed.")
    try:
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
    except ValueError:
        raise FetchError("The URL has an invalid port.") from None

    if host in LOCAL_HOSTS:
        if hop > 0:
            raise BlockedAddress("A redirect to a local address was blocked.")
        return "local"
    if not config.ALLOW_EXTERNAL_SITES:
        raise FetchError(
            f"Host {host!r} is not allowed. Only local mock shops are fetched "
            "unless ALLOW_EXTERNAL_SITES=true is set in .env."
        )
    if port not in EXTERNAL_PORTS:
        raise FetchError(f"Port {port} is not allowed for public sites (only {sorted(EXTERNAL_PORTS)}).")
    try:
        if not is_public_ip(host):
            raise BlockedAddress(f"{host} is not a public address; blocked.")
    except ValueError:
        pass  # a name, not an IP literal; it is checked when we connect
    return "external"


# ---------- politeness: robots.txt and spacing ----------
def _wait_turn(host: str, gap: float) -> None:
    with _lock:
        now = time.monotonic()
        wait = _last_hit.get(host, -1e9) + gap - now
        if wait > MAX_WAIT:
            raise FetchError(f"Too soon to fetch {host} again; try in {wait:.0f} seconds.")
        _last_hit[host] = now + max(wait, 0.0)
    if wait > 0:
        time.sleep(wait)


def _robots_info(session, origin: str) -> dict:
    cached = _robots_cache.get(origin)
    if cached and cached["expires"] > time.monotonic():
        return cached
    try:
        page = _fetch(
            session,
            origin + "/robots.txt",
            timeout=TIMEOUT,
            max_bytes=ROBOTS_MAX_BYTES,
            html_only=False,
            polite=False,
        )
    except BlockedAddress:
        raise
    except (FetchError, requests.RequestException) as exc:
        raise FetchError(f"Could not read robots.txt for {origin}, so the page was not fetched ({exc}).") from exc

    status = page["status"]
    info = {"parser": None, "disallow_all": False, "expires": time.monotonic() + ROBOTS_TTL}
    if status == 200:
        parser = robotparser.RobotFileParser()
        parser.parse(page["body"].decode("utf-8", errors="replace").splitlines())
        info["parser"] = parser
    elif status in (401, 403):
        info["disallow_all"] = True
    elif status >= 500:
        raise FetchError(f"robots.txt for {origin} returned HTTP {status}, so the page was not fetched.")
    _robots_cache[origin] = info
    return info


def _be_polite(session, url: str) -> None:
    parsed = urlparse(url)
    origin = f"{parsed.scheme}://{parsed.netloc}"
    info = _robots_info(session, origin)
    gap = config.EXTERNAL_MIN_SECONDS
    if info["disallow_all"] or (info["parser"] and not info["parser"].can_fetch(USER_AGENT_TOKEN, url)):
        raise FetchError(f"{parsed.hostname} asks robots not to fetch this page (robots.txt); skipped.")
    if info["parser"]:
        delay = info["parser"].crawl_delay(USER_AGENT_TOKEN)
        if delay:
            gap = max(gap, min(float(delay), MAX_WAIT))
    _wait_turn(parsed.hostname, gap)


# ---------- fetching ----------
def _decode(body: bytes, content_type: str) -> str:
    """Use the declared charset if there is one, otherwise assume UTF-8."""
    declared = None
    for part in content_type.split(";")[1:]:
        key, _, value = part.strip().partition("=")
        if key.lower() == "charset":
            declared = value.strip("\"' ")
    for encoding in (declared, "utf-8"):
        if not encoding:
            continue
        try:
            return body.decode(encoding)
        except (LookupError, UnicodeDecodeError):
            continue
    return body.decode("cp1252", errors="replace")


def _fetch(session, url, *, timeout, max_bytes, html_only, polite) -> dict:
    """One request, following redirects only for public sites. Returns status, headers, body, final url."""
    current = url
    started = time.monotonic()
    first_kind = None
    for hop in range(MAX_REDIRECTS + 1):
        kind = _check_url(current, hop)
        first_kind = first_kind or kind
        if kind == "external" and polite:
            _be_polite(session, current)

        with session.get(
            current,
            timeout=timeout,
            stream=True,
            allow_redirects=False,
            headers={"Accept": "text/html,application/xhtml+xml" if html_only else "*/*"},
        ) as response:
            status = response.status_code
            if 300 <= status < 400 and response.headers.get("Location"):
                if first_kind == "local":
                    raise FetchError(f"Redirects are not followed (HTTP {status}).")
                current = urljoin(current, response.headers["Location"])
                continue
            content_type = response.headers.get("Content-Type", "")
            if html_only and status < 400 and "html" not in content_type.lower():
                raise FetchError(f"Not an HTML page (Content-Type: {content_type or 'missing'}).")
            chunks, size = [], 0
            if status < 400 or not html_only:
                for chunk in response.iter_content(chunk_size=65536):
                    size += len(chunk)
                    if size > max_bytes:
                        raise FetchError(f"Page is larger than {max_bytes} bytes.")
                    if time.monotonic() - started > MAX_SECONDS:
                        raise FetchError(f"Page took longer than {MAX_SECONDS} seconds to arrive.")
                    chunks.append(chunk)
            return {
                "status": status,
                "content_type": content_type,
                "body": b"".join(chunks),
                "final_url": current,
            }
    raise FetchError(f"Too many redirects (more than {MAX_REDIRECTS}).")


def fetch_html(url: str, timeout=TIMEOUT) -> str:
    _check_url(url, 0)  # a friendly early error before any network use
    session = _make_session()
    try:
        page = _fetch(session, url, timeout=timeout, max_bytes=MAX_BYTES, html_only=True, polite=True)
    except requests.RequestException as exc:
        raise FetchError(f"Could not fetch {url}: {exc}") from exc
    finally:
        session.close()
    if page["status"] >= 400:
        raise FetchError(f"HTTP {page['status']} from {page['final_url']}")
    return _decode(page["body"], page["content_type"])