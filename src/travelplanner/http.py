"""One HTTP client for every free web API, with a disk cache and per-host pacing.

The free services (OpenStreetMap Nominatim, Overpass, Wikimedia, Open-Meteo, Frankfurter) ask clients to
identify themselves, keep request rates low and avoid repeating the same query. So:
- every request carries `Settings.user_agent`
- responses are cached on disk with a time-to-live chosen per call (weather: hours, guides: weeks)
- Nominatim gets at most one request per second, as its usage policy requires
"""

from __future__ import annotations

import hashlib
import json
import logging
import threading
import time
from pathlib import Path
from urllib.parse import urlparse

import httpx

from .config import Settings, settings as default_settings

log = logging.getLogger(__name__)

HOUR = 3600
DAY = 24 * HOUR

# Minimum seconds between requests to one host.
_MIN_INTERVAL = {"nominatim.openstreetmap.org": 1.1}


class ToolError(RuntimeError):
    """A web API failed; agents catch this and continue with less data."""


class Http:
    def __init__(self, cfg: Settings | None = None, client: httpx.Client | None = None):
        self.cfg = cfg or default_settings
        self.client = client or httpx.Client(timeout=self.cfg.http_timeout_s, follow_redirects=True,
                                             headers={"User-Agent": self.cfg.user_agent})
        self.cache_dir: Path = self.cfg.http_cache_dir
        self._last: dict[str, float] = {}
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ cache
    def _path(self, method: str, url: str, params: dict | None, data: dict | None) -> Path:
        raw = json.dumps([method, url, params or {}, data or {}], sort_keys=True, default=str)
        host = urlparse(url).netloc.replace(":", "_")
        return self.cache_dir / host / f"{hashlib.sha256(raw.encode()).hexdigest()[:32]}.json"

    def _read_cache(self, path: Path, ttl: float):
        if ttl <= 0 or not path.exists():
            return None
        try:
            entry = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        return entry["body"] if time.time() - entry["at"] < ttl else None

    def _write_cache(self, path: Path, body) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"at": time.time(), "body": body}), encoding="utf-8")

    def _pace(self, host: str) -> None:
        gap = _MIN_INTERVAL.get(host)
        if not gap:
            return
        with self._lock:
            wait = self._last.get(host, 0.0) + gap - time.monotonic()
            self._last[host] = time.monotonic() + max(wait, 0.0)
        if wait > 0:
            time.sleep(wait)

    # ------------------------------------------------------------------ requests
    def get_json(self, url: str, params: dict | None = None, ttl: float = DAY, headers: dict | None = None):
        return self._request("GET", url, params=params, ttl=ttl, headers=headers)

    def post_json(self, url: str, data: dict, ttl: float = DAY, timeout: float | None = None):
        return self._request("POST", url, data=data, ttl=ttl, timeout=timeout)

    def get_text(self, url: str, ttl: float = 30 * DAY) -> str:
        return self._request("GET", url, ttl=ttl, as_text=True)

    def _request(self, method: str, url: str, *, params=None, data=None, ttl: float, headers=None,
                 as_text: bool = False, timeout: float | None = None):
        path = self._path(method, url, params, data)
        cached = self._read_cache(path, ttl)
        if cached is not None:
            return cached
        host = urlparse(url).netloc
        self._pace(host)
        try:
            extra = {"timeout": timeout} if timeout else {}
            resp = self.client.request(method, url, params=params, data=data, headers=headers, **extra)
        except httpx.HTTPError as e:
            raise ToolError(f"{host} did not respond ({type(e).__name__})") from e
        if resp.status_code >= 400:
            raise ToolError(f"{host} returned HTTP {resp.status_code}")
        try:
            body = resp.text if as_text else resp.json()
        except ValueError as e:
            raise ToolError(f"{host} returned something that is not JSON") from e
        if ttl > 0:
            self._write_cache(path, body)
        return body
