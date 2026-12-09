"""Points of interest with coordinates.

- Attractions: Wikipedia's geosearch (articles with coordinates near the destination). Reliable and keyless.
- Hotels: OpenStreetMap via the Overpass API (tourism=hotel/guest_house/hostel). The public Overpass servers
  are often busy, so several mirrors are tried; if all fail, the Hotel Agent falls back to generic options.
"""

from __future__ import annotations

import logging
import re

from ..http import DAY, Http, ToolError
from ..schemas import Place
from .geo import haversine_km

log = logging.getLogger(__name__)

WIKI_API = "https://en.wikipedia.org/w/api.php"
OVERPASS_MIRRORS = (  # the mail.ru mirror answered fastest in testing
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
)
OVERPASS_TIMEOUT_S = 20

# Wikipedia articles that are places to live/administer rather than things to see.
# Neighbourhoods are kept: old quarters (Fontainhas, Le Marais) are often the main sights.
_NOT_SIGHTS = re.compile(
    r"\b(village|town|city|state|taluka|tehsil|district|census|suburb|ward|constituency|municipality|panchayat|"
    r"railway station|metro station|bus station|school|college|university|polytechnic|hospital|government|"
    r"commission|company|road|street|highway|bridge|airport|locality|electoral|department)\b", re.I)


def attractions(http: Http, lat: float, lon: float, radius_m: int = 10000, limit: int = 100) -> list[Place]:
    data = http.get_json(WIKI_API, params={
        "action": "query", "generator": "geosearch", "ggscoord": f"{lat}|{lon}", "ggsradius": min(radius_m, 10000),
        "ggslimit": limit, "prop": "coordinates|description",
        "colimit": "max",  # without this only the first 10 pages get coordinates
        "format": "json", "formatversion": 2,
    }, ttl=30 * DAY)
    out = []
    for p in (data.get("query") or {}).get("pages", []):
        coords = (p.get("coordinates") or [{}])[0]
        desc = p.get("description", "")
        if not coords or _NOT_SIGHTS.search(desc) or _NOT_SIGHTS.search(p["title"]):
            continue
        out.append(Place(
            id=f"W{p['pageid']}", name=p["title"], lat=coords["lat"], lon=coords["lon"], kind="attraction",
            description=desc, url=f"https://en.wikipedia.org/?curid={p['pageid']}",
            distance_km=round(haversine_km(lat, lon, coords["lat"], coords["lon"]), 1)))
    return sorted(out, key=lambda p: p.distance_km)


def hotels(http: Http, lat: float, lon: float, radius_m: int = 4000, limit: int = 40) -> list[Place]:
    query = (f'[out:json][timeout:25];nwr["tourism"~"^(hotel|guest_house|hostel|apartment)$"]["name"]'
             f'(around:{radius_m},{lat},{lon});out center {limit};')
    last_err: Exception | None = None
    for url in OVERPASS_MIRRORS:
        try:
            data = http.post_json(url, data={"data": query}, ttl=14 * DAY, timeout=OVERPASS_TIMEOUT_S)
            break
        except ToolError as e:
            last_err = e
            log.info("Overpass mirror failed: %s", e)
    else:
        raise ToolError(f"OpenStreetMap hotel search is busy right now ({last_err})")

    out = []
    for el in data.get("elements", []):
        tags = el.get("tags") or {}
        la = el.get("lat") or (el.get("center") or {}).get("lat")
        lo = el.get("lon") or (el.get("center") or {}).get("lon")
        if la is None or lo is None or not tags.get("name"):
            continue
        keep = {k: tags[k] for k in ("tourism", "stars", "addr:street", "addr:suburb", "website") if k in tags}
        out.append(Place(id=f"O{el['id']}", name=tags.get("name:en") or tags["name"], lat=la, lon=lo, kind="hotel",
                         description=tags.get("tourism", "hotel"), url=tags.get("website", ""),
                         distance_km=round(haversine_km(lat, lon, la, lo), 1), tags=keep))
    return sorted(out, key=lambda p: p.distance_km)


def maps_link(name: str, near: str = "") -> str:
    from urllib.parse import quote_plus

    return f"https://www.google.com/maps/search/?api=1&query={quote_plus(', '.join(x for x in (name, near) if x))}"
