"""Hotel options.

Default (free, keyless): real hotel names from OpenStreetMap near the destination, grouped into budget / mid /
upscale, priced with the Destination Brief's per-night cost estimate for that tier. Each option links to
Booking.com / Google Hotels / Airbnb searches for your dates so you can see the real price.

With SERPAPI_KEY set: live Google Hotels prices and ratings.
"""

from __future__ import annotations

from datetime import date
from urllib.parse import quote, quote_plus

from ..http import HOUR, Http, ToolError
from ..schemas import TIERS, CostTiers, HotelOption, Place, Tier
from .currency import Rates

SERPAPI = "https://serpapi.com/search.json"


def hotel_links(name: str, city: str, start: date, end: date, travellers: int, rooms: int) -> dict[str, str]:
    q = f"{name}, {city}" if name else city
    return {
        "Booking.com": (f"https://www.booking.com/searchresults.html?ss={quote_plus(q)}&checkin={start.isoformat()}"
                        f"&checkout={end.isoformat()}&group_adults={travellers}&no_rooms={rooms}"),
        "Google Hotels": "https://www.google.com/travel/search?q=" + quote_plus(
            f"{q} {start.isoformat()} to {end.isoformat()}"),
        "Airbnb": (f"https://www.airbnb.com/s/{quote(city)}/homes?checkin={start.isoformat()}"
                   f"&checkout={end.isoformat()}&adults={travellers}"),
    }


def tier_of(place: Place) -> Tier | None:
    """Best guess from OSM tags: hostels/guest houses are budget; star ratings decide hotels."""
    kind = place.tags.get("tourism", place.description)
    if kind in ("hostel", "guest_house"):
        return "budget"
    try:
        stars = float(place.tags.get("stars", "").split()[0].rstrip("S"))
    except (ValueError, IndexError):
        return None
    return "budget" if stars <= 2 else "mid" if stars <= 3.5 else "upscale"


def estimate_hotels(osm: list[Place], costs: CostTiers, city: str, area: str, start: date, end: date,
                    travellers: int, rooms: int, currency: str, rates: Rates, per_tier: int = 2) -> list[HotelOption]:
    nights = (end - start).days
    by_tier: dict[Tier, list[Place]] = {t: [] for t in TIERS}
    unrated: list[Place] = []
    for p in osm:
        t = tier_of(p)
        (by_tier[t] if t else unrated).append(p)
    # Unrated hotels are usually mid-range; fill tiers that came up empty from them.
    for t in ("mid", "budget", "upscale"):
        while len(by_tier[t]) < per_tier and unrated:
            by_tier[t].append(unrated.pop(0))

    out: list[HotelOption] = []
    for t in TIERS:
        nightly = round(rates.convert(getattr(costs, t).hotel_per_night, "USD", currency), -1)
        picks = by_tier[t][:per_tier] or [None]
        for i, p in enumerate(picks):
            name = p.name if p else f"{t.capitalize()} stay in {area or city}"
            where = p.tags.get("addr:suburb") or p.tags.get("addr:street") or area if p else area
            out.append(HotelOption(
                id=f"H-{t}-{i}", name=name, tier=t, area=where or "", price_per_night=nightly,
                total=round(nightly * nights * rooms, -1), lat=p.lat if p else None, lon=p.lon if p else None,
                links=hotel_links(p.name if p else "", city, start, end, travellers, rooms)))
    return out


def live_hotels(http: Http, api_key: str, city: str, start: date, end: date, travellers: int, rooms: int,
                currency: str) -> list[HotelOption]:
    params = {"engine": "google_hotels", "q": f"hotels in {city}", "check_in_date": start.isoformat(),
              "check_out_date": end.isoformat(), "adults": travellers, "currency": currency, "hl": "en",
              "api_key": api_key}
    data = http.get_json(SERPAPI, params=params, ttl=6 * HOUR)
    if data.get("error"):
        raise ToolError(f"SerpApi: {data['error']}")
    nights = (end - start).days
    props = [p for p in data.get("properties") or [] if (p.get("rate_per_night") or {}).get("extracted_lowest")]
    if not props:
        raise ToolError("SerpApi returned no hotels with prices")
    prices = sorted(p["rate_per_night"]["extracted_lowest"] for p in props)
    lo, hi = prices[len(prices) // 3], prices[2 * len(prices) // 3]
    out = []
    for i, p in enumerate(props[:15]):
        nightly = float(p["rate_per_night"]["extracted_lowest"])
        tier: Tier = "budget" if nightly <= lo else "mid" if nightly <= hi else "upscale"
        gps = p.get("gps_coordinates") or {}
        links = hotel_links(p.get("name", ""), city, start, end, travellers, rooms)
        if p.get("link"):
            links = {"Hotel site": p["link"], **links}
        out.append(HotelOption(
            id=f"HL{i}", name=p.get("name", "Hotel"), tier=tier, area=p.get("neighborhood", "") or "",
            price_per_night=nightly, total=round(nightly * nights * rooms, 2), rating=p.get("overall_rating"),
            lat=gps.get("latitude"), lon=gps.get("longitude"), price_source="live", links=links))
    return out
