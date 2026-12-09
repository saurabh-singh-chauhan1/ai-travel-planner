"""Geocoding (OpenStreetMap Nominatim) and nearest-airport lookup (OurAirports, public domain)."""

from __future__ import annotations

import csv
import io
import json
import math
from pathlib import Path

from ..http import DAY, Http, ToolError
from ..schemas import Airport, GeoPoint

NOMINATIM = "https://nominatim.openstreetmap.org/search"
OURAIRPORTS = "https://davidmegginson.github.io/ourairports-data/airports.csv"


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def geocode(http: Http, query: str) -> GeoPoint:
    rows = http.get_json(NOMINATIM, params={"q": query, "format": "jsonv2", "limit": 1, "addressdetails": 1,
                                            "accept-language": "en"}, ttl=90 * DAY)
    if not rows:
        raise ToolError(f"Could not find '{query}' on the map - try a city name, e.g. 'Panaji, Goa'.")
    r = rows[0]
    addr = r.get("address") or {}
    return GeoPoint(query=query, name=r.get("name") or query.split(",")[0], display_name=r.get("display_name", query),
                    lat=float(r["lat"]), lon=float(r["lon"]), country=addr.get("country", ""),
                    country_code=(addr.get("country_code") or "").lower(), kind=r.get("addresstype", ""))


# ---------------------------------------------------------------------------- airports
# Offline fallback if OurAirports can't be downloaded: major airports for Indian travellers.
_FALLBACK_AIRPORTS = [
    ("DEL", "Indira Gandhi International", "Delhi", "IN", 28.5562, 77.1000),
    ("BOM", "Chhatrapati Shivaji Maharaj International", "Mumbai", "IN", 19.0896, 72.8656),
    ("BLR", "Kempegowda International", "Bengaluru", "IN", 13.1986, 77.7066),
    ("MAA", "Chennai International", "Chennai", "IN", 12.9941, 80.1709),
    ("CCU", "Netaji Subhas Chandra Bose International", "Kolkata", "IN", 22.6547, 88.4467),
    ("HYD", "Rajiv Gandhi International", "Hyderabad", "IN", 17.2403, 78.4294),
    ("GOI", "Dabolim", "Goa", "IN", 15.3808, 73.8314),
    ("GOX", "Manohar International (Mopa)", "Goa", "IN", 15.7440, 73.8610),
    ("COK", "Cochin International", "Kochi", "IN", 10.1520, 76.4019),
    ("JAI", "Jaipur International", "Jaipur", "IN", 26.8242, 75.8122),
    ("AMD", "Sardar Vallabhbhai Patel International", "Ahmedabad", "IN", 23.0772, 72.6347),
    ("PNQ", "Pune", "Pune", "IN", 18.5821, 73.9197),
    ("SXR", "Srinagar", "Srinagar", "IN", 33.9871, 74.7742),
    ("IXL", "Kushok Bakula Rimpochee", "Leh", "IN", 34.1359, 77.5465),
    ("VNS", "Lal Bahadur Shastri", "Varanasi", "IN", 25.4524, 82.8593),
    ("ATQ", "Sri Guru Ram Dass Jee International", "Amritsar", "IN", 31.7096, 74.7973),
    ("BKK", "Suvarnabhumi", "Bangkok", "TH", 13.6900, 100.7501),
    ("DXB", "Dubai International", "Dubai", "AE", 25.2532, 55.3657),
    ("SIN", "Changi", "Singapore", "SG", 1.3644, 103.9915),
    ("KUL", "Kuala Lumpur International", "Kuala Lumpur", "MY", 2.7456, 101.7099),
    ("DPS", "Ngurah Rai International", "Bali", "ID", -8.7482, 115.1675),
    ("MLE", "Velana International", "Male", "MV", 4.1918, 73.5291),
    ("CMB", "Bandaranaike International", "Colombo", "LK", 7.1808, 79.8841),
    ("KTM", "Tribhuvan International", "Kathmandu", "NP", 27.6966, 85.3591),
    ("LHR", "Heathrow", "London", "GB", 51.4700, -0.4543),
    ("CDG", "Charles de Gaulle", "Paris", "FR", 49.0097, 2.5479),
    ("JFK", "John F. Kennedy International", "New York", "US", 40.6413, -73.7781),
    ("NRT", "Narita International", "Tokyo", "JP", 35.7720, 140.3929),
]


def _fallback() -> list[dict]:
    return [dict(iata=a, name=n, city=c, country_code=cc, lat=la, lon=lo, large=True)
            for a, n, c, cc, la, lo in _FALLBACK_AIRPORTS]


def load_airports(http: Http, cache_file: Path) -> list[dict]:
    """Airports with scheduled passenger service and an IATA code (~4,000 rows), cached as JSON."""
    if cache_file.exists():
        return json.loads(cache_file.read_text(encoding="utf-8"))
    try:
        text = http.get_text(OURAIRPORTS, ttl=0)  # 12 MB; we cache the filtered result instead
    except ToolError:
        return _fallback()
    rows = []
    for r in csv.DictReader(io.StringIO(text)):
        if r["scheduled_service"] != "yes" or not r["iata_code"] or r["type"] not in ("large_airport", "medium_airport"):
            continue
        rows.append(dict(iata=r["iata_code"], name=r["name"], city=r["municipality"], country_code=r["iso_country"],
                         lat=float(r["latitude_deg"]), lon=float(r["longitude_deg"]), large=r["type"] == "large_airport"))
    if len(rows) < 100:  # something went wrong with the download
        return _fallback()
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(json.dumps(rows), encoding="utf-8")
    return rows


def nearest_airport(airports: list[dict], lat: float, lon: float, max_km: float = 150) -> Airport | None:
    """Nearest airport, but prefer a large (international) one if it is within 1.5x the distance."""
    scored = sorted(((haversine_km(lat, lon, a["lat"], a["lon"]), a) for a in airports), key=lambda x: x[0])
    scored = [(d, a) for d, a in scored if d <= max_km][:8]
    if not scored:
        return None
    best_d, best = scored[0]
    for d, a in scored:
        if a.get("large") and d <= best_d * 1.5 + 10:
            best_d, best = d, a
            break
    return Airport(iata=best["iata"], name=best["name"], city=best["city"], country_code=best["country_code"].lower(),
                   lat=best["lat"], lon=best["lon"], distance_km=round(best_d, 1))


# ---------------------------------------------------------------------------- currency by country
COUNTRY_CURRENCY = {
    "in": "INR", "us": "USD", "gb": "GBP", "ae": "AED", "th": "THB", "sg": "SGD", "my": "MYR", "id": "IDR",
    "lk": "LKR", "np": "NPR", "mv": "MVR", "bt": "BTN", "jp": "JPY", "kr": "KRW", "cn": "CNY", "hk": "HKD",
    "vn": "VND", "ph": "PHP", "au": "AUD", "nz": "NZD", "ca": "CAD", "ch": "CHF", "tr": "TRY", "eg": "EGP",
    "za": "ZAR", "ke": "KES", "sa": "SAR", "qa": "QAR", "om": "OMR", "ge": "GEL", "az": "AZN", "kz": "KZT",
    "uz": "UZS", "ru": "RUB", "br": "BRL", "mx": "MXN", "se": "SEK", "no": "NOK", "dk": "DKK", "pl": "PLN",
    "cz": "CZK", "hu": "HUF", "is": "ISK",
}
EURO = {"de", "fr", "it", "es", "pt", "nl", "be", "at", "ie", "fi", "gr", "hr", "si", "sk", "ee", "lv", "lt",
        "lu", "mt", "cy"}


def currency_for(country_code: str) -> str:
    cc = country_code.lower()
    return "EUR" if cc in EURO else COUNTRY_CURRENCY.get(cc, "USD")

