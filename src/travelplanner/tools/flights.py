"""Flight (and ground transport) options.

There is no free, keyless flight-price API (Amadeus' self-service tier was retired, Skyscanner is partner-only).
So by default the Flight Agent *estimates* fares from distance, season and how soon you fly, and gives you
one-click searches on Google Flights / Skyscanner / Kayak with your exact route and dates to see real fares.

With SERPAPI_KEY set (free plan: a small monthly quota), it fetches live Google Flights results instead.
"""

from __future__ import annotations

from datetime import date
from urllib.parse import quote_plus

from ..http import HOUR, Http, ToolError
from ..schemas import Airport, FlightOption, GeoPoint
from .currency import Rates
from .geo import haversine_km

SERPAPI = "https://serpapi.com/search.json"
GROUND_ONLY_KM = 300      # below this, flying rarely makes sense
GROUND_ALSO_KM = 900      # below this, also offer train/bus/car


def flight_links(o: str, d: str, start: date, end: date, travellers: int, india: bool) -> dict[str, str]:
    links = {
        "Google Flights": "https://www.google.com/travel/flights?q=" + quote_plus(
            f"Flights from {o} to {d} on {start.isoformat()} returning {end.isoformat()} for {travellers} adults"),
        "Skyscanner": (f"https://www.skyscanner.{'co.in' if india else 'net'}/transport/flights/{o.lower()}/{d.lower()}/"
                       f"{start:%y%m%d}/{end:%y%m%d}/?adultsv2={travellers}"),
        "Kayak": f"https://www.kayak.com/flights/{o}-{d}/{start.isoformat()}/{end.isoformat()}/{travellers}adults",
    }
    return links


def ground_links(origin: GeoPoint, dest: GeoPoint, india: bool) -> dict[str, str]:
    links = {"Google Maps directions": (
        "https://www.google.com/maps/dir/?api=1&origin=" + quote_plus(origin.display_name)
        + "&destination=" + quote_plus(dest.display_name) + "&travelmode=transit")}
    if india:
        links["IRCTC trains"] = "https://www.irctc.co.in/nget/train-search"
        links["redBus"] = "https://www.redbus.in/"
    return links


def demand_multiplier(start: date, today: date) -> tuple[float, list[str]]:
    """Fares rise close to departure and over peak holidays."""
    m, why = 1.0, []
    lead = (start - today).days
    if lead < 7:
        m *= 1.5
        why.append("departure within a week")
    elif lead < 21:
        m *= 1.2
        why.append("departure within 3 weeks")
    md = (start.month, start.day)
    if md >= (12, 20) or md <= (1, 5) or (start.month == 5 and start.day >= 15) or (start.month == 6 and start.day <= 15):
        m *= 1.3
        why.append("peak holiday season")
    return m, why


def estimate_flights(o: Airport, d: Airport, start: date, end: date, travellers: int, currency: str,
                     rates: Rates, today: date | None = None) -> list[FlightOption]:
    """Three round-trip options (cheapest / balanced / fastest) priced from distance. Clearly labelled estimates."""
    today = today or date.today()
    km = haversine_km(o.lat, o.lon, d.lat, d.lon)
    one_way_usd = 40 + (0.07 if km < 3000 else 0.06) * km
    if o.country_code == d.country_code:
        one_way_usd *= 0.6  # domestic routes are cheaper per km
    mult, why = demand_multiplier(start, today)
    base = rates.convert(one_way_usd * 2 * mult * travellers, "USD", currency)
    nonstop_h = km / 780 + 0.6
    india = "in" in (o.country_code, d.country_code)
    links = flight_links(o.iata, d.iata, start, end, travellers, india)
    note = f"Estimated from {km:,.0f} km" + (f"; higher because of {', '.join(why)}" if why else "")

    long_haul = km > 6000
    variants = [
        ("cheapest", 0.85, 1, nonstop_h + 3.0, "One stop or an early/late departure"),
        ("balanced", 1.0, 1 if long_haul else 0, nonstop_h + (2.5 if long_haul else 0), "Good times, few stops"),
        ("fastest", 1.25, 0, nonstop_h, "Non-stop at convenient times"),
    ]
    return [FlightOption(id=f"F-{label}", label=label, origin_code=o.iata, dest_code=d.iata, stops=stops,
                         duration_hours=round(hours, 1), price=round(base * factor, -1), details=f"{desc}. {note}.",
                         links=links)
            for label, factor, stops, hours, desc in variants]


def estimate_ground(origin: GeoPoint, dest: GeoPoint, travellers: int, currency: str, rates: Rates) -> FlightOption:
    """Train/bus for small groups, a hired car for 4+ (round trip)."""
    km = haversine_km(origin.lat, origin.lon, dest.lat, dest.lon) * 1.3  # roads/rails are not straight
    india = "in" in (origin.country_code, dest.country_code)
    per_km_person = 0.03 if india else 0.12  # USD; Indian trains/buses are very cheap per km
    car_per_km = 0.17 if india else 0.5
    by_seat = km * 2 * per_km_person * travellers
    by_car = km * 2 * car_per_km
    usd, how = (by_car, "hired car") if travellers >= 4 and by_car < by_seat * 1.5 else (by_seat, "train or bus")
    return FlightOption(id="G-ground", label="ground", mode="ground", carrier=how.capitalize(),
                        origin_code=origin.name, dest_code=dest.name, duration_hours=round(km / 55, 1),
                        price=round(rates.convert(usd, "USD", currency), -1),
                        details=f"About {km:,.0f} km each way by {how}. Estimated.",
                        links=ground_links(origin, dest, india))


def live_flights(http: Http, api_key: str, o: Airport, d: Airport, start: date, end: date, travellers: int,
                 currency: str) -> list[FlightOption]:
    """Live Google Flights results via SerpApi. Raises ToolError on any problem."""
    data = http.get_json(SERPAPI, params={
        "engine": "google_flights", "departure_id": o.iata, "arrival_id": d.iata, "outbound_date": start.isoformat(),
        "return_date": end.isoformat(), "adults": travellers, "currency": currency, "hl": "en", "type": 1,
        "api_key": api_key,
    }, ttl=6 * HOUR)
    if data.get("error"):
        raise ToolError(f"SerpApi: {data['error']}")
    found = (data.get("best_flights") or []) + (data.get("other_flights") or [])
    india = "in" in (o.country_code, d.country_code)
    out = []
    for i, f in enumerate(found[:8]):
        legs = f.get("flights") or []
        if not legs or not f.get("price"):
            continue
        airlines = ", ".join(dict.fromkeys(leg.get("airline", "") for leg in legs if leg.get("airline")))
        numbers = ", ".join(leg.get("flight_number", "") for leg in legs if leg.get("flight_number"))
        dep = (legs[0].get("departure_airport") or {}).get("time", "")
        out.append(FlightOption(
            id=f"L{i}", label="option", carrier=airlines or "Airline", origin_code=o.iata, dest_code=d.iata,
            stops=len(legs) - 1, duration_hours=round((f.get("total_duration") or 0) / 60, 1),
            price=float(f["price"]), price_source="live",
            details=f"Outbound {numbers} departing {dep}. Live Google Flights price (round trip).",
            links=flight_links(o.iata, d.iata, start, end, travellers, india)))
    if not out:
        raise ToolError("SerpApi returned no flights for these dates")
    cheapest = min(out, key=lambda f: f.price)
    fastest = min(out, key=lambda f: (f.duration_hours or 99, f.price))
    cheapest.label = "cheapest"
    if fastest is not cheapest:
        fastest.label = "fastest"
    return out
