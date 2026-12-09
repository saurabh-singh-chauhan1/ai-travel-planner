"""Flight agent: how to get there and back.

Picks the nearest airports, then returns round-trip options (live via SerpApi when a key is set, else
estimates with booking-site links). Short trips also get a train/bus/car option, and very short ones only that.
"""

from __future__ import annotations

from datetime import date

from ..config import Settings
from ..http import Http, ToolError
from ..schemas import Airport, FlightOption, GeoPoint, TripRequest
from ..tools import flights as F
from ..tools.currency import Rates
from ..tools.geo import haversine_km, load_airports, nearest_airport


def find_airports(http: Http, cfg: Settings, origin: GeoPoint, dest: GeoPoint) -> tuple[Airport | None, Airport | None]:
    airports = load_airports(http, cfg.data_dir / "airports.json")
    return nearest_airport(airports, origin.lat, origin.lon), nearest_airport(airports, dest.lat, dest.lon)


def find_transport(http: Http, cfg: Settings, req: TripRequest, origin: GeoPoint, dest: GeoPoint,
                   o_air: Airport | None, d_air: Airport | None, rates: Rates,
                   today: date | None = None) -> tuple[list[FlightOption], list[str]]:
    notes: list[str] = []
    km = haversine_km(origin.lat, origin.lon, dest.lat, dest.lon)
    options: list[FlightOption] = []

    can_fly = o_air and d_air and o_air.iata != d_air.iata and km >= F.GROUND_ONLY_KM
    if can_fly:
        if cfg.serpapi_key:
            try:
                options = F.live_flights(http, cfg.serpapi_key, o_air, d_air, req.start_date, req.end_date,
                                         req.travellers, req.currency)
                notes.append(f"Live Google Flights prices for {o_air.iata} → {d_air.iata} (via SerpApi).")
            except ToolError as e:
                notes.append(f"Live flight prices unavailable ({e}); showing estimates.")
        if not options:
            options = F.estimate_flights(o_air, d_air, req.start_date, req.end_date, req.travellers, req.currency,
                                         rates, today)
            notes.append(f"Fares for {o_air.iata} → {d_air.iata} are estimates; use the links for real prices.")
    elif not (o_air and d_air):
        notes.append("No airport with scheduled flights near one end of the trip; showing ground transport.")

    if not can_fly or km < F.GROUND_ALSO_KM:
        options.append(F.estimate_ground(origin, dest, req.travellers, req.currency, rates))
    return options, notes
