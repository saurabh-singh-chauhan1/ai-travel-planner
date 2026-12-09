"""Hotel agent: where to stay, in three price tiers."""

from __future__ import annotations

from ..config import Settings
from ..http import Http, ToolError
from ..schemas import DestinationBrief, GeoPoint, HotelOption, Place, TripRequest
from ..tools import hotels as H
from ..tools.currency import Rates


def find_hotels(http: Http, cfg: Settings, req: TripRequest, dest: GeoPoint, osm_hotels: list[Place],
                brief: DestinationBrief, rates: Rates) -> tuple[list[HotelOption], list[str]]:
    notes: list[str] = []
    area = brief.best_areas_to_stay[0] if brief.best_areas_to_stay else dest.name
    if cfg.serpapi_key:
        try:
            options = H.live_hotels(http, cfg.serpapi_key, dest.name, req.start_date, req.end_date, req.travellers,
                                    req.rooms, req.currency)
            notes.append("Live Google Hotels prices (via SerpApi).")
            return options, notes
        except ToolError as e:
            notes.append(f"Live hotel prices unavailable ({e}); showing estimates.")
    options = H.estimate_hotels(osm_hotels, brief.costs_usd, dest.name, area, req.start_date, req.end_date,
                                req.travellers, req.rooms, req.currency, rates)
    named = sum(1 for o in options if o.lat is not None)
    notes.append(f"Nightly prices are estimates for each tier{'; hotel names are from OpenStreetMap' if named else ''}."
                 " Use the links for real prices.")
    return options, notes
