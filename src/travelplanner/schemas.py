"""Typed data passed between agents.

Two kinds of models live here:
- LLM output schemas (ParsedRequest, DestinationBrief, Itinerary, ReplanResult, TripExtras). They use only
  simple field types (no dicts) so both Gemini and Claude can return them as structured output.
- Plain data records produced by tools (Place, WeatherDay, FlightOption, HotelOption, BudgetBreakdown...).

The LangGraph state stores everything as plain dicts (`model_dump()`), so checkpoints stay JSON-friendly.
"""

from __future__ import annotations

from datetime import date
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

Pace = Literal["relaxed", "balanced", "packed"]
Tier = Literal["budget", "mid", "upscale"]
TIERS: tuple[Tier, ...] = ("budget", "mid", "upscale")


# --------------------------------------------------------------------------- request
class TripRequest(BaseModel):
    origin: str = Field(description="City you travel from, e.g. 'Delhi'")
    destination: str = Field(description="City you travel to, e.g. 'Panaji, Goa'")
    start_date: date
    end_date: date
    travellers: int = Field(1, ge=1, le=12)
    budget: float = Field(gt=0, description="Total budget for the whole group, in `currency`")
    currency: str = "INR"
    interests: list[str] = Field(default_factory=list)
    pace: Pace = "balanced"
    hotel_style: Literal["budget", "mid", "upscale", "any"] = "any"
    nationality: str = "Indian"
    notes: str = ""

    @field_validator("currency")
    @classmethod
    def _upper(cls, v: str) -> str:
        return v.strip().upper() or "INR"

    @model_validator(mode="after")
    def _dates(self):
        if self.end_date <= self.start_date:
            raise ValueError("end_date must be after start_date")
        if (self.end_date - self.start_date).days > 30:
            raise ValueError("trips longer than 30 nights are not supported")
        return self

    @property
    def nights(self) -> int:
        return (self.end_date - self.start_date).days

    @property
    def days(self) -> int:
        return self.nights + 1

    @property
    def rooms(self) -> int:
        return (self.travellers + 1) // 2


class ParsedRequest(BaseModel):
    """What the Planner extracts from a free-text request. Dates are ISO strings ('' = not stated)."""

    origin: str
    destination: str
    start_date: str = Field(description="YYYY-MM-DD, or '' if not stated")
    end_date: str = Field(description="YYYY-MM-DD, or '' if not stated (use start + nights if a length is given)")
    travellers: int
    budget: float = Field(description="Total budget as a number, 0 if not stated")
    currency: str = Field(description="ISO code of the budget's currency, e.g. INR, USD")
    interests: list[str]
    pace: Pace
    hotel_style: Literal["budget", "mid", "upscale", "any"]
    notes: str = Field(description="Any other constraints (diet, mobility, must-sees), else ''")


# --------------------------------------------------------------------------- tool records
class GeoPoint(BaseModel):
    query: str
    name: str
    display_name: str
    lat: float
    lon: float
    country: str = ""
    country_code: str = ""  # ISO 3166-1 alpha-2, lowercase
    kind: str = ""          # city, state, country... (from Nominatim's addresstype)


class Airport(BaseModel):
    iata: str
    name: str
    city: str
    country_code: str
    lat: float
    lon: float
    distance_km: float = 0.0  # from the geocoded city


class Place(BaseModel):
    id: str
    name: str
    lat: float
    lon: float
    kind: str = "attraction"   # attraction | hotel | ...
    description: str = ""
    url: str = ""
    distance_km: float = 0.0
    tags: dict[str, str] = Field(default_factory=dict)


class WeatherDay(BaseModel):
    date: date
    summary: str
    tmax: float | None = None
    tmin: float | None = None
    precip_mm: float | None = None
    precip_prob: int | None = None
    source: Literal["forecast", "last-year"] = "forecast"

    @property
    def wet(self) -> bool:
        return (self.precip_prob or 0) >= 60 or (self.precip_mm or 0) >= 5


class GuideChunk(BaseModel):
    id: str
    source: str     # e.g. "Wikivoyage: Panaji > Get in"
    text: str
    url: str = ""


class FlightOption(BaseModel):
    id: str
    label: str                       # cheapest | balanced | fastest | ground
    mode: Literal["flight", "ground"] = "flight"
    carrier: str = "Various airlines"
    origin_code: str
    dest_code: str
    stops: int = 0
    duration_hours: float
    price: float                     # round trip, whole group, in the trip currency
    price_source: Literal["estimate", "live"] = "estimate"
    details: str = ""
    links: dict[str, str] = Field(default_factory=dict)


class HotelOption(BaseModel):
    id: str
    name: str
    tier: Tier
    area: str = ""
    price_per_night: float           # per room, trip currency
    total: float                     # all rooms, all nights
    rating: float | None = None
    lat: float | None = None
    lon: float | None = None
    price_source: Literal["estimate", "live"] = "estimate"
    links: dict[str, str] = Field(default_factory=dict)


class BudgetBreakdown(BaseModel):
    currency: str
    budget: float
    flight_id: str
    hotel_id: str
    transport: float
    lodging: float
    food: float
    local_transport: float
    activities_allowance: float       # what the itinerary may spend on tickets/tours
    activities_planned: float = 0.0   # what the current itinerary actually spends
    buffer: float                     # contingency kept aside
    total: float
    within_budget: bool
    notes: list[str] = Field(default_factory=list)

    @property
    def remaining(self) -> float:
        return round(self.budget - self.total, 2)


class Booking(BaseModel):
    ref: str
    kind: Literal["flight", "hotel"]
    item_id: str
    title: str
    price: float
    currency: str
    status: str = "held (simulated)"
    provider: str = "simulated"
    checkout_links: dict[str, str] = Field(default_factory=dict)


# --------------------------------------------------------------------------- LLM outputs
class DailyCost(BaseModel):
    hotel_per_night: float = Field(description="One double room, per night, USD")
    food_per_day: float = Field(description="Per person per day, USD")
    local_transport_per_day: float = Field(description="Per person per day, USD")
    activities_per_day: float = Field(description="Entry tickets / tours per person per day, USD")


class CostTiers(BaseModel):
    budget: DailyCost
    mid: DailyCost
    upscale: DailyCost


class DestinationBrief(BaseModel):
    summary: str = Field(description="2-3 sentences on what the destination is like on these dates")
    local_currency: str = Field(description="ISO code, e.g. INR, THB")
    local_language: str
    best_areas_to_stay: list[str] = Field(description="Neighbourhoods or towns, best first")
    costs_usd: CostTiers
    visa_and_entry: str = Field(description="Entry requirements for the traveller's nationality; '' if domestic")
    getting_around: str
    safety_tips: list[str]
    seasonal_notes: str = Field(description="Weather / festivals / crowds for these dates")
    sources: list[str] = Field(description="Ids of the guide chunks used, e.g. ['G3', 'G7']")


class Activity(BaseModel):
    time: str = Field(description="Start time HH:MM, 24h")
    title: str
    place: str = Field(description="Place name; copy it exactly from the attractions list when it is one of them")
    description: str
    category: Literal["sight", "food", "activity", "transit", "rest", "shopping", "nightlife"]
    indoor: bool
    est_cost: float = Field(description="Total for the whole group in the trip currency; 0 if free")


class DayPlan(BaseModel):
    day: int
    date: str = Field(description="YYYY-MM-DD")
    theme: str
    weather_note: str
    items: list[Activity]

    @property
    def cost(self) -> float:
        return round(sum(a.est_cost for a in self.items), 2)


class Itinerary(BaseModel):
    title: str
    overview: str
    days: list[DayPlan]
    tips: list[str]
    sources: list[str] = Field(description="Ids of the guide chunks used, e.g. ['G2', 'G5']")

    @property
    def activities_cost(self) -> float:
        return round(sum(d.cost for d in self.days), 2)


class ReplanResult(BaseModel):
    summary_of_changes: str
    changed_days: list[int]
    days: list[DayPlan] = Field(description="Only the days that changed, complete")


class PackingItem(BaseModel):
    item: str
    why: str


class Phrase(BaseModel):
    english: str
    local: str
    pronunciation: str


class TripExtras(BaseModel):
    packing_list: list[PackingItem]
    phrases: list[Phrase]
    phrase_language: str
    write_up: str = Field(description="A short, friendly trip summary to share with travel companions (120-180 words)")
