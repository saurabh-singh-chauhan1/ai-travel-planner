from __future__ import annotations

from datetime import date, timedelta

import pytest

from travelplanner.config import Settings
from travelplanner.http import ToolError
from travelplanner.schemas import (Activity, CostTiers, DailyCost, DayPlan, DestinationBrief, Itinerary, PackingItem,
                                   ParsedRequest, Phrase, ReplanResult, TripExtras, TripRequest)

TODAY = date(2026, 12, 1)
START = TODAY + timedelta(days=5)


def brief() -> DestinationBrief:
    return DestinationBrief(
        summary="Riverside capital of Goa with Portuguese-era streets.", local_currency="INR", local_language="Konkani",
        best_areas_to_stay=["Fontainhas", "Miramar"],
        costs_usd=CostTiers(budget=DailyCost(hotel_per_night=20, food_per_day=8, local_transport_per_day=3, activities_per_day=5),
                            mid=DailyCost(hotel_per_night=60, food_per_day=20, local_transport_per_day=8, activities_per_day=12),
                            upscale=DailyCost(hotel_per_night=180, food_per_day=50, local_transport_per_day=25, activities_per_day=30)),
        visa_and_entry="", getting_around="Scooters and taxis.", safety_tips=["Use registered taxis."],
        seasonal_notes="Dry season, busy around Christmas.", sources=["G1"])


def itinerary(req_days: int, cost_per_day: float, outdoor: bool = True, title="Panaji Highlights") -> Itinerary:
    days = []
    for i in range(req_days):
        d = START + timedelta(days=i)
        days.append(DayPlan(day=i + 1, date=d.isoformat(), theme=f"Day {i + 1} theme", weather_note="Sunny", items=[
            Activity(time="10:00", title="Church visit", place="Our Lady of the Immaculate Conception Church, Goa",
                     description="Whitewashed church.", category="sight", indoor=not outdoor, est_cost=0),
            Activity(time="13:00", title="Lunch", place="Fontainhas", description="Goan thali.", category="food",
                     indoor=True, est_cost=0),
            Activity(time="16:00", title="River cruise", place="Mandovi River", description="Sunset cruise.",
                     category="activity", indoor=False, est_cost=cost_per_day),
        ]))
    return Itinerary(title=title, overview="A relaxed Goa trip.", days=days, tips=["Carry cash."], sources=["G1"])


class FakeLLM:
    """Canned outputs per schema. `costs` lists the per-day activity cost of successive itineraries."""

    def __init__(self, costs=(500,), parsed: ParsedRequest | None = None):
        self.calls: list[dict] = []
        self.costs = list(costs)
        self.parsed = parsed

    def structured(self, *, system, prompt, schema, effort="medium", max_tokens=16000):
        self.calls.append({"schema": schema.__name__, "prompt": prompt, "effort": effort})
        if schema is ParsedRequest:
            return self.parsed
        if schema is DestinationBrief:
            return brief()
        if schema is Itinerary:
            cost = self.costs.pop(0) if len(self.costs) > 1 else self.costs[0]
            n = int(prompt.split("(")[1].split(" days")[0]) if " days)" in prompt else 4
            return itinerary(n, cost)
        if schema is ReplanResult:
            day = DayPlan(day=2, date="ignored", theme="Rainy day indoors", weather_note="Rain", items=[
                Activity(time="11:00", title="Museum", place="Goa State Museum", description="Indoors.",
                         category="sight", indoor=True, est_cost=200)])
            return ReplanResult(summary_of_changes="Moved day 2 indoors.", changed_days=[2], days=[day])
        if schema is TripExtras:
            return TripExtras(packing_list=[PackingItem(item="Sunscreen", why="Strong sun")],
                              phrases=[Phrase(english="Thank you", local="Dev borem korum", pronunciation="dayv bo-rem")],
                              phrase_language="Konkani", write_up="We're off to Goa!")
        raise AssertionError(f"unexpected schema {schema}")

    def count(self, name: str) -> int:
        return sum(c["schema"] == name for c in self.calls)


def _weather_payload(params):
    start, end = date.fromisoformat(params["start_date"]), date.fromisoformat(params["end_date"])
    days = [(start + timedelta(days=i)).isoformat() for i in range((end - start).days + 1)]
    n = len(days)
    return {"daily": {"time": days, "weather_code": [61] * n, "temperature_2m_max": [32.0] * n,
                      "temperature_2m_min": [24.0] * n, "precipitation_sum": [8.0] * n,
                      "precipitation_probability_max": [80] * n}}


GEO = {
    "Delhi": {"name": "Delhi", "display_name": "Delhi, India", "lat": "28.6139", "lon": "77.2090",
              "addresstype": "city", "address": {"country": "India", "country_code": "in"}},
    "Panaji": {"name": "Panaji", "display_name": "Panaji, Goa, India", "lat": "15.4989", "lon": "73.8278",
               "addresstype": "city", "address": {"country": "India", "country_code": "in"}},
    "Pune": {"name": "Pune", "display_name": "Pune, India", "lat": "18.5204", "lon": "73.8567",
             "addresstype": "city", "address": {"country": "India", "country_code": "in"}},
}


class FakeHttp:
    """Answers each free API with canned data; `fail` lists hosts that should error."""

    def __init__(self, fail: tuple[str, ...] = ()):
        self.fail = fail
        self.calls: list[str] = []

    def _check(self, url):
        self.calls.append(url)
        if any(h in url for h in self.fail):
            raise ToolError(f"{url} failed (test)")

    def get_json(self, url, params=None, ttl=0, headers=None):
        self._check(url)
        params = params or {}
        if "nominatim" in url:
            key = next((k for k in GEO if k.lower() in params["q"].lower()), None)
            return [GEO[key]] if key else []
        if "open-meteo" in url:
            return _weather_payload(params)
        if "frankfurter" in url:
            return {"date": "2026-12-01", "rates": {"INR": 90.0, "EUR": 0.9}}
        if "wikivoyage" in url:
            text = ("Panaji is the capital of Goa.\n== Get in ==\nFly to Dabolim or Mopa airport.\n"
                    "== See ==\nThe Church of Our Lady of the Immaculate Conception.\n"
                    "== Sleep ==\nGuest houses in Fontainhas from ₹1500.\n== Connect ==\nWifi everywhere.")
            return {"query": {"pages": [{"title": "Panaji", "extract": text}]}}
        if "wikipedia" in url:
            return {"query": {"pages": [
                {"pageid": 1, "title": "Our Lady of the Immaculate Conception Church, Goa",
                 "coordinates": [{"lat": 15.4983, "lon": 73.8294}], "description": "Cathedral in Goa, India"},
                {"pageid": 2, "title": "Tiswadi taluka", "coordinates": [{"lat": 15.49, "lon": 73.82}],
                 "description": "Taluka in North Goa, India"},
                {"pageid": 3, "title": "Goa State Museum", "coordinates": [{"lat": 15.4950, "lon": 73.8300}],
                 "description": "Museum in Panaji"}]}}
        raise AssertionError(f"unexpected GET {url}")

    def post_json(self, url, data, ttl=0, timeout=None):
        self._check(url)
        return {"elements": [
            {"type": "node", "id": 11, "lat": 15.499, "lon": 73.826, "tags": {"tourism": "guest_house", "name": "Casa Fontainhas"}},
            {"type": "node", "id": 12, "lat": 15.497, "lon": 73.820, "tags": {"tourism": "hotel", "name": "Mandovi Inn", "stars": "3"}},
            {"type": "way", "id": 13, "center": {"lat": 15.490, "lon": 73.810}, "tags": {"tourism": "hotel", "name": "Grand Miramar", "stars": "5"}},
        ]}

    def get_text(self, url, ttl=0):
        self._check(url)
        raise ToolError("offline in tests")  # airports fall back to the bundled list


@pytest.fixture
def cfg(tmp_path):
    return Settings(provider="gemini", data_dir=tmp_path, retrieval="bm25", max_revisions=1, serpapi_key="",
                    cache_enabled=False)


@pytest.fixture
def request_obj():
    return TripRequest(origin="Delhi", destination="Panaji", start_date=START, end_date=START + timedelta(days=3),
                       travellers=2, budget=80000, currency="INR", interests=["beaches", "food"], pace="balanced")


@pytest.fixture
def make_planner(cfg):
    from travelplanner.service import TravelPlanner

    def make(llm=None, http=None):
        return TravelPlanner(cfg, llm=llm or FakeLLM(), http=http or FakeHttp(), today=lambda: TODAY)
    return make
