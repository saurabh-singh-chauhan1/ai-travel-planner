"""Tools and deterministic agents, offline."""

from __future__ import annotations

from datetime import date, timedelta

import pytest

from conftest import START, TODAY, FakeHttp, brief, itinerary
from travelplanner.agents import budget as B
from travelplanner.agents.replanner import ReplanResult, apply, weather_risks
from travelplanner.http import Http, ToolError
from travelplanner.llm import CachedLLM
from travelplanner.rag import Retriever
from travelplanner.schemas import (Activity, Airport, DayPlan, FlightOption, GeoPoint, GuideChunk, HotelOption, Place,
                                   TripRequest, WeatherDay)
from travelplanner.tools import flights as F, hotels as H, weather as W
from travelplanner.tools.currency import Rates, get_rates
from travelplanner.tools.geo import currency_for, haversine_km, nearest_airport, _fallback
from travelplanner.tools.guides import split_sections
from travelplanner.tools.places import attractions

RATES = Rates({"INR": 90.0, "EUR": 0.9}, live=True)
DEL = Airport(iata="DEL", name="IGI", city="Delhi", country_code="in", lat=28.5562, lon=77.1)
GOI = Airport(iata="GOI", name="Dabolim", city="Goa", country_code="in", lat=15.3808, lon=73.8314)
BKK = Airport(iata="BKK", name="Suvarnabhumi", city="Bangkok", country_code="th", lat=13.69, lon=100.75)


def req(**kw) -> TripRequest:
    base = dict(origin="Delhi", destination="Panaji", start_date=START, end_date=START + timedelta(days=3),
                travellers=2, budget=80000, currency="INR")
    return TripRequest(**{**base, **kw})


# ---------------------------------------------------------------------------- request
def test_trip_request_validation():
    r = req()
    assert (r.nights, r.days, r.rooms) == (3, 4, 1)
    assert req(travellers=3).rooms == 2
    with pytest.raises(ValueError):
        req(end_date=START)
    with pytest.raises(ValueError):
        req(end_date=START + timedelta(days=40))


# ---------------------------------------------------------------------------- geo / currency
def test_haversine_and_nearest_airport():
    assert 1450 < haversine_km(DEL.lat, DEL.lon, GOI.lat, GOI.lon) < 1550
    a = nearest_airport(_fallback(), 15.4989, 73.8278)  # Panaji
    assert a.iata == "GOI" and a.distance_km < 20
    assert nearest_airport(_fallback(), 0.0, -30.0) is None  # mid-Atlantic


def test_currency():
    assert currency_for("FR") == "EUR" and currency_for("th") == "THB" and currency_for("zz") == "USD"
    assert RATES.convert(10, "USD", "INR") == 900
    assert RATES.convert(900, "INR", "EUR") == pytest.approx(9.0)
    with pytest.raises(ToolError):
        RATES.convert(1, "USD", "XYZ")
    assert not get_rates(FakeHttp(fail=("frankfurter",))).live


# ---------------------------------------------------------------------------- flights
def test_flight_estimates_are_ordered_and_linked():
    opts = F.estimate_flights(DEL, GOI, START, START + timedelta(days=3), 2, "INR", RATES, today=TODAY)
    by = {o.label: o for o in opts}
    assert by["cheapest"].price < by["balanced"].price < by["fastest"].price
    assert by["fastest"].stops == 0 and all(o.price_source == "estimate" for o in opts)
    assert "skyscanner.co.in/transport/flights/del/goi/" in by["fastest"].links["Skyscanner"]
    assert "within a week" in by["fastest"].details


def test_international_costs_more_and_peak_season():
    dom = F.estimate_flights(DEL, GOI, date(2027, 2, 10), date(2027, 2, 14), 1, "INR", RATES, today=TODAY)
    intl = F.estimate_flights(DEL, BKK, date(2027, 2, 10), date(2027, 2, 14), 1, "INR", RATES, today=TODAY)
    assert intl[0].price > dom[0].price * 1.5
    m, why = F.demand_multiplier(date(2026, 12, 24), TODAY)
    assert m == pytest.approx(1.3) and why == ["peak holiday season"]
    assert F.demand_multiplier(date(2026, 12, 4), TODAY)[0] == pytest.approx(1.5)


def test_ground_option_uses_car_for_groups():
    a = GeoPoint(query="Pune", name="Pune", display_name="Pune", lat=18.52, lon=73.86, country_code="in")
    b = GeoPoint(query="Panaji", name="Panaji", display_name="Panaji", lat=15.5, lon=73.83, country_code="in")
    assert "train" in F.estimate_ground(a, b, 2, "INR", RATES).carrier.lower()
    car = F.estimate_ground(a, b, 5, "INR", RATES)
    assert car.carrier == "Hired car" and "IRCTC trains" in car.links


def test_live_flights_parsing():
    class Serp:
        def get_json(self, url, params=None, ttl=0, headers=None):
            assert params["engine"] == "google_flights" and params["type"] == 1
            return {"best_flights": [
                {"flights": [{"airline": "IndiGo", "flight_number": "6E 123", "departure_airport": {"time": "2026-12-06 06:00"}}],
                 "total_duration": 150, "price": 14000},
                {"flights": [{"airline": "Air India", "flight_number": "AI 1"}, {"airline": "Air India", "flight_number": "AI 2"}],
                 "total_duration": 400, "price": 9000}]}
    out = F.live_flights(Serp(), "k", DEL, GOI, START, START + timedelta(days=3), 2, "INR")
    by = {o.label: o for o in out}
    assert by["cheapest"].price == 9000 and by["cheapest"].stops == 1
    assert by["fastest"].carrier == "IndiGo" and by["fastest"].price_source == "live"


# ---------------------------------------------------------------------------- hotels
def test_hotel_tiers_from_osm_tags():
    mk = lambda name, **tags: Place(id=name, name=name, lat=15.5, lon=73.8, kind="hotel", tags=tags)  # noqa: E731
    osm = [mk("Hostel X", tourism="hostel"), mk("Three Star", tourism="hotel", stars="3"),
           mk("Palace", tourism="hotel", stars="5"), mk("Plain Hotel", tourism="hotel")]
    assert [H.tier_of(p) for p in osm] == ["budget", "mid", "upscale", None]
    opts = H.estimate_hotels(osm, brief().costs_usd, "Panaji", "Fontainhas", START, START + timedelta(days=3),
                             2, 1, "INR", RATES)
    tiers = {o.tier for o in opts}
    assert tiers == {"budget", "mid", "upscale"}
    mid = [o for o in opts if o.tier == "mid"]
    assert {o.name for o in mid} == {"Three Star", "Plain Hotel"}  # unrated hotel fills the mid tier
    assert mid[0].price_per_night == 5400 and mid[0].total == 16200
    assert "booking.com" in mid[0].links["Booking.com"]


def test_generic_hotels_when_osm_is_empty():
    opts = H.estimate_hotels([], brief().costs_usd, "Panaji", "Fontainhas", START, START + timedelta(days=2),
                             3, 2, "INR", RATES)
    assert len(opts) == 3 and opts[0].name == "Budget stay in Fontainhas" and opts[0].total == 1800 * 2 * 2


# ---------------------------------------------------------------------------- budget agent
def _flights():
    return [FlightOption(id="F-cheapest", label="cheapest", origin_code="DEL", dest_code="GOI", duration_hours=5, price=30000),
            FlightOption(id="F-fastest", label="fastest", origin_code="DEL", dest_code="GOI", duration_hours=2.5, price=45000)]


def _hotels():
    return [HotelOption(id=f"H-{t}", name=t, tier=t, price_per_night=p, total=p * 3) for t, p in
            (("budget", 1800), ("mid", 5400), ("upscale", 16200))]


def test_budget_picks_most_comfortable_fitting_combo():
    b = B.allocate(req(budget=150000), _flights(), _hotels(), brief().costs_usd, RATES)
    assert b.within_budget and b.activities_allowance > 0
    b_small = B.allocate(req(budget=60000), _flights(), _hotels(), brief().costs_usd, RATES)
    assert b_small.within_budget and b_small.hotel_id == "H-budget"
    assert b_small.total + b_small.buffer <= 60000


def test_budget_prefers_activity_money_over_a_nicer_flight():
    # Seen live: a pricier flight that leaves almost nothing to spend at the destination should lose.
    flights = _flights() + [FlightOption(id="F-balanced", label="balanced", origin_code="DEL", dest_code="GOI",
                                         duration_hours=2.5, price=43500)]
    b = B.allocate(req(budget=60000), flights, _hotels(), brief().costs_usd, RATES)
    assert b.flight_id == "F-cheapest" and b.activities_allowance >= 3600


def test_budget_respects_hotel_style():
    b = B.allocate(req(budget=400000, hotel_style="mid"), _flights(), _hotels(), brief().costs_usd, RATES)
    assert b.hotel_id == "H-mid"


def test_budget_infeasible_explains_shortfall():
    b = B.allocate(req(budget=20000), _flights(), _hotels(), brief().costs_usd, RATES)
    assert not b.within_budget and b.flight_id == "F-cheapest" and b.hotel_id == "H-budget"
    assert "more" in b.notes[0]


def test_budget_user_selection_wins():
    b = B.allocate(req(budget=60000), _flights(), _hotels(), brief().costs_usd, RATES, "F-fastest", "H-upscale")
    assert (b.flight_id, b.hotel_id) == ("F-fastest", "H-upscale") and not b.within_budget


def test_budget_check_feedback():
    b = B.allocate(req(budget=100000), _flights(), _hotels(), brief().costs_usd, RATES)
    ok, fb = B.check(itinerary(4, 100), b)
    assert fb is None and ok.activities_planned == 400
    over, fb = B.check(itinerary(4, b.activities_allowance), b)
    assert fb and "allowance" in fb and over.activities_planned == pytest.approx(b.activities_allowance * 4, abs=1)


# ---------------------------------------------------------------------------- weather
def test_weather_uses_forecast_then_last_year():
    http = FakeHttp()
    days = W.get_weather(http, 15.5, 73.8, TODAY + timedelta(days=13), TODAY + timedelta(days=18), today=TODAY)
    assert [d.date for d in days] == [TODAY + timedelta(days=i) for i in range(13, 19)]
    assert {d.source for d in days} == {"forecast", "last-year"}
    assert days[0].summary == "Light rain" and days[0].wet
    archive_call = [u for u in http.calls if "archive" in u]
    assert archive_call


def test_weather_risks_flag_rainy_outdoor_days():
    itin = itinerary(2, 100, outdoor=True)
    wet = [WeatherDay(date=START, summary="Rain", precip_prob=90), WeatherDay(date=START + timedelta(days=1), summary="Clear", precip_prob=0)]
    risks = weather_risks(itin, wet)
    assert len(risks) == 1 and risks[0].startswith("Day 1")
    assert not weather_risks(itinerary(2, 100, outdoor=False), wet)


def test_replan_apply_keeps_dates_and_other_days():
    itin = itinerary(3, 100)
    new = DayPlan(day=2, date="wrong", theme="Indoors", weather_note="Rain",
                  items=[Activity(time="15:00", title="B", place="x", description="", category="sight", indoor=True, est_cost=0),
                         Activity(time="09:00", title="A", place="y", description="", category="sight", indoor=True, est_cost=0)])
    out = apply(itin, ReplanResult(summary_of_changes="s", changed_days=[2], days=[new]))
    assert out.days[1].date == itin.days[1].date and [a.title for a in out.days[1].items] == ["A", "B"]
    assert out.days[0] == itin.days[0] and out.days[2] == itin.days[2]


# ---------------------------------------------------------------------------- guides / places / rag
def test_split_sections_tracks_heading_path_and_skips_noise():
    text = ("Intro text.\n== Get in ==\n=== By plane ===\nFly to GOI.\n=== By train ===\nKonkan Railway.\n"
            "== Connect ==\nWifi.\n== Sleep ==\n" + "A hotel listing. " * 120)
    secs = split_sections(text, max_chars=900)
    names = [s for s, _ in secs]
    assert names[:3] == ["Overview", "Get in > By plane", "Get in > By train"]
    assert "Connect" not in names and names.count("Sleep") >= 2


def test_attractions_filter_admin_areas():
    out = attractions(FakeHttp(), 15.4989, 73.8278)
    assert [p.name for p in out][0].startswith("Our Lady") and all("taluka" not in p.name for p in out)


def test_bm25_context_cites_ids():
    chunks = [GuideChunk(id="G1", source="Wikivoyage: X > Get in", text="Visa on arrival for 30 days."),
              GuideChunk(id="G2", source="Wikivoyage: X > Eat", text="Try the fish curry rice.")]
    ctx = Retriever(chunks).context(["visa entry"], k_each=1)
    assert ctx.startswith("[G1]") and "fish" not in ctx


# ---------------------------------------------------------------------------- http + llm cache
def test_http_cache_and_errors(tmp_path, cfg):
    import httpx

    calls = []

    def handler(request):
        calls.append(str(request.url))
        if "bad" in str(request.url):
            return httpx.Response(503)
        return httpx.Response(200, json={"ok": 1})
    http = Http(cfg, client=httpx.Client(transport=httpx.MockTransport(handler)))
    assert http.get_json("https://api.example/x", params={"a": 1}) == {"ok": 1}
    assert http.get_json("https://api.example/x", params={"a": 1}) == {"ok": 1}
    assert len(calls) == 1  # second call served from disk
    with pytest.raises(ToolError):
        http.get_json("https://api.example/bad")


def test_cached_llm_reuses_answers(tmp_path):
    from conftest import FakeLLM
    from travelplanner.schemas import DestinationBrief

    inner = FakeLLM()
    llm = CachedLLM(inner, tmp_path, "test")
    a = llm.structured(system="s", prompt="p", schema=DestinationBrief)
    b = llm.structured(system="s", prompt="p", schema=DestinationBrief)
    assert a == b and inner.count("DestinationBrief") == 1
