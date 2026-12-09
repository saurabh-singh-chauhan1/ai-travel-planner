"""The full LangGraph workflow, offline: research fan-out, budget loop, approval, booking, re-planning."""

from __future__ import annotations

from datetime import timedelta

import pytest

from conftest import START, FakeHttp, FakeLLM
from travelplanner.schemas import ParsedRequest


def test_plan_pauses_for_approval_then_books(make_planner, request_obj):
    llm = FakeLLM(costs=(500,))
    tp = make_planner(llm=llm)
    v = tp.plan(request=request_obj)

    assert v.status == "awaiting approval"
    assert v.pending["kind"] == "approve_booking"
    assert v.next_nodes == ("approval",)
    assert not v.bookings
    # parallel research produced everything
    assert v.weather and v.places and v.chunks and v.transport and v.hotels
    assert all(p.name != "Tiswadi taluka" for p in v.places)  # admin areas filtered out
    assert any(c.source.startswith("Wikivoyage: Panaji > Get in") for c in v.chunks)
    assert not any("Connect" in c.source for c in v.chunks)
    assert v.budget.within_budget and v.budget.activities_planned == 2000
    assert len(v.itinerary.days) == 4 and v.itinerary.days[0].date == START.isoformat()
    # one brief + one itinerary = the whole LLM cost of a plan made from the form
    assert llm.count("DestinationBrief") == 1 and llm.count("Itinerary") == 1
    assert tp.trips()[0]["status"] == "awaiting approval"

    v = tp.approve(v.trip_id)
    assert v.status == "booked" and v.pending is None
    assert {b.kind for b in v.bookings} == {"flight", "hotel"}
    assert all(b.ref.startswith("TP-") and b.checkout_links for b in v.bookings)
    assert tp.memory.trip(v.trip_id)["status"] == "booked"
    assert len(tp.memory.bookings(v.trip_id)) == 2


def test_over_budget_itinerary_is_sent_back_once(make_planner, request_obj):
    llm = FakeLLM(costs=(50000, 300))  # first plan blows the allowance, the revision fits
    v = make_planner(llm=llm).plan(request=request_obj)
    assert llm.count("Itinerary") == 2
    revision_prompt = [c for c in llm.calls if c["schema"] == "Itinerary"][1]["prompt"]
    assert "REVISION REQUIRED" in revision_prompt and "PREVIOUS PLAN" in revision_prompt
    assert v.budget.activities_planned == 1200
    assert any("sending back" in line for line in v.log)


def test_revision_limit_leaves_decision_to_user(make_planner, request_obj):
    llm = FakeLLM(costs=(50000,))
    v = make_planner(llm=llm).plan(request=request_obj)
    assert llm.count("Itinerary") == 2  # original + max_revisions (1)
    assert v.status == "awaiting approval"
    assert any("still exceed" in w for w in v.warnings)


def test_change_options_replans_with_chosen_hotel(make_planner, request_obj):
    llm = FakeLLM()
    tp = make_planner(llm=llm)
    v = tp.plan(request=request_obj)
    upscale = next(h for h in v.hotels if h.tier == "upscale")
    v = tp.change_options(v.trip_id, hotel_id=upscale.id)
    assert v.budget.hotel_id == upscale.id
    assert v.status == "awaiting approval"
    last = [c for c in llm.calls if c["schema"] == "Itinerary"][-1]["prompt"]
    assert upscale.name in last and "PREVIOUS PLAN" in last


def test_revise_with_feedback_and_cancel(make_planner, request_obj):
    llm = FakeLLM()
    tp = make_planner(llm=llm)
    v = tp.plan(request=request_obj)
    v = tp.revise(v.trip_id, "More beaches, no museums")
    assert "More beaches, no museums" in [c for c in llm.calls if c["schema"] == "Itinerary"][-1]["prompt"]
    assert v.status == "awaiting approval"
    v = tp.cancel(v.trip_id)
    assert v.status == "cancelled" and not v.bookings
    with pytest.raises(ValueError):
        tp.approve(v.trip_id)


def test_replan_after_booking_needs_acceptance(make_planner, request_obj):
    llm = FakeLLM()
    tp = make_planner(llm=llm)
    v = tp.approve(tp.plan(request=request_obj).trip_id)
    assert tp.weather_risks(v.trip_id)  # fake forecast is rainy and the plan is outdoors
    with pytest.raises(ValueError):
        tp.decide_replan(v.trip_id, accept=True)  # nothing proposed yet

    v = tp.replan(v.trip_id, "Heavy rain on day 2")
    assert v.status == "re-plan proposed"
    summary, changed, proposed = v.proposal
    assert changed == [2] and proposed.days[1].items[0].title == "Museum"
    assert v.itinerary.days[1].items[0].title == "Church visit"  # unchanged until accepted

    v = tp.decide_replan(v.trip_id, accept=False)
    assert v.itinerary.days[1].items[0].title == "Church visit" and v.status == "booked"

    v = tp.decide_replan(tp.replan(v.trip_id, "Heavy rain on day 2").trip_id, accept=True)
    assert v.itinerary.days[1].items[0].title == "Museum"
    assert v.itinerary.days[1].date == (START + timedelta(days=1)).isoformat()
    assert v.budget.activities_planned == 500 * 3 + 200
    assert v.status == "booked" and len(v.bookings) == 2


def test_tools_failing_degrade_gracefully(make_planner, request_obj):
    http = FakeHttp(fail=("overpass", "mail.ru", "kumi", "wikivoyage", "frankfurter"))
    v = make_planner(http=http).plan(request=request_obj)
    assert v.status == "awaiting approval"
    assert all(h.lat is None for h in v.hotels)  # generic tiers
    assert any("Hotel names unavailable" in w for w in v.warnings)
    assert any("approximate rates" in w for w in v.warnings)
    assert not v.chunks and any("No travel guide found" in w for w in v.warnings)
    assert v.itinerary is not None  # still planned, from general knowledge


def test_saved_preferences_and_past_trips_feed_rag(make_planner, request_obj):
    tp = make_planner()
    tp.memory.set_prefs(diet="vegetarian", interests=["history"])
    first = tp.approve(tp.plan(request=request_obj).trip_id)
    tp.memory.review_trip(first.trip_id, 4, "Loved the Latin Quarter walk, skip casinos")
    v = tp.plan(request=request_obj)
    sources = [c.source for c in v.chunks]
    assert "Your saved preferences" in sources and any(s.startswith("Your past trip") for s in sources)
    assert any("vegetarian" in c.text for c in v.chunks)


def test_free_text_request_uses_planner(make_planner):
    parsed = ParsedRequest(origin="Delhi", destination="Panaji", start_date=START.isoformat(),
                           end_date=(START + timedelta(days=2)).isoformat(), travellers=2, budget=50000,
                           currency="INR", interests=["food"], pace="relaxed", hotel_style="budget", notes="")
    llm = FakeLLM(parsed=parsed)
    v = make_planner(llm=llm).plan(query="3 days in Panaji from Delhi for 2, 50k, food, cheap stay")
    assert llm.count("ParsedRequest") == 1
    assert v.request.hotel_style == "budget" and v.request.nights == 2
    assert v.chosen_hotel.tier == "budget"


def test_short_trip_offers_ground_transport(make_planner, request_obj):
    req = request_obj.model_copy(update={"origin": "Pune"})  # ~340 km from Panaji
    v = make_planner().plan(request=req)
    assert any(t.mode == "ground" for t in v.transport)


def test_pending_plan_survives_restart(make_planner, request_obj):
    v = make_planner().plan(request=request_obj)
    again = make_planner()  # new process, same data dir -> same SQLite checkpoints
    assert again.view(v.trip_id).status == "awaiting approval"
    assert again.approve(v.trip_id).status == "booked"


def test_exports_and_extras(make_planner, request_obj):
    tp = make_planner()
    v = tp.approve(tp.plan(request=request_obj).trip_id)
    md = tp.markdown(v.trip_id)
    assert md.startswith("# Panaji Highlights") and "## Day 1" in md and "TP-" in md and "## Sources" in md
    ics = tp.ics(v.trip_id)
    assert ics.count("BEGIN:VEVENT") == 12 and "DTSTART:" in ics
    pts = tp.map_points(v.trip_id)
    assert any(p["name"].startswith("Our Lady") for p in pts)
    assert tp.extras(v.trip_id) is None
    ex = tp.make_extras(v.trip_id)
    assert tp.extras(v.trip_id) == ex
