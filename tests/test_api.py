"""REST API over the same service, offline."""

from __future__ import annotations

from fastapi.testclient import TestClient

from travelplanner import api


def test_api_plan_approve_replan_flow(make_planner, request_obj, monkeypatch):
    tp = make_planner()
    monkeypatch.setattr(api, "planner", lambda: tp)
    c = TestClient(api.app)

    r = c.post("/trips", json={"request": request_obj.model_dump(mode="json")})
    assert r.status_code == 200, r.text
    body = r.json()
    trip_id = body["trip_id"]
    assert body["status"] == "awaiting approval" and body["pending"]["kind"] == "approve_booking"

    assert c.post(f"/trips/{trip_id}/replan", json={"event": "rain"}).status_code == 400  # not booked yet
    r = c.post(f"/trips/{trip_id}/decision", json={"action": "approve"})
    assert r.json()["status"] == "booked"

    r = c.post(f"/trips/{trip_id}/replan", json={"event": "Rain on day 2"})
    assert r.json()["status"] == "re-plan proposed"
    r = c.post(f"/trips/{trip_id}/replan/decision", json={"accept": True})
    assert r.json()["status"] == "booked"

    assert c.get(f"/trips/{trip_id}/itinerary.ics").text.startswith("BEGIN:VCALENDAR")
    assert "## Day 1" in c.get(f"/trips/{trip_id}/itinerary.md").text
    assert c.get("/trips").json()[0]["trip_id"] == trip_id
    assert c.get("/trips/nope").status_code == 404
