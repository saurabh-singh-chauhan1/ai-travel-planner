"""REST API (FastAPI) over the same TravelPlanner service.

    uv run travelplanner serve        # then open http://127.0.0.1:8000/docs

POST /trips                     plan (form fields or {"query": "..."}); returns when the plan awaits approval
GET  /trips                     list trips
GET  /trips/{id}                full trip state
POST /trips/{id}/decision       {"action": "approve" | "change" | "revise" | "cancel", ...}
POST /trips/{id}/replan         {"event": "flight delayed 5 hours"}
POST /trips/{id}/replan/decision {"accept": true}
GET  /trips/{id}/risks          weather risks for the current plan
POST /trips/{id}/extras         packing list + phrases
GET  /trips/{id}/itinerary.md   Markdown export
GET  /trips/{id}/itinerary.ics  calendar export
"""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel

from .llm import LLMError
from .schemas import TripExtras, TripRequest
from .service import TravelPlanner, TripView

app = FastAPI(title="AI Travel Planner & Booker", version="0.1.0")


@lru_cache(maxsize=1)
def planner() -> TravelPlanner:
    return TravelPlanner()


class PlanBody(BaseModel):
    request: TripRequest | None = None
    query: str | None = None


class Decision(BaseModel):
    action: Literal["approve", "change", "revise", "cancel"]
    flight_id: str | None = None
    hotel_id: str | None = None
    feedback: str = ""


class ReplanBody(BaseModel):
    event: str


class ReplanDecision(BaseModel):
    accept: bool


def _out(v: TripView) -> dict:
    return {"trip_id": v.trip_id, "status": v.status, "pending": v.pending, "warnings": v.warnings,
            "log": v.log, "state": v.state}


def _call(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except KeyError as e:
        raise HTTPException(404, str(e)) from e
    except (ValueError, LLMError) as e:
        raise HTTPException(400, str(e)) from e


@app.post("/trips")
def create_trip(body: PlanBody) -> dict:
    return _out(_call(planner().plan, request=body.request, query=body.query))


@app.get("/trips")
def list_trips() -> list[dict]:
    return planner().trips()


@app.get("/trips/{trip_id}")
def get_trip(trip_id: str) -> dict:
    return _out(_call(planner().view, trip_id))


@app.post("/trips/{trip_id}/decision")
def decide(trip_id: str, d: Decision) -> dict:
    tp = planner()
    if d.action == "approve":
        v = _call(tp.approve, trip_id)
    elif d.action == "change":
        v = _call(tp.change_options, trip_id, d.flight_id, d.hotel_id)
    elif d.action == "revise":
        v = _call(tp.revise, trip_id, d.feedback)
    else:
        v = _call(tp.cancel, trip_id)
    return _out(v)


@app.post("/trips/{trip_id}/replan")
def replan(trip_id: str, body: ReplanBody) -> dict:
    return _out(_call(planner().replan, trip_id, body.event))


@app.post("/trips/{trip_id}/replan/decision")
def replan_decision(trip_id: str, body: ReplanDecision) -> dict:
    return _out(_call(planner().decide_replan, trip_id, body.accept))


@app.get("/trips/{trip_id}/risks")
def risks(trip_id: str) -> list[str]:
    return _call(planner().weather_risks, trip_id)


@app.post("/trips/{trip_id}/extras")
def extras(trip_id: str) -> TripExtras:
    return _call(planner().make_extras, trip_id)


@app.get("/trips/{trip_id}/itinerary.md", response_class=PlainTextResponse)
def markdown(trip_id: str) -> str:
    return _call(planner().markdown, trip_id)


@app.get("/trips/{trip_id}/itinerary.ics", response_class=PlainTextResponse)
def ics(trip_id: str) -> PlainTextResponse:
    return PlainTextResponse(_call(planner().ics, trip_id), media_type="text/calendar")
