"""One entry point for the CLI, the FastAPI server and the Streamlit UI.

    tp = TravelPlanner()
    view = tp.plan(query="4 days in Panaji from Delhi, 2 people, 60k INR, beaches and food")
    # ... show view.itinerary / view.budget / view.transport / view.hotels, then:
    view = tp.approve(view.trip_id)                          # books (simulated) and saves the trip
    view = tp.replan(view.trip_id, "Rain all day on day 2")  # proposes changes
    view = tp.decide_replan(view.trip_id, accept=True)
"""

from __future__ import annotations

import sqlite3
import uuid
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Callable, Iterator

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

from .agents import extras as extras_agent, replanner
from .booking import Booker, SimulatedBooker
from .config import Settings, settings as default_settings
from .exporters import itinerary_ics, itinerary_markdown, map_points
from .graph import Deps, build_graph
from .http import Http
from .llm import LLM, make_llm
from .memory import Memory
from .schemas import (Booking, BudgetBreakdown, DestinationBrief, FlightOption, GuideChunk, HotelOption, Itinerary,
                      Place, TripExtras, TripRequest, WeatherDay)


@dataclass
class TripView:
    """Read-only view of a trip's state with typed accessors."""

    trip_id: str
    state: dict
    pending: dict | None = None   # the interrupt payload when the graph waits for you
    next_nodes: tuple = field(default_factory=tuple)

    def _get(self, key, model):
        v = self.state.get(key)
        return model.model_validate(v) if v else None

    def _list(self, key, model) -> list:
        return [model.model_validate(x) for x in self.state.get(key) or []]

    @property
    def status(self) -> str:
        if self.pending:
            return "awaiting approval" if self.pending.get("kind") == "approve_booking" else "re-plan proposed"
        return self.state.get("status", "new")

    request = property(lambda self: self._get("request", TripRequest))
    brief = property(lambda self: self._get("brief", DestinationBrief))
    budget = property(lambda self: self._get("budget", BudgetBreakdown))
    itinerary = property(lambda self: self._get("itinerary", Itinerary))
    transport = property(lambda self: self._list("transport", FlightOption))
    hotels = property(lambda self: self._list("hotels", HotelOption))
    weather = property(lambda self: self._list("weather", WeatherDay))
    places = property(lambda self: self._list("places", Place))
    chunks = property(lambda self: self._list("chunks", GuideChunk))
    bookings = property(lambda self: self._list("bookings", Booking))
    log = property(lambda self: self.state.get("log") or [])
    warnings = property(lambda self: list(dict.fromkeys(self.state.get("warnings") or [])))

    @property
    def proposal(self) -> tuple[str, list[int], Itinerary] | None:
        p = self.state.get("proposal") or {}
        return (p["summary"], p["changed_days"], Itinerary.model_validate(p["itinerary"])) if p else None

    @property
    def chosen_transport(self) -> FlightOption | None:
        b = self.budget
        return next((f for f in self.transport if b and f.id == b.flight_id), None)

    @property
    def chosen_hotel(self) -> HotelOption | None:
        b = self.budget
        return next((h for h in self.hotels if b and h.id == b.hotel_id), None)


class TravelPlanner:
    def __init__(self, cfg: Settings | None = None, llm: LLM | None = None, http: Http | None = None,
                 booker: Booker | None = None, today: Callable[[], date] = date.today):
        self.cfg = cfg or default_settings
        self.cfg.ensure_dirs()
        self.llm = llm or make_llm(self.cfg)
        self.http = http or Http(self.cfg)
        self.memory = Memory(self.cfg.db_path)
        conn = sqlite3.connect(self.cfg.checkpoint_path, check_same_thread=False)
        self.checkpointer = SqliteSaver(conn)
        self.graph = build_graph(Deps(self.cfg, self.llm, self.http, self.memory, booker or SimulatedBooker(), today),
                                 checkpointer=self.checkpointer)

    # ------------------------------------------------------------------ running the graph
    @staticmethod
    def _config(trip_id: str) -> dict:
        return {"configurable": {"thread_id": trip_id}}

    def view(self, trip_id: str) -> TripView:
        snap = self.graph.get_state(self._config(trip_id))
        if not snap.values:
            raise KeyError(f"No trip '{trip_id}'")
        interrupts = list(getattr(snap, "interrupts", ()) or [])
        if not interrupts:
            for task in snap.tasks or ():
                interrupts += list(task.interrupts or ())
        pending = interrupts[0].value if interrupts else None
        return TripView(trip_id, dict(snap.values), pending, tuple(snap.next or ()))

    def stream(self, trip_id: str, graph_input: Any) -> Iterator[tuple[str, list[str]]]:
        """Run until the graph finishes or waits for you; yields (node name, its log lines) as each step ends."""
        for chunk in self.graph.stream(graph_input, self._config(trip_id), stream_mode="updates"):
            for node, update in chunk.items():
                if node == "__interrupt__":
                    yield node, []
                else:
                    yield node, list((update or {}).get("log") or [])

    def _run(self, trip_id: str, graph_input: Any) -> TripView:
        for _ in self.stream(trip_id, graph_input):
            pass
        return self.view(trip_id)

    # ------------------------------------------------------------------ planning
    @staticmethod
    def new_trip_id() -> str:
        return "trip-" + uuid.uuid4().hex[:8]

    def start_input(self, trip_id: str, request: TripRequest | None = None, query: str | None = None) -> dict:
        if request is None and not (query or "").strip():
            raise ValueError("Give a trip request (form) or describe the trip in words.")
        inp: dict = {"trip_id": trip_id}
        if request is not None:
            inp["request"] = request.model_dump(mode="json")
        else:
            inp["query"] = query
        return inp

    def plan(self, request: TripRequest | None = None, query: str | None = None, trip_id: str | None = None) -> TripView:
        trip_id = trip_id or self.new_trip_id()
        return self._run(trip_id, self.start_input(trip_id, request, query))

    def _resume(self, trip_id: str, value: dict, expect: str) -> TripView:
        v = self.view(trip_id)
        if not v.pending or v.pending.get("kind") != expect:
            raise ValueError(f"Trip {trip_id} is not waiting for that decision (status: {v.status}).")
        return self._run(trip_id, Command(resume=value))

    def approve(self, trip_id: str) -> TripView:
        return self._resume(trip_id, {"action": "approve"}, "approve_booking")

    def change_options(self, trip_id: str, flight_id: str | None = None, hotel_id: str | None = None) -> TripView:
        return self._resume(trip_id, {"action": "change", "flight_id": flight_id, "hotel_id": hotel_id},
                            "approve_booking")

    def revise(self, trip_id: str, feedback: str) -> TripView:
        return self._resume(trip_id, {"action": "revise", "feedback": feedback}, "approve_booking")

    def cancel(self, trip_id: str) -> TripView:
        return self._resume(trip_id, {"action": "cancel"}, "approve_booking")

    # ------------------------------------------------------------------ after booking
    def weather_risks(self, trip_id: str) -> list[str]:
        v = self.view(trip_id)
        return replanner.weather_risks(v.itinerary, v.weather) if v.itinerary else []

    def replan(self, trip_id: str, event: str) -> TripView:
        v = self.view(trip_id)
        if v.status != "booked":
            raise ValueError("Re-planning is for approved trips; while a plan awaits approval, use revise instead.")
        if not event.strip():
            raise ValueError("Describe what changed, e.g. 'flight delayed 5 hours' or 'rain on day 2'.")
        return self._run(trip_id, {"event": event.strip()})

    def decide_replan(self, trip_id: str, accept: bool) -> TripView:
        return self._resume(trip_id, {"accept": accept}, "approve_replan")

    def make_extras(self, trip_id: str) -> TripExtras:
        v = self.view(trip_id)
        if not v.itinerary:
            raise ValueError("Plan the trip first.")
        ex = extras_agent.make_extras(self.llm, v.request, v.brief, v.itinerary, v.weather)
        self.memory.save_extras(trip_id, ex.model_dump_json())
        return ex

    def extras(self, trip_id: str) -> TripExtras | None:
        raw = self.memory.load_extras(trip_id)
        return TripExtras.model_validate_json(raw) if raw else None

    # ------------------------------------------------------------------ exports / history
    def markdown(self, trip_id: str) -> str:
        v = self.view(trip_id)
        return itinerary_markdown(v.request, v.itinerary, v.brief, v.budget, v.chosen_transport, v.chosen_hotel,
                                  v.bookings, v.chunks)

    def ics(self, trip_id: str) -> str:
        v = self.view(trip_id)
        return itinerary_ics(v.request, v.itinerary, trip_id)

    def map_points(self, trip_id: str) -> list[dict]:
        v = self.view(trip_id)
        return map_points(v.itinerary, v.places, v.chosen_hotel) if v.itinerary else []

    def trips(self) -> list[dict]:
        return self.memory.trips()
