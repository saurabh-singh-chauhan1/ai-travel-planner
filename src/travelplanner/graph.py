"""The trip-planning workflow as a LangGraph state machine.

    START ─► parse ─► geocode ─┬─► weather ──┐
                               ├─► guides ───┤   research tools run in parallel
                               ├─► places ───┼─► brief ─┬─► transport ─┐   flight + hotel agents in parallel
                               ├─► airports ─┤          └─► hotels ────┴─► budget ─► itinerary ─► budget_check
                               └─► fx ───────┘                                         ▲              │
                                                                       over budget ────┘              │
                                                         ┌──────── approval (human: interrupt) ◄─────┘
                                                         ├─ approve ─► book ─► END
                                                         ├─ change options ─► budget ...
                                                         ├─ revise with feedback ─► itinerary ...
                                                         └─ cancel ─► END
    START (with an event, after booking) ─► replan ─► replan_review (human: interrupt) ─► END

State is checkpointed in SQLite after every step, so a plan waiting for approval survives restarts:
`travelplanner approve <trip_id>` (or the UI) resumes it hours later.
Everything in the state is plain JSON-like data (pydantic models are dumped to dicts).
"""

from __future__ import annotations

import operator
from dataclasses import dataclass, field
from datetime import date
from typing import Annotated, Any, Callable, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from .agents import activities, budget as budget_agent, lodging, planner, replanner, transport
from .booking import Booker, SimulatedBooker
from .config import Settings
from .http import Http, ToolError
from .llm import LLM
from .memory import Memory, notes_chunks
from .rag import build_retriever
from .schemas import (Airport, BudgetBreakdown, DestinationBrief, FlightOption, GeoPoint, GuideChunk, HotelOption,
                      Itinerary, Place, TripRequest, WeatherDay)
from .tools import guides, places as places_tool, weather as weather_tool
from .tools.currency import Rates, get_rates
from .tools.geo import currency_for, geocode


class TripState(TypedDict, total=False):
    trip_id: str
    query: str
    request: dict
    origin: dict
    dest: dict
    airports: dict
    weather: list[dict]
    chunks: list[dict]
    places: list[dict]
    osm_hotels: list[dict]
    rates: dict
    brief: dict
    transport: list[dict]
    hotels: list[dict]
    selection: dict
    budget: dict
    itinerary: dict
    feedback: str
    revisions: int
    bookings: list[dict]
    status: str
    event: str
    proposal: dict
    log: Annotated[list[str], operator.add]
    warnings: Annotated[list[str], operator.add]


@dataclass
class Deps:
    cfg: Settings
    llm: LLM
    http: Http
    memory: Memory
    booker: Booker = field(default_factory=SimulatedBooker)
    today: Callable[[], date] = date.today


# --------------------------------------------------------------------------- helpers
def _req(s: TripState) -> TripRequest:
    return TripRequest.model_validate(s["request"])


def _list(model, items) -> list:
    return [model.model_validate(x) for x in items or []]


def _pick(options: list[dict], wanted: str) -> dict:
    return next((o for o in options if o["id"] == wanted), options[0])


def _dump(items) -> list[dict]:
    return [x.model_dump(mode="json") for x in items]


def build_graph(deps: Deps, checkpointer=None):
    cfg, llm, http, memory = deps.cfg, deps.llm, deps.http, deps.memory

    # ------------------------------------------------------------------ planning
    def route_start(s: TripState) -> str:
        return "replan" if s.get("event") and s.get("itinerary") else "parse"

    def parse(s: TripState) -> dict:
        if s.get("request"):
            req = TripRequest.model_validate(s["request"])
            how = "form"
        else:
            req = planner.parse_request(llm, s["query"], memory.get_prefs(), deps.today())
            how = "your message"
        return {"request": req.model_dump(mode="json"), "status": "planning", "revisions": 0, "feedback": "",
                "log": [f"Planner: read the trip from {how}: {req.origin} → {req.destination}, {req.start_date} to "
                        f"{req.end_date}, {req.travellers} traveller(s), budget {req.currency} {req.budget:,.0f}."]}

    def geocode_node(s: TripState) -> dict:
        req = _req(s)
        try:
            origin = geocode(http, req.origin)
            dest = geocode(http, req.destination)
        except ToolError as e:
            raise ValueError(str(e)) from e
        warn = []
        if dest.kind in ("state", "country", "region", "province"):
            warn.append(f"'{req.destination}' is a {dest.kind}; plans work best for a city or town "
                        f"(e.g. a town in {dest.name}).")
        return {"origin": origin.model_dump(), "dest": dest.model_dump(), "warnings": warn,
                "log": [f"Maps: found {dest.display_name} ({dest.lat:.3f}, {dest.lon:.3f})."]}

    def weather_node(s: TripState) -> dict:
        req, dest = _req(s), GeoPoint.model_validate(s["dest"])
        try:
            days = weather_tool.get_weather(http, dest.lat, dest.lon, req.start_date, req.end_date, deps.today())
        except ToolError as e:
            return {"weather": [], "warnings": [f"Weather unavailable ({e})."]}
        kind = "forecast" if days and all(d.source == "forecast" for d in days) else "last year's weather as a guide"
        wet = sum(d.wet for d in days)
        return {"weather": _dump(days),
                "log": [f"Weather: {len(days)} days ({kind}); {wet} wet day(s)."]}

    def guides_node(s: TripState) -> dict:
        req, dest, origin = _req(s), GeoPoint.model_validate(s["dest"]), GeoPoint.model_validate(s["origin"])
        abroad = bool(dest.country_code) and dest.country_code != origin.country_code
        chunks: list[GuideChunk] = []
        warn = []
        try:
            chunks = guides.guide_chunks(http, req.destination, dest.country, include_country=abroad)
        except ToolError as e:
            warn.append(f"No travel guide found ({e}); the plan relies on general knowledge.")
        personal = memory.as_chunks(exclude_trip=s.get("trip_id")) + notes_chunks(cfg.notes_dir)
        sources = len({c.source.split(' > ')[0] for c in chunks})
        return {"chunks": _dump(chunks + personal), "warnings": warn,
                "log": [f"Guides (RAG): indexed {len(chunks)} sections from {sources} guide page(s) and "
                        f"{len(personal)} item(s) from your preferences, past trips and notes."]}

    def places_node(s: TripState) -> dict:
        dest = GeoPoint.model_validate(s["dest"])
        out: dict[str, Any] = {"places": [], "osm_hotels": [], "warnings": []}
        try:
            out["places"] = _dump(places_tool.attractions(http, dest.lat, dest.lon))
        except ToolError as e:
            out["warnings"].append(f"Attractions lookup failed ({e}).")
        try:
            out["osm_hotels"] = _dump(places_tool.hotels(http, dest.lat, dest.lon))
        except ToolError as e:
            out["warnings"].append(f"Hotel names unavailable ({e}); showing generic hotel tiers.")
        out["log"] = [f"Places: {len(out['places'])} attractions (Wikipedia) and {len(out['osm_hotels'])} hotels "
                      "(OpenStreetMap) nearby."]
        return out

    def airports_node(s: TripState) -> dict:
        origin, dest = GeoPoint.model_validate(s["origin"]), GeoPoint.model_validate(s["dest"])
        o, d = transport.find_airports(http, cfg, origin, dest)
        names = " → ".join(f"{a.iata} ({a.distance_km:.0f} km away)" if a else "none nearby" for a in (o, d))
        return {"airports": {"origin": o.model_dump() if o else None, "dest": d.model_dump() if d else None},
                "log": [f"Airports: {names}."]}

    def fx_node(s: TripState) -> dict:
        rates = get_rates(http)
        warn = [] if rates.live else ["Live exchange rates unavailable; using approximate rates."]
        return {"rates": rates.to_dict(), "warnings": warn,
                "log": [f"Currency: {'ECB rates of ' + rates.as_of if rates.live else 'approximate rates'}."]}

    def brief_node(s: TripState) -> dict:
        req = _req(s)
        chunks = _list(GuideChunk, s.get("chunks"))
        retriever = build_retriever(chunks, cfg.retrieval) if chunks else None
        brief = planner.destination_brief(llm, req, GeoPoint.model_validate(s["dest"]),
                                          GeoPoint.model_validate(s["origin"]), retriever,
                                          _list(WeatherDay, s.get("weather")))
        if not brief.local_currency:
            brief.local_currency = currency_for(s["dest"].get("country_code", ""))
        return {"brief": brief.model_dump(mode="json"),
                "log": [f"Planner: destination brief ready; best areas: {', '.join(brief.best_areas_to_stay[:3])}."]}

    def transport_node(s: TripState) -> dict:
        req = _req(s)
        air = s.get("airports") or {}
        opts, notes = transport.find_transport(
            http, cfg, req, GeoPoint.model_validate(s["origin"]), GeoPoint.model_validate(s["dest"]),
            Airport.model_validate(air["origin"]) if air.get("origin") else None,
            Airport.model_validate(air["dest"]) if air.get("dest") else None,
            Rates.from_dict(s["rates"]), deps.today())
        cheapest = min(opts, key=lambda o: o.price)
        return {"transport": _dump(opts), "warnings": notes,
                "log": [f"Flight agent: {len(opts)} option(s); cheapest {req.currency} {cheapest.price:,.0f} "
                        f"({cheapest.label})."]}

    def hotels_node(s: TripState) -> dict:
        req = _req(s)
        opts, notes = lodging.find_hotels(http, cfg, req, GeoPoint.model_validate(s["dest"]),
                                          _list(Place, s.get("osm_hotels")),
                                          DestinationBrief.model_validate(s["brief"]), Rates.from_dict(s["rates"]))
        return {"hotels": _dump(opts), "warnings": notes,
                "log": [f"Hotel agent: {len(opts)} option(s) across budget / mid / upscale."]}

    def budget_node(s: TripState) -> dict:
        req = _req(s)
        sel = s.get("selection") or {}
        b = budget_agent.allocate(req, _list(FlightOption, s["transport"]), _list(HotelOption, s["hotels"]),
                                  DestinationBrief.model_validate(s["brief"]).costs_usd, Rates.from_dict(s["rates"]),
                                  sel.get("flight_id"), sel.get("hotel_id"))
        f, h = _pick(s["transport"], b.flight_id), _pick(s["hotels"], b.hotel_id)
        verdict = "fits" if b.within_budget else "does NOT fit"
        return {"budget": b.model_dump(), "revisions": 0,
                "log": [f"Budget agent: picked {f['label']} transport + {h['name']} ({h['tier']}); plan {verdict} "
                        f"the budget; {req.currency} {b.activities_allowance:,.0f} left for activities."]}

    def itinerary_node(s: TripState) -> dict:
        req = _req(s)
        b = BudgetBreakdown.model_validate(s["budget"])
        chunks = _list(GuideChunk, s.get("chunks"))
        previous = Itinerary.model_validate(s["itinerary"]) if s.get("feedback") and s.get("itinerary") else None
        itin = activities.build_itinerary(
            llm, req, DestinationBrief.model_validate(s["brief"]), _list(WeatherDay, s.get("weather")),
            _list(Place, s.get("places")), build_retriever(chunks, cfg.retrieval) if chunks else None, b,
            FlightOption.model_validate(_pick(s["transport"], b.flight_id)),
            HotelOption.model_validate(_pick(s["hotels"], b.hotel_id)), s.get("feedback", ""), previous)
        verb = "revised" if previous else "wrote"
        return {"itinerary": itin.model_dump(mode="json"), "feedback": "",
                "log": [f"Activities agent: {verb} a {len(itin.days)}-day plan "
                        f"({sum(len(d.items) for d in itin.days)} items)."]}

    def budget_check(s: TripState) -> dict:
        itin = Itinerary.model_validate(s["itinerary"])
        b, feedback = budget_agent.check(itin, BudgetBreakdown.model_validate(s["budget"]))
        out: dict[str, Any] = {"budget": b.model_dump()}
        if feedback and s.get("revisions", 0) < cfg.max_revisions:
            out |= {"feedback": feedback, "revisions": s.get("revisions", 0) + 1,
                    "log": [f"Budget check: over the activities allowance - sending back for re-planning. {feedback}"]}
        elif feedback:
            out |= {"warnings": [f"Activities still exceed the allowance after {cfg.max_revisions} revision(s): "
                                 f"{feedback}"], "log": ["Budget check: still over; leaving the decision to you."]}
        else:
            out["log"] = [f"Budget check: activities {b.currency} {b.activities_planned:,.0f} within the "
                          f"{b.currency} {b.activities_allowance:,.0f} allowance."]
        return out

    def after_check(s: TripState) -> str:
        return "itinerary" if s.get("feedback") else "approval"

    # ------------------------------------------------------------------ human approval + booking
    def approval(s: TripState) -> Command:
        req, b = _req(s), BudgetBreakdown.model_validate(s["budget"])
        itin = Itinerary.model_validate(s["itinerary"])
        memory.upsert_trip(s["trip_id"], title=itin.title, destination=req.destination,
                           start_date=req.start_date.isoformat(), end_date=req.end_date.isoformat(),
                           status="awaiting approval", total=b.total, currency=req.currency, summary=itin.overview)
        decision = interrupt({"kind": "approve_booking", "flight_id": b.flight_id, "hotel_id": b.hotel_id,
                              "total": b.total, "currency": b.currency, "within_budget": b.within_budget})
        action = (decision or {}).get("action", "approve")
        if action == "approve":
            return Command(goto="book", update={"status": "booking", "log": ["You approved the plan."]})
        if action == "change":
            sel = {"flight_id": decision.get("flight_id") or b.flight_id,
                   "hotel_id": decision.get("hotel_id") or b.hotel_id}
            f, h = _pick(s["transport"], sel["flight_id"]), _pick(s["hotels"], sel["hotel_id"])
            fb = (f"The traveller switched to transport '{f['carrier']} ({f['label']}, about {f['duration_hours']} h)' "
                  f"and hotel '{h['name']}' in {h['area'] or req.destination}. Adjust arrival/departure timing and "
                  "the areas visited, and keep within the new activities allowance.")
            return Command(goto="budget", update={"selection": sel, "feedback": fb,
                                                  "log": ["You changed the transport/hotel; re-planning."]})
        if action == "revise":
            fb = (decision.get("feedback") or "").strip() or "Improve the plan."
            return Command(goto="itinerary", update={"feedback": f"Traveller's feedback: {fb}", "revisions": 0,
                                                     "log": [f"You asked for changes: {fb}"]})
        memory.set_status(s["trip_id"], "cancelled")
        return Command(goto=END, update={"status": "cancelled", "log": ["You cancelled the plan."]})

    def book(s: TripState) -> dict:
        req, b = _req(s), BudgetBreakdown.model_validate(s["budget"])
        f = FlightOption.model_validate(_pick(s["transport"], b.flight_id))
        h = HotelOption.model_validate(_pick(s["hotels"], b.hotel_id))
        bookings = [deps.booker.book(s["trip_id"], item, req.currency) for item in (f, h)]
        for bk in bookings:
            memory.add_booking(s["trip_id"], bk)
        memory.set_status(s["trip_id"], "booked")
        return {"bookings": _dump(bookings), "status": "booked",
                "log": [f"Booking: {', '.join(bk.ref for bk in bookings)} via {deps.booker.name} booking."]}

    # ------------------------------------------------------------------ re-planning after booking
    def replan_node(s: TripState) -> dict:
        req = _req(s)
        dest = GeoPoint.model_validate(s["dest"])
        weather = _list(WeatherDay, s.get("weather"))
        warn = []
        try:  # refresh: the forecast may have changed since planning
            weather = weather_tool.get_weather(http, dest.lat, dest.lon, req.start_date, req.end_date, deps.today())
        except ToolError as e:
            warn.append(f"Could not refresh the weather ({e}); using the earlier forecast.")
        itin = Itinerary.model_validate(s["itinerary"])
        result = replanner.replan(llm, req, itin, s["event"], weather, _list(Place, s.get("places")),
                                  BudgetBreakdown.model_validate(s["budget"]))
        proposed = replanner.apply(itin, result)
        return {"weather": _dump(weather), "warnings": warn,
                "proposal": {"summary": result.summary_of_changes, "changed_days": result.changed_days,
                             "itinerary": proposed.model_dump(mode="json")},
                "log": [f"Re-planner: '{s['event']}' → changes to day(s) {result.changed_days}."]}

    def replan_review(s: TripState) -> dict:
        decision = interrupt({"kind": "approve_replan", "summary": s["proposal"]["summary"],
                              "changed_days": s["proposal"]["changed_days"]})
        if (decision or {}).get("accept"):
            itin = Itinerary.model_validate(s["proposal"]["itinerary"])
            b, _ = budget_agent.check(itin, BudgetBreakdown.model_validate(s["budget"]))
            return {"itinerary": itin.model_dump(mode="json"), "budget": b.model_dump(), "event": "", "proposal": {},
                    "log": ["You accepted the re-plan."]}
        return {"event": "", "proposal": {}, "log": ["You kept the original plan."]}

    # ------------------------------------------------------------------ wiring
    g = StateGraph(TripState)
    g.add_node("parse", parse)
    g.add_node("geocode", geocode_node)
    research = {"weather": weather_node, "guides": guides_node, "places": places_node, "airports": airports_node,
                "fx": fx_node}
    for name, fn in research.items():
        g.add_node(name, fn)
    g.add_node("brief", brief_node)
    g.add_node("transport", transport_node)
    g.add_node("hotels", hotels_node)
    g.add_node("budget", budget_node)
    g.add_node("itinerary", itinerary_node)
    g.add_node("budget_check", budget_check)
    g.add_node("approval", approval, destinations=("book", "budget", "itinerary", END))
    g.add_node("book", book)
    g.add_node("replan", replan_node)
    g.add_node("replan_review", replan_review)

    g.add_conditional_edges(START, route_start, {"parse": "parse", "replan": "replan"})
    g.add_edge("parse", "geocode")
    for name in research:
        g.add_edge("geocode", name)
    g.add_edge(list(research), "brief")            # waits for all research tools
    g.add_edge("brief", "transport")
    g.add_edge("brief", "hotels")
    g.add_edge(["transport", "hotels"], "budget")  # waits for both agents
    g.add_edge("budget", "itinerary")
    g.add_edge("itinerary", "budget_check")
    g.add_conditional_edges("budget_check", after_check, {"itinerary": "itinerary", "approval": "approval"})
    g.add_edge("book", END)
    g.add_edge("replan", "replan_review")
    g.add_edge("replan_review", END)
    return g.compile(checkpointer=checkpointer)

