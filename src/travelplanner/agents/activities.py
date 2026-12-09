"""Activities agent: writes the day-by-day itinerary.

Grounded in: the weather for each day, real attractions with coordinates (Wikipedia), guide excerpts and your
past trips/preferences (RAG), the arrival/departure times implied by the chosen transport, and the activities
allowance from the Budget agent. Revisions get the previous plan plus feedback (from the budget check or you).
"""

from __future__ import annotations

from datetime import timedelta

from ..llm import LLM
from ..rag import Retriever
from ..schemas import (BudgetBreakdown, DestinationBrief, FlightOption, HotelOption, Itinerary, Place, TripRequest,
                       WeatherDay)
from ..tools.weather import weather_line

SYSTEM = """You are an expert travel planner writing a realistic day-by-day itinerary.
Rules:
- One DayPlan per date from the start date to the end date inclusive. Day 1 starts after arrival; the last day
  ends with leaving for the journey home - keep both light.
- Items per full day: relaxed 3-4, balanced 4-6, packed 6-8 (meals count). Group nearby places to limit travel.
- Prefer places from the ATTRACTIONS list (copy names exactly) and the GUIDE. Never invent places.
- Weather: put outdoor sights on dry days; on rainy or very hot days plan indoor items (indoor=true) or early starts.
- est_cost = tickets / tours / experiences for the WHOLE group in the trip currency. Meals, hotel and local
  transport are budgeted separately: use 0 for ordinary meals and transit. Keep the sum within the allowance.
- Respect the traveller's interests, notes, diet and past-trip feedback.
- sources: ids of guide chunks you used (G.., P.., N..)."""


def _attractions(places: list[Place], n: int = 30) -> str:
    return "\n".join(f"- {p.name} ({p.distance_km} km from centre){': ' + p.description if p.description else ''}"
                     for p in places[:n]) or "(none found - use the guide)"


def _plan_text(itin: Itinerary) -> str:
    lines = []
    for d in itin.days:
        lines.append(f"Day {d.day} {d.date} - {d.theme}")
        lines += [f"  {a.time} {a.title} @ {a.place} [{a.category}, {'indoor' if a.indoor else 'outdoor'}, "
                  f"cost {a.est_cost:g}]" for a in d.items]
    return "\n".join(lines)


def build_itinerary(llm: LLM, req: TripRequest, brief: DestinationBrief, weather: list[WeatherDay],
                    places: list[Place], retriever: Retriever | None, budget: BudgetBreakdown,
                    transport: FlightOption, hotel: HotelOption, feedback: str = "",
                    previous: Itinerary | None = None) -> Itinerary:
    queries = [f"see {' '.join(req.interests)}", "do activities", "eat food local dishes", "your preferences past trip",
               "nightlife drink", "get around"]
    context = retriever.context(queries, k_each=3, max_chunks=14) if retriever else "(no guide available)"
    by_date = {w.date: weather_line(w) for w in weather}
    dates = [req.start_date + timedelta(days=i) for i in range(req.days)]
    weather_txt = "\n".join(by_date.get(d, f"{d.isoformat()}: unknown") for d in dates)
    leg = (f"{transport.carrier} {transport.origin_code}->{transport.dest_code}, about {transport.duration_hours} h "
           f"each way ({'ground' if transport.mode == 'ground' else 'flight'})")
    prompt = f"""TRIP: {req.origin} -> {req.destination}, {req.start_date} to {req.end_date} ({req.days} days)
TRAVELLERS: {req.travellers} | PACE: {req.pace} | INTERESTS: {", ".join(req.interests) or "general"}
NOTES: {req.notes or "-"}
TRANSPORT: {leg}
HOTEL: {hotel.name} ({hotel.tier}) in {hotel.area or req.destination}
CURRENCY: {req.currency} | ACTIVITIES ALLOWANCE: {budget.activities_allowance:,.0f} total for the group
DESTINATION BRIEF: {brief.summary} Getting around: {brief.getting_around} Season: {brief.seasonal_notes}

WEATHER BY DAY:
{weather_txt}

ATTRACTIONS (real places near the centre):
{_attractions(places)}

GUIDE:
{context}"""
    if previous is not None:
        prompt += f"\n\nPREVIOUS PLAN (revise it, keep what works):\n{_plan_text(previous)}"
    if feedback:
        prompt += f"\n\nREVISION REQUIRED:\n{feedback}"
    itin = llm.structured(system=SYSTEM, prompt=prompt, schema=Itinerary, effort="high", max_tokens=12000)
    return _normalise(itin, req)


def _normalise(itin: Itinerary, req: TripRequest) -> Itinerary:
    """Number days 1..N, give each the right date and sort items by time."""
    days = sorted(itin.days, key=lambda d: d.day)[:req.days]
    for i, d in enumerate(days):
        d.day = i + 1
        d.date = (req.start_date + timedelta(days=i)).isoformat()
        d.items.sort(key=lambda a: a.time)
        for a in d.items:
            a.est_cost = max(0.0, float(a.est_cost))
    itin.days = days
    return itin
