"""Re-planner agent: adjusts an approved itinerary when something changes.

- weather_risks(): compares the plan with the latest forecast and flags rainy days full of outdoor items,
  so you can re-plan before it happens.
- replan(): takes an event ("flight delayed 5 hours", "rain on day 3", "museum closed", "I'm tired, slow down")
  and rewrites only the affected days. The result is a *proposal*; you accept or reject it.
"""

from __future__ import annotations

from ..llm import LLM
from ..schemas import BudgetBreakdown, Itinerary, Place, ReplanResult, TripRequest, WeatherDay
from ..tools.weather import weather_line
from .activities import _attractions, _plan_text

SYSTEM = """You are a travel re-planner. Something changed during a trip. Rewrite ONLY the days that must change
to handle the event, and return those days complete (all items).
Rules:
- Keep unaffected days exactly as they are; do not list them.
- Delays: shorten the arrival day, move missed must-see items to later days if they fit.
- Bad weather: swap outdoor items to drier days or replace them with indoor ones (indoor=true).
- A closure: replace that place with a similar one nearby from the ATTRACTIONS list.
- Keep the total paid activities within the allowance. est_cost is for the whole group, in the trip currency.
- summary_of_changes: 1-3 plain sentences the traveller can read quickly."""


def weather_risks(itin: Itinerary, weather: list[WeatherDay]) -> list[str]:
    by_date = {w.date.isoformat(): w for w in weather}
    risks = []
    for d in itin.days:
        w = by_date.get(d.date)
        outdoor = [a.title for a in d.items if not a.indoor and a.category not in ("transit", "rest", "food")]
        if w and w.wet and len(outdoor) >= 2:
            risks.append(f"Day {d.day} ({d.date}): {weather_line(w)} - {len(outdoor)} outdoor items planned "
                         f"({', '.join(outdoor[:3])}).")
        elif w and w.tmax is not None and w.tmax >= 38 and len(outdoor) >= 3:
            risks.append(f"Day {d.day} ({d.date}): very hot ({w.tmax:.0f}°C) with {len(outdoor)} outdoor items.")
    return risks


def replan(llm: LLM, req: TripRequest, itin: Itinerary, event: str, weather: list[WeatherDay],
           places: list[Place], budget: BudgetBreakdown) -> ReplanResult:
    prompt = f"""EVENT: {event}

TRIP: {req.origin} -> {req.destination}, {req.start_date} to {req.end_date}, {req.travellers} traveller(s), pace {req.pace}
INTERESTS: {", ".join(req.interests) or "general"} | NOTES: {req.notes or "-"}
CURRENCY: {req.currency} | ACTIVITIES ALLOWANCE: {budget.activities_allowance:,.0f}

CURRENT PLAN:
{_plan_text(itin)}

LATEST WEATHER:
{chr(10).join(weather_line(w) for w in weather) or "(unavailable)"}

ATTRACTIONS:
{_attractions(places, 25)}"""
    return llm.structured(system=SYSTEM, prompt=prompt, schema=ReplanResult, effort="high", max_tokens=8000)


def apply(itin: Itinerary, result: ReplanResult) -> Itinerary:
    """Merge the re-planned days into the itinerary (matched by day number)."""
    new_days = {d.day: d for d in result.days}
    days = []
    for d in itin.days:
        nd = new_days.get(d.day)
        if nd is not None:
            nd = nd.model_copy(update={"date": d.date})
            nd.items.sort(key=lambda a: a.time)
        days.append(nd or d)
    return itin.model_copy(update={"days": days})
