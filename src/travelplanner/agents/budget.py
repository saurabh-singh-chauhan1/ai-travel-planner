"""Budget agent: plain arithmetic, no LLM.

allocate(): tries every transport x hotel combination, keeps those that fit the budget (with a 5% contingency),
and picks the most comfortable one that matches your hotel style. What is left becomes the activities allowance
the itinerary must stay within.

check(): after the itinerary is written, compares its planned spend with the allowance. If it is over, it
returns feedback that sends the itinerary back for a cheaper revision (the re-planning loop).
"""

from __future__ import annotations

from ..schemas import TIERS, BudgetBreakdown, CostTiers, FlightOption, HotelOption, Itinerary, TripRequest
from ..tools.currency import Rates

CONTINGENCY = 0.05
_FLIGHT_COMFORT = {"fastest": 1.0, "balanced": 0.8, "ground": 0.5, "option": 0.4, "cheapest": 0.0}


def _daily(costs: CostTiers, tier: str, req: TripRequest, rates: Rates) -> tuple[float, float, float]:
    c = getattr(costs, tier)
    per = req.travellers * req.days
    conv = lambda usd: rates.convert(usd * per, "USD", req.currency)  # noqa: E731
    return conv(c.food_per_day), conv(c.local_transport_per_day), conv(c.activities_per_day)


def _comfort(req: TripRequest, f: FlightOption, h: HotelOption) -> float:
    rank = TIERS.index(h.tier)
    if req.hotel_style == "any":
        hotel = rank * 1.0
    else:
        hotel = 3.0 - 1.5 * abs(rank - TIERS.index(req.hotel_style))
    return hotel + _FLIGHT_COMFORT.get(f.label, 0.3) + (0.2 if h.rating and h.rating >= 4.3 else 0)


def breakdown(req: TripRequest, f: FlightOption, h: HotelOption, costs: CostTiers, rates: Rates,
              notes: list[str] | None = None) -> BudgetBreakdown:
    food, local, act_nominal = _daily(costs, h.tier, req, rates)
    buffer = round(req.budget * CONTINGENCY, -1)
    fixed = f.price + h.total + food + local
    left = req.budget - buffer - fixed
    # Allowance: what a typical traveller at this tier spends, up to 2x that if the budget has room.
    allowance = max(0.0, min(left, act_nominal * 2)) if left > 0 else 0.0
    total = fixed + allowance
    notes = list(notes or [])
    if left < 0:
        notes.append(f"Over budget by {req.currency} {-(left):,.0f} before any paid activities.")
    elif left > act_nominal * 2:
        notes.append(f"{req.currency} {left - act_nominal * 2:,.0f} of the budget is unallocated - room to upgrade.")
    return BudgetBreakdown(
        currency=req.currency, budget=req.budget, flight_id=f.id, hotel_id=h.id, transport=round(f.price, 2),
        lodging=round(h.total, 2), food=round(food, -1), local_transport=round(local, -1),
        activities_allowance=round(allowance, -1), buffer=buffer, total=round(total, -1),
        within_budget=total + buffer <= req.budget + 1, notes=notes)


def allocate(req: TripRequest, flights: list[FlightOption], hotels: list[HotelOption], costs: CostTiers,
             rates: Rates, flight_id: str | None = None, hotel_id: str | None = None) -> BudgetBreakdown:
    if not flights or not hotels:
        raise ValueError("Budget agent needs at least one transport and one hotel option")
    fs = [f for f in flights if f.id == flight_id] or flights
    hs = [h for h in hotels if h.id == hotel_id] or hotels

    combos = []
    for f in fs:
        for h in hs:
            b = breakdown(req, f, h, costs, rates)
            # Must leave at least a little for activities to count as fitting.
            fits = b.within_budget and b.activities_allowance > 0
            # Money to actually do things matters as much as a nicer flight or room.
            act_nominal = _daily(costs, h.tier, req, rates)[2]
            fun = 1.5 * min(1.0, b.activities_allowance / act_nominal) if act_nominal else 0.0
            combos.append((fits, _comfort(req, f, h) + fun - b.total / req.budget * 0.5, b))
    fitting = [c for c in combos if c[0]]
    if fitting:
        best = max(fitting, key=lambda c: c[1])[2]
        if flight_id or hotel_id:
            best.notes.insert(0, "Using your chosen options.")
        return best

    cheapest = min(combos, key=lambda c: c[2].total)[2]
    shortfall = cheapest.total + cheapest.buffer - req.budget
    if flight_id or hotel_id:
        tips = [f"Your chosen options need about {req.currency} {shortfall:,.0f} more than the budget."]
    else:
        tips = [f"No combination fits the budget; the cheapest plan needs about {req.currency} {shortfall:,.0f} more."]
    if req.nights > 2:
        tips.append(f"Cutting one night saves roughly {req.currency} {cheapest.lodging / req.nights:,.0f} on the hotel.")
    tips.append("Travelling on off-peak dates or booking further ahead usually lowers fares.")
    cheapest.notes = tips + cheapest.notes
    return cheapest


def check(itin: Itinerary, b: BudgetBreakdown, tolerance: float = 0.10) -> tuple[BudgetBreakdown, str | None]:
    """Fill in the planned activity spend; return feedback for the itinerary agent if it overspends."""
    planned = itin.activities_cost
    total = b.transport + b.lodging + b.food + b.local_transport + planned
    updated = b.model_copy(update={"activities_planned": planned, "total": round(total, -1),
                                   "within_budget": total + b.buffer <= b.budget + 1})
    limit = b.activities_allowance * (1 + tolerance)
    if planned <= limit:
        return updated, None
    days = max(1, len(itin.days))
    feedback = (f"The paid activities cost {b.currency} {planned:,.0f}, but the allowance is "
                f"{b.currency} {b.activities_allowance:,.0f} (about {b.activities_allowance / days:,.0f} per day). "
                "Swap the most expensive paid items for free or cheaper ones so the total fits.")
    return updated, feedback
