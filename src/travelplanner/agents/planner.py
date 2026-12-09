"""Planner agent: turns a request into a TripRequest and researches the destination.

- parse_request: free text ("4 days in Goa from Delhi under 40k for 2, beaches and food") -> TripRequest
- destination_brief: RAG over guides + your past trips -> costs per tier, areas to stay, entry rules, tips
"""

from __future__ import annotations

from datetime import date, timedelta

from ..llm import LLM
from ..rag import Retriever
from ..schemas import DestinationBrief, GeoPoint, ParsedRequest, TripRequest, WeatherDay
from ..tools.weather import weather_line

PARSE_SYSTEM = """You turn a traveller's request into structured fields.
Rules:
- Resolve relative dates ("next Friday", "for 4 days", "in mid-January") against TODAY. If only a length is given,
  end_date = start_date + nights. If no dates at all, leave both ''.
- budget is the TOTAL for the whole group. "40k" = 40000. "1.5 lakh" = 150000. If none is stated, use 0.
- Use the saved preferences only for fields the request does not mention.
- Do not invent interests that are not in the request or preferences."""

BRIEF_SYSTEM = """You are a travel researcher. Using the GUIDE excerpts (cite their ids) and your general knowledge,
write a short destination brief for planning a trip on the given dates.
Rules:
- costs_usd: realistic current prices in USD for this destination. hotel_per_night = one double room.
  food / local transport / activities are per person per day. budget = hostels, street food, buses;
  mid = 3-star, sit-down restaurants, cabs sometimes; upscale = 4-5 star, fine dining, private drivers.
- visa_and_entry: entry requirements for the traveller's NATIONALITY, from the guide when it covers them.
  Always end with "Check the official government source before you travel." Use '' for a domestic trip.
- best_areas_to_stay: places within or next to the destination, best first, matched to the traveller's interests.
- Be concrete and brief. Do not invent facts that are not in the guide or widely known."""


def parse_request(llm: LLM, text: str, prefs: dict, today: date | None = None) -> TripRequest:
    today = today or date.today()
    pref_lines = "\n".join(f"- {k}: {v}" for k, v in prefs.items() if v not in ("", [], None))
    p = llm.structured(
        system=PARSE_SYSTEM, schema=ParsedRequest, effort="low", max_tokens=2000,
        prompt=f"TODAY: {today.isoformat()} ({today:%A})\n\nSAVED PREFERENCES:\n{pref_lines or '(none)'}\n\n"
               f"REQUEST:\n{text}")
    start = _date(p.start_date) or today + timedelta(days=14)
    end = _date(p.end_date) or start + timedelta(days=3)
    if end <= start:
        end = start + timedelta(days=3)
    missing = [name for name, val in (("origin", p.origin), ("destination", p.destination)) if not val.strip()]
    if not p.origin.strip() and prefs.get("home_city"):
        missing.remove("origin")
    if missing:
        raise ValueError(f"Please say your {' and '.join(missing)} (e.g. 'from Delhi to Goa').")
    if p.budget <= 0:
        raise ValueError("Please include a total budget (e.g. 'under 40k INR').")
    return TripRequest(
        origin=p.origin.strip() or prefs["home_city"], destination=p.destination.strip(), start_date=start,
        end_date=end, travellers=max(1, min(p.travellers or 1, 12)), budget=p.budget,
        currency=(p.currency or prefs.get("currency") or "INR"), interests=p.interests or prefs.get("interests", []),
        pace=p.pace, hotel_style=p.hotel_style, nationality=prefs.get("nationality") or "Indian",
        notes="; ".join(x for x in (p.notes, prefs.get("diet") and f"diet: {prefs['diet']}") if x))


def _date(s: str) -> date | None:
    try:
        return date.fromisoformat(s.strip()) if s and s.strip() else None
    except ValueError:
        return None


def destination_brief(llm: LLM, req: TripRequest, dest: GeoPoint, origin: GeoPoint, retriever: Retriever | None,
                      weather: list[WeatherDay]) -> DestinationBrief:
    domestic = bool(dest.country_code) and dest.country_code == origin.country_code
    queries = [f"{dest.name} sleep hotel price budget", "eat restaurant price", "get around transport taxi bus",
               "stay safe scams", "see do " + " ".join(req.interests), "when to go climate season festival"]
    if not domestic:
        queries.insert(0, f"visa entry requirements passport {req.nationality}")
    context = retriever.context(queries, k_each=2, max_chunks=12) if retriever else "(no guide available)"
    weather_txt = "\n".join(weather_line(w) for w in weather) or "(unavailable)"
    prompt = f"""DESTINATION: {dest.display_name} ({dest.kind or 'place'})
DATES: {req.start_date} to {req.end_date} ({req.nights} nights), {req.travellers} traveller(s)
NATIONALITY: {req.nationality} | DOMESTIC TRIP: {"yes" if domestic else "no"} (from {origin.display_name})
INTERESTS: {", ".join(req.interests) or "general sightseeing"}
WEATHER:
{weather_txt}

GUIDE:
{context}"""
    return llm.structured(system=BRIEF_SYSTEM, prompt=prompt, schema=DestinationBrief, effort="medium", max_tokens=4000)
