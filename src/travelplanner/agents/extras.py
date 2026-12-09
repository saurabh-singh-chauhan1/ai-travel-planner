"""Extras agent: weather-aware packing list, a local phrase guide and a shareable trip write-up (one LLM call)."""

from __future__ import annotations

from ..llm import LLM
from ..schemas import DestinationBrief, Itinerary, TripExtras, TripRequest, WeatherDay
from ..tools.weather import weather_line

SYSTEM = """You prepare a traveller for their trip.
- packing_list: 12-20 items specific to THIS trip (weather, activities, local customs, documents); each with a
  short reason. Skip obvious basics like 'clothes'.
- phrases: 10-12 genuinely useful phrases in the main local language (greeting, thanks, how much, too expensive,
  where is, vegetarian / dietary needs if relevant, help, bill please). If the local language is English, give
  local slang or etiquette phrases instead.
- write_up: friendly 120-180 word summary of the plan to share with travel companions."""


def make_extras(llm: LLM, req: TripRequest, brief: DestinationBrief, itin: Itinerary,
                weather: list[WeatherDay]) -> TripExtras:
    highlights = "; ".join(f"Day {d.day}: {d.theme}" for d in itin.days)
    prompt = f"""TRIP: {req.destination}, {req.start_date} to {req.end_date}, {req.travellers} traveller(s), from {req.origin}
NATIONALITY: {req.nationality} | NOTES: {req.notes or "-"}
LOCAL LANGUAGE: {brief.local_language}
ENTRY: {brief.visa_and_entry or "domestic trip"}
WEATHER:
{chr(10).join(weather_line(w) for w in weather) or "(unavailable)"}
PLAN: {itin.title}. {highlights}"""
    return llm.structured(system=SYSTEM, prompt=prompt, schema=TripExtras, effort="medium", max_tokens=5000)
