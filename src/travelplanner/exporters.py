"""Turn a trip into shareable files: Markdown itinerary, calendar (.ics) and map points."""

from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone

from .schemas import (Booking, BudgetBreakdown, DestinationBrief, FlightOption, GuideChunk, HotelOption, Itinerary,
                      Place, TripRequest)
from .tools.places import maps_link


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", s.lower()).strip()


def match_place(name: str, places: list[Place]) -> Place | None:
    n = _norm(name)
    if not n:
        return None
    for p in places:
        if _norm(p.name) == n:
            return p
    for p in places:
        pn = _norm(p.name)
        if len(pn) > 4 and (pn in n or n in pn):
            return p
    return None


def map_points(itin: Itinerary, places: list[Place], hotel: HotelOption | None = None) -> list[dict]:
    """Itinerary items that match a known place with coordinates (for st.map / pydeck)."""
    pts = []
    if hotel and hotel.lat is not None:
        pts.append({"name": hotel.name, "lat": hotel.lat, "lon": hotel.lon, "day": 0, "kind": "hotel"})
    for d in itin.days:
        for a in d.items:
            p = match_place(a.place, places) or match_place(a.title, places)
            if p:
                pts.append({"name": p.name, "lat": p.lat, "lon": p.lon, "day": d.day, "kind": a.category})
    return pts


def money(amount: float, currency: str) -> str:
    sym = {"INR": "₹", "USD": "$", "EUR": "€", "GBP": "£", "JPY": "¥"}.get(currency.upper())
    return f"{sym}{amount:,.0f}" if sym else f"{currency.upper()} {amount:,.0f}"


def itinerary_markdown(req: TripRequest, itin: Itinerary, brief: DestinationBrief | None = None,
                       budget: BudgetBreakdown | None = None, transport: FlightOption | None = None,
                       hotel: HotelOption | None = None, bookings: list[Booking] | None = None,
                       chunks: list[GuideChunk] | None = None) -> str:
    cur = req.currency
    out = [f"# {itin.title}", "",
           f"**{req.origin} → {req.destination}** · {req.start_date:%d %b} - {req.end_date:%d %b %Y} · "
           f"{req.travellers} traveller(s) · budget {money(req.budget, cur)}", "", itin.overview, ""]
    if transport or hotel:
        out.append("## Getting there & staying")
        if transport:
            out.append(f"- **Transport:** {transport.carrier} {transport.origin_code} → {transport.dest_code}, "
                       f"~{transport.duration_hours} h, {money(transport.price, cur)} ({transport.price_source})")
        if hotel:
            out.append(f"- **Hotel:** {hotel.name} ({hotel.tier}, {hotel.area}) - {money(hotel.price_per_night, cur)}"
                       f"/night, {money(hotel.total, cur)} total ({hotel.price_source})")
        out.append("")
    if bookings:
        out.append("## Bookings")
        out += [f"- `{b.ref}` {b.title} - {money(b.price, b.currency)} - {b.status}" for b in bookings]
        out.append("")
    if budget:
        out += ["## Budget", "| Item | Amount |", "|---|---:|",
                f"| Transport | {money(budget.transport, cur)} |", f"| Hotel | {money(budget.lodging, cur)} |",
                f"| Food | {money(budget.food, cur)} |", f"| Local transport | {money(budget.local_transport, cur)} |",
                f"| Activities (planned) | {money(budget.activities_planned, cur)} |",
                f"| **Total** | **{money(budget.total, cur)}** |", f"| Contingency kept aside | {money(budget.buffer, cur)} |",
                ""]
    for d in itin.days:
        out += [f"## Day {d.day} · {d.date} · {d.theme}", f"_{d.weather_note}_", ""]
        for a in d.items:
            cost = f" · {money(a.est_cost, cur)}" if a.est_cost else ""
            out.append(f"- **{a.time}** {a.title} - [{a.place}]({maps_link(a.place, req.destination)}){cost}  \n"
                       f"  {a.description}")
        out.append("")
    if brief:
        out += ["## Good to know", f"- **Getting around:** {brief.getting_around}",
                f"- **Season:** {brief.seasonal_notes}"]
        if brief.visa_and_entry:
            out.append(f"- **Entry / visa:** {brief.visa_and_entry}")
        out += [f"- {t}" for t in brief.safety_tips]
        out.append("")
    if itin.tips:
        out += ["## Tips"] + [f"- {t}" for t in itin.tips] + [""]
    if chunks:
        cited = {s for s in itin.sources + (brief.sources if brief else [])}
        used = [c for c in chunks if c.id in cited]
        if used:
            out += ["## Sources"] + [f"- [{c.id}] {c.source}" + (f" - {c.url}" if c.url else "") for c in used]
            out.append("\nTravel guide text from Wikivoyage/Wikipedia (CC BY-SA). Map data © OpenStreetMap contributors.")
    return "\n".join(out).strip() + "\n"


def _ics_escape(s: str) -> str:
    return s.replace("\\", "\\\\").replace(";", "\\;").replace(",", "\\,").replace("\n", "\\n")


def itinerary_ics(req: TripRequest, itin: Itinerary, trip_id: str) -> str:
    """One calendar event per itinerary item, in local ("floating") time - right wherever you are."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    lines = ["BEGIN:VCALENDAR", "VERSION:2.0", "PRODID:-//travelplanner//EN", "CALSCALE:GREGORIAN",
             f"X-WR-CALNAME:{_ics_escape(itin.title)}"]
    for d in itin.days:
        items = d.items
        for i, a in enumerate(items):
            try:
                start = datetime.fromisoformat(f"{d.date}T{a.time.strip()[:5]}")
            except ValueError:
                continue
            end = start + timedelta(minutes=90)
            if i + 1 < len(items):
                try:
                    nxt = datetime.fromisoformat(f"{d.date}T{items[i + 1].time.strip()[:5]}")
                    if nxt > start:
                        end = nxt
                except ValueError:
                    pass
            lines += ["BEGIN:VEVENT", f"UID:{trip_id}-{d.day}-{i}@travelplanner", f"DTSTAMP:{stamp}",
                      f"DTSTART:{start:%Y%m%dT%H%M%S}", f"DTEND:{end:%Y%m%dT%H%M%S}",
                      f"SUMMARY:{_ics_escape(a.title)}", f"LOCATION:{_ics_escape(a.place + ', ' + req.destination)}",
                      f"DESCRIPTION:{_ics_escape(a.description)}", "END:VEVENT"]
    lines.append("END:VCALENDAR")
    return "\r\n".join(lines) + "\r\n"
