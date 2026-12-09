"""Command line: plan, approve, re-plan and export trips.

    uv run travelplanner plan "4 days in Panaji from Delhi for 2 in mid-January, 70k INR, beaches and food"
    uv run travelplanner approve trip-1a2b3c4d
    uv run travelplanner replan trip-1a2b3c4d "flight delayed 6 hours"
"""

from __future__ import annotations

import logging
import sys
from datetime import date
from typing import Optional

import typer

from .config import settings
from .exporters import money
from .llm import LLMError, UsageTracker
from .schemas import TripRequest
from .service import TravelPlanner, TripView

app = typer.Typer(add_completion=False, no_args_is_help=True,
                  help="AI Travel Planner & Booker: plans within budget, asks before booking, re-plans when things change.")


def _tp() -> TravelPlanner:
    return TravelPlanner()


def _fail(msg: str) -> None:
    typer.secho(msg, fg="red", err=True)
    raise typer.Exit(1)


def _progress(tp: TravelPlanner, trip_id: str, graph_input) -> TripView:
    try:
        for node, lines in tp.stream(trip_id, graph_input):
            for line in lines:
                typer.secho(f"  • {line}", dim=True)
    except (LLMError, ValueError) as e:
        _fail(str(e))
    return tp.view(trip_id)


def _summary(v: TripView) -> None:
    req, b, itin = v.request, v.budget, v.itinerary
    cur = req.currency if req else "INR"
    typer.echo("")
    if itin:
        typer.secho(itin.title, bold=True)
        typer.echo(itin.overview)
    t, h = v.chosen_transport, v.chosen_hotel
    if t:
        typer.echo(f"\nTransport: {t.carrier} {t.origin_code} → {t.dest_code} ({t.label}), ~{t.duration_hours} h, "
                   f"{money(t.price, cur)} [{t.price_source}]  id={t.id}")
    if h:
        typer.echo(f"Hotel:     {h.name} ({h.tier}, {h.area}) {money(h.price_per_night, cur)}/night, "
                   f"{money(h.total, cur)} total [{h.price_source}]  id={h.id}")
    if b:
        colour = "green" if b.within_budget else "red"
        typer.secho(f"Budget:    {money(b.total, cur)} planned + {money(b.buffer, cur)} contingency "
                    f"of {money(b.budget, cur)}  ({'fits' if b.within_budget else 'OVER BUDGET'})", fg=colour)
        for n in b.notes:
            typer.echo(f"           - {n}")
    if itin:
        for d in itin.days:
            typer.secho(f"\nDay {d.day} · {d.date} · {d.theme}", bold=True)
            typer.secho(f"  {d.weather_note}", dim=True)
            for a in d.items:
                cost = f"  ({money(a.est_cost, cur)})" if a.est_cost else ""
                typer.echo(f"  {a.time}  {a.title} @ {a.place}{cost}")
    for bk in v.bookings:
        typer.secho(f"\nBooked {bk.ref}: {bk.title} - {money(bk.price, bk.currency)} - {bk.status}", fg="green")
        for name, url in bk.checkout_links.items():
            typer.echo(f"    {name}: {url}")
    for w in v.warnings:
        typer.secho(f"! {w}", fg="yellow")
    typer.echo(f"\nTrip {v.trip_id} - status: {v.status}")


def _next_steps(v: TripView) -> None:
    if v.status == "awaiting approval":
        typer.echo("Other options:")
        for t in v.transport:
            typer.echo(f"  {t.id:<12} {t.carrier} ({t.label}) {money(t.price, v.request.currency)}")
        for h in v.hotels:
            typer.echo(f"  {h.id:<12} {h.name} ({h.tier}) {money(h.total, v.request.currency)}")
        typer.secho(f"\nNothing is booked yet. Next:\n"
                    f"  travelplanner approve {v.trip_id}\n"
                    f"  travelplanner change {v.trip_id} --flight <id> --hotel <id>\n"
                    f"  travelplanner revise {v.trip_id} \"more beaches, fewer museums\"\n"
                    f"  travelplanner cancel {v.trip_id}", fg="cyan")
    elif v.status == "re-plan proposed":
        summary, days, _ = v.proposal
        typer.secho(f"\nProposed change (days {days}): {summary}", fg="cyan")
        typer.echo(f"  travelplanner accept {v.trip_id}   |   travelplanner reject {v.trip_id}")


@app.command()
def plan(
    query: Optional[str] = typer.Argument(None, help="Describe the trip in words"),
    origin: Optional[str] = typer.Option(None, "--from"),
    destination: Optional[str] = typer.Option(None, "--to"),
    start: Optional[str] = typer.Option(None, help="YYYY-MM-DD"),
    end: Optional[str] = typer.Option(None, help="YYYY-MM-DD"),
    travellers: int = typer.Option(1),
    budget: Optional[float] = typer.Option(None, help="Total for the group"),
    currency: Optional[str] = typer.Option(None),
    interests: str = typer.Option("", help="Comma separated"),
    pace: str = typer.Option("balanced", help="relaxed | balanced | packed"),
    hotel: str = typer.Option("any", help="budget | mid | upscale | any"),
):
    """Plan a trip (stops before booking and waits for your approval)."""
    tp = _tp()
    request = None
    if not query:
        if not (origin and destination and start and end and budget):
            _fail("Give a description, or all of --from --to --start --end --budget.")
        prefs = tp.memory.get_prefs()
        try:
            request = TripRequest(origin=origin, destination=destination, start_date=date.fromisoformat(start),
                                  end_date=date.fromisoformat(end), travellers=travellers, budget=budget,
                                  currency=currency or prefs["currency"],
                                  interests=[i.strip() for i in interests.split(",") if i.strip()] or prefs["interests"],
                                  pace=pace, hotel_style=hotel, nationality=prefs["nationality"],
                                  notes=f"diet: {prefs['diet']}" if prefs["diet"] else "")
        except ValueError as e:
            _fail(str(e))
    trip_id = tp.new_trip_id()
    typer.secho(f"Planning {trip_id} ...", bold=True)
    try:
        inp = tp.start_input(trip_id, request, query)
    except ValueError as e:
        _fail(str(e))
    v = _progress(tp, trip_id, inp)
    _summary(v)
    _next_steps(v)


def _decide(fn, trip_id: str, *args, **kwargs) -> None:
    tp = _tp()
    try:
        tp.view(trip_id)
    except KeyError as e:
        _fail(str(e))
    try:
        v = fn(tp)(trip_id, *args, **kwargs)
    except (LLMError, ValueError) as e:
        _fail(str(e))
    _summary(v)
    _next_steps(v)


@app.command()
def approve(trip_id: str):
    """Approve the plan and book (simulated hold + checkout links)."""
    _decide(lambda tp: tp.approve, trip_id)


@app.command()
def change(trip_id: str, flight: Optional[str] = typer.Option(None), hotel: Optional[str] = typer.Option(None)):
    """Switch transport and/or hotel by id; the itinerary is re-planned to match."""
    _decide(lambda tp: tp.change_options, trip_id, flight, hotel)


@app.command()
def revise(trip_id: str, feedback: str):
    """Ask for changes to the itinerary before approving."""
    _decide(lambda tp: tp.revise, trip_id, feedback)


@app.command()
def cancel(trip_id: str):
    """Cancel a plan that is waiting for approval."""
    _decide(lambda tp: tp.cancel, trip_id)


@app.command()
def replan(trip_id: str, event: str):
    """Something changed (delay, rain, closure...): propose a revised plan for an approved trip."""
    _decide(lambda tp: tp.replan, trip_id, event)


@app.command()
def accept(trip_id: str):
    """Accept the proposed re-plan."""
    _decide(lambda tp: tp.decide_replan, trip_id, True)


@app.command()
def reject(trip_id: str):
    """Keep the original plan."""
    _decide(lambda tp: tp.decide_replan, trip_id, False)


@app.command()
def risks(trip_id: str):
    """Check the latest forecast against the plan (rainy or very hot days with outdoor plans)."""
    tp = _tp()
    found = tp.weather_risks(trip_id)
    for r in found:
        typer.secho(f"! {r}", fg="yellow")
    if found:
        typer.echo(f'Re-plan with: travelplanner replan {trip_id} "rain on day N - move outdoor items"')
    else:
        typer.secho("No weather risks found.", fg="green")


@app.command()
def show(trip_id: str, markdown: bool = typer.Option(False, "--md", help="Print as Markdown")):
    """Show a trip."""
    tp = _tp()
    try:
        v = tp.view(trip_id)
    except KeyError as e:
        _fail(str(e))
    if markdown and v.itinerary:
        typer.echo(tp.markdown(trip_id))
    else:
        _summary(v)
        _next_steps(v)


@app.command()
def extras(trip_id: str):
    """Packing list, local phrases and a shareable write-up."""
    tp = _tp()
    try:
        ex = tp.extras(trip_id) or tp.make_extras(trip_id)
    except (LLMError, ValueError, KeyError) as e:
        _fail(str(e))
    typer.secho("Packing list", bold=True)
    for p in ex.packing_list:
        typer.echo(f"  [ ] {p.item} - {p.why}")
    typer.secho(f"\nPhrases ({ex.phrase_language})", bold=True)
    for p in ex.phrases:
        typer.echo(f"  {p.english:<28} {p.local}  ({p.pronunciation})")
    typer.secho("\nShare with your group", bold=True)
    typer.echo(ex.write_up)


@app.command()
def export(trip_id: str):
    """Write the itinerary as Markdown and a calendar (.ics) file."""
    tp = _tp()
    out = settings.outputs_dir / trip_id
    out.mkdir(parents=True, exist_ok=True)
    (out / "itinerary.md").write_text(tp.markdown(trip_id), encoding="utf-8")
    (out / "itinerary.ics").write_text(tp.ics(trip_id), encoding="utf-8")
    typer.secho(f"Saved {out / 'itinerary.md'} and {out / 'itinerary.ics'}", fg="green")


@app.command()
def trips():
    """List your trips."""
    rows = _tp().trips()
    if not rows:
        typer.echo("No trips yet.")
    for t in rows:
        rating = f" ★{t['rating']}" if t["rating"] else ""
        typer.echo(f"{t['trip_id']}  {t['status']:<18} {t['start_date']} → {t['end_date']}  {t['title']}{rating}")


@app.command()
def review(trip_id: str, rating: int = typer.Option(..., min=1, max=5), notes: str = typer.Option("")):
    """Rate a finished trip; future plans learn from your notes."""
    _tp().memory.review_trip(trip_id, rating, notes)
    typer.secho("Saved. Future trips will take this into account.", fg="green")


@app.command()
def prefs(
    home_city: Optional[str] = typer.Option(None), nationality: Optional[str] = typer.Option(None),
    currency: Optional[str] = typer.Option(None), interests: Optional[str] = typer.Option(None, help="Comma separated"),
    pace: Optional[str] = typer.Option(None), hotel_style: Optional[str] = typer.Option(None),
    diet: Optional[str] = typer.Option(None), notes: Optional[str] = typer.Option(None),
):
    """Show or set your travel preferences."""
    mem = _tp().memory
    updates = {k: v for k, v in dict(home_city=home_city, nationality=nationality, currency=currency, pace=pace,
                                     hotel_style=hotel_style, diet=diet, notes=notes).items() if v is not None}
    if interests is not None:
        updates["interests"] = [i.strip() for i in interests.split(",") if i.strip()]
    current = mem.set_prefs(**updates) if updates else mem.get_prefs()
    for k, v in current.items():
        typer.echo(f"{k:<12} {v}")


@app.command()
def usage():
    """AI calls made today (Gemini free-tier quotas reset at midnight Pacific time)."""
    today = UsageTracker(settings.usage_path).get_today()
    if not today:
        typer.echo("No AI calls today.")
    for model, n in sorted(today.items()):
        typer.echo(f"{n:>4}  {model}")


@app.command()
def serve(host: str = "127.0.0.1", port: int = 8000):
    """Run the REST API (FastAPI) - docs at /docs."""
    import uvicorn

    uvicorn.run("travelplanner.api:app", host=host, port=port)


def main() -> None:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # ₹, →, ° on Windows consoles
    app()


if __name__ == "__main__":
    main()
