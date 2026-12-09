"""
cd travel-planner
Streamlit UI:  uv run streamlit run app/streamlit_app.py"""

from __future__ import annotations

import html
from datetime import date, timedelta

import streamlit as st

from travelplanner.config import settings
from travelplanner.exporters import money
from travelplanner.tools.places import maps_link
from travelplanner.llm import LLMError, UsageTracker
from travelplanner.schemas import Itinerary, TripRequest
from travelplanner.service import TravelPlanner, TripView

st.set_page_config(page_title="AI Travel Planner", page_icon="✈️", layout="wide")

st.markdown("""
<style>
.block-container {padding-top: 4rem; max-width: 1200px;}
.card {border: 1px solid rgba(128,128,128,.25); border-radius: 12px; padding: .8rem 1rem; margin-bottom: .5rem;
       background: rgba(128,128,128,.04);}
.card .t {font-weight: 650;} .card .m {opacity: .7; font-size: .87rem;}
.price {float: right; font-weight: 700; font-size: 1.05rem;}
.badge {display: inline-block; padding: .1rem .6rem; border-radius: 999px; font-size: .78rem; font-weight: 600;
        margin-left: .4rem; vertical-align: middle;}
.b-await {background: #d97706; color: #fff;} .b-booked {background: #16a34a; color: #fff;}
.b-replan {background: #7c3aed; color: #fff;} .b-cancel {background: #6b7280; color: #fff;}
.chip {display: inline-block; padding: .08rem .5rem; margin: .1rem .25rem .1rem 0; border-radius: 999px;
       font-size: .75rem; border: 1px solid rgba(128,128,128,.35);}
.item {padding: .3rem 0; border-bottom: 1px dashed rgba(128,128,128,.2);}
.item:last-child {border-bottom: none;}
.time {font-variant-numeric: tabular-nums; font-weight: 650; display: inline-block; width: 3.4rem;}
.changed {border-left: 3px solid #7c3aed; padding-left: .6rem;}
</style>
""", unsafe_allow_html=True)

esc = html.escape


@st.cache_resource
def get_planner() -> TravelPlanner:
    return TravelPlanner()


tp = get_planner()
ss = st.session_state
ss.setdefault("trip_id", None)

# --------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown("### ✈️ AI Travel Planner")
    model = (f"Gemini (free tier): {settings.gemini_fast_model} + {settings.gemini_model}"
             if settings.provider == "gemini" else f"Claude: {settings.model}")
    st.caption(model)
    used = UsageTracker(settings.usage_path).get_today()
    if used:
        st.caption("AI calls today: " + ", ".join(f"{m} ×{n}" for m, n in used.items()))

    if st.button("➕ New trip", use_container_width=True):
        ss.trip_id = None
        st.rerun()

    trips = tp.trips()
    if trips:
        st.markdown("**Your trips**")
        for t in trips[:12]:
            label = f"{t['title'] or t['destination']} · {t['start_date']} · {t['status']}"
            if st.button(label, key=f"open-{t['trip_id']}", use_container_width=True):
                ss.trip_id = t["trip_id"]
                st.rerun()

    with st.expander("⚙️ Your preferences"):
        prefs = tp.memory.get_prefs()
        with st.form("prefs"):
            home = st.text_input("Home city", prefs["home_city"])
            nat = st.text_input("Nationality (for visa rules)", prefs["nationality"])
            cur = st.text_input("Currency", prefs["currency"])
            ints = st.text_input("Interests (comma separated)", ", ".join(prefs["interests"]))
            pace = st.selectbox("Pace", ["relaxed", "balanced", "packed"],
                                index=["relaxed", "balanced", "packed"].index(prefs["pace"]))
            style = st.selectbox("Hotel style", ["any", "budget", "mid", "upscale"],
                                 index=["any", "budget", "mid", "upscale"].index(prefs["hotel_style"]))
            diet = st.text_input("Diet", prefs["diet"], placeholder="e.g. vegetarian, no seafood")
            if st.form_submit_button("Save"):
                tp.memory.set_prefs(home_city=home.strip(), nationality=nat.strip() or "Indian",
                                    currency=cur.strip().upper() or "INR", pace=pace, hotel_style=style,
                                    interests=[i.strip() for i in ints.split(",") if i.strip()], diet=diet.strip())
                st.success("Saved - new plans will use these.")
    st.caption("Guides: Wikivoyage/Wikipedia (CC BY-SA) · Maps: © OpenStreetMap · Weather: Open-Meteo · "
               "Rates: ECB via Frankfurter")


# --------------------------------------------------------------------------- running the graph with progress
def run(label: str, fn) -> TripView | None:
    """fn(tp) -> (trip_id, graph_input) or a TripView. Shows each agent's log line as it finishes."""
    with st.status(label, expanded=True) as status:
        try:
            result = fn(tp)
            if isinstance(result, TripView):
                status.update(label="Done", state="complete", expanded=False)
                return result
            trip_id, graph_input = result
            for node, lines in tp.stream(trip_id, graph_input):
                for line in lines:
                    status.write(line)
            status.update(label="Done", state="complete", expanded=False)
            return tp.view(trip_id)
        except (LLMError, ValueError) as e:
            status.update(label="Stopped", state="error")
            st.error(str(e))
            return None


def resume(label: str, value: dict) -> None:
    from langgraph.types import Command

    v = run(label, lambda _tp: (ss.trip_id, Command(resume=value)))
    if v:
        st.rerun()


# --------------------------------------------------------------------------- new trip
def new_trip_form() -> None:
    st.title("Plan a trip")
    st.caption("Agents research the destination in parallel, fit flights + hotel + activities to your budget, "
               "and **ask you before booking anything**.")
    prefs = tp.memory.get_prefs()
    mode = st.radio("How", ["Describe it", "Fill a form"], horizontal=True, label_visibility="collapsed")
    if mode == "Describe it":
        q = st.text_area("Your trip", height=90, placeholder=(
            "e.g. 4 days in Panaji, Goa from Delhi for 2 people from 12 Dec, budget 60k INR. "
            "Beaches, Goan food and old Portuguese streets. Relaxed pace, vegetarian."))
        if st.button("Plan my trip", type="primary", disabled=not q.strip()):
            trip_id = tp.new_trip_id()
            v = run("Agents at work...", lambda _tp: (trip_id, _tp.start_input(trip_id, query=q)))
            if v:
                ss.trip_id = v.trip_id
                st.rerun()
        return

    with st.form("trip"):
        c1, c2 = st.columns(2)
        origin = c1.text_input("From", prefs["home_city"] or "Delhi")
        dest = c2.text_input("To", "Panaji, Goa")
        c1, c2, c3 = st.columns(3)
        start = c1.date_input("Start", date.today() + timedelta(days=14))
        end = c2.date_input("End", date.today() + timedelta(days=18))
        travellers = c3.number_input("Travellers", 1, 12, 2)
        c1, c2, c3, c4 = st.columns(4)
        budget = c1.number_input("Total budget", 1000.0, 1e8, 60000.0, step=5000.0)
        currency = c2.text_input("Currency", prefs["currency"])
        pace = c3.selectbox("Pace", ["balanced", "relaxed", "packed"])
        style = c4.selectbox("Hotel", ["any", "budget", "mid", "upscale"],
                             index=["any", "budget", "mid", "upscale"].index(prefs["hotel_style"]))
        interests = st.text_input("Interests", ", ".join(prefs["interests"]) or "beaches, food, history")
        notes = st.text_input("Anything else", f"diet: {prefs['diet']}" if prefs["diet"] else "")
        go = st.form_submit_button("Plan my trip", type="primary")
    if go:
        try:
            req = TripRequest(origin=origin, destination=dest, start_date=start, end_date=end, travellers=travellers,
                              budget=budget, currency=currency, pace=pace, hotel_style=style, notes=notes,
                              interests=[i.strip() for i in interests.split(",") if i.strip()],
                              nationality=prefs["nationality"])
        except ValueError as e:
            st.error(str(e))
            return
        trip_id = tp.new_trip_id()
        v = run("Agents at work...", lambda _tp: (trip_id, _tp.start_input(trip_id, request=req)))
        if v:
            ss.trip_id = v.trip_id
            st.rerun()


# --------------------------------------------------------------------------- trip view pieces
def badge(status: str) -> str:
    cls = {"awaiting approval": "b-await", "booked": "b-booked", "re-plan proposed": "b-replan"}.get(status, "b-cancel")
    return f'<span class="badge {cls}">{esc(status)}</span>'


def render_days(itin: Itinerary, cur: str, dest: str, changed: list[int] | None = None) -> None:
    for d in itin.days:
        cost = f" · {money(d.cost, cur)}" if d.cost else ""
        with st.expander(f"Day {d.day} · {date.fromisoformat(d.date):%a %d %b} · {d.theme}{cost}",
                         expanded=bool(changed and d.day in changed) or (not changed and d.day == 1)):
            st.caption(d.weather_note)
            rows = []
            for a in d.items:
                price = f" · <b>{money(a.est_cost, cur)}</b>" if a.est_cost else ""
                where = f'<a href="{maps_link(a.place, dest)}" target="_blank">{esc(a.place)}</a>'
                rows.append(f'<div class="item"><span class="time">{esc(a.time)}</span><b>{esc(a.title)}</b> '
                            f'<span class="chip">{a.category}</span><span class="chip">{"indoor" if a.indoor else "outdoor"}'
                            f'</span>{price}<br><span class="m">{where} - {esc(a.description)}</span></div>')
            cls = "changed" if changed and d.day in changed else ""
            st.markdown(f'<div class="{cls}">{"".join(rows)}</div>', unsafe_allow_html=True)


def links_md(links: dict[str, str]) -> str:
    return " · ".join(f"[{name}]({url})" for name, url in links.items())


def options_tab(v: TripView) -> None:
    req, b = v.request, v.budget
    cur = req.currency
    awaiting = v.status == "awaiting approval"
    st.markdown("#### Getting there")
    t_ids = [t.id for t in v.transport]
    for t in v.transport:
        chosen = "✅ " if b and t.id == b.flight_id else ""
        stops = "non-stop" if t.stops == 0 else f"{t.stops} stop(s)"
        st.markdown(f'<div class="card"><span class="price">{money(t.price, cur)}</span>'
                    f'<div class="t">{chosen}{esc(t.carrier)} · {t.origin_code} → {t.dest_code} '
                    f'<span class="chip">{t.label}</span><span class="chip">{t.price_source}</span></div>'
                    f'<div class="m">~{t.duration_hours} h each way · {stops if t.mode == "flight" else "by road/rail"}'
                    f' · {esc(t.details)}</div></div>', unsafe_allow_html=True)
        st.markdown(links_md(t.links))
    st.markdown("#### Where to stay")
    for h in v.hotels:
        chosen = "✅ " if b and h.id == b.hotel_id else ""
        rating = f" · ★ {h.rating}" if h.rating else ""
        st.markdown(f'<div class="card"><span class="price">{money(h.total, cur)}</span>'
                    f'<div class="t">{chosen}{esc(h.name)} <span class="chip">{h.tier}</span>'
                    f'<span class="chip">{h.price_source}</span></div>'
                    f'<div class="m">{esc(h.area)} · {money(h.price_per_night, cur)}/night × {req.nights} nights'
                    f' × {req.rooms} room(s){rating}</div></div>', unsafe_allow_html=True)
        st.markdown(links_md(h.links))

    if awaiting and b:
        st.markdown("#### Switch options")
        c1, c2 = st.columns(2)
        f_new = c1.selectbox("Transport", t_ids, index=t_ids.index(b.flight_id),
                             format_func=lambda i: next(f"{t.carrier} ({t.label}) {money(t.price, cur)}"
                                                        for t in v.transport if t.id == i))
        h_ids = [h.id for h in v.hotels]
        h_new = c2.selectbox("Hotel", h_ids, index=h_ids.index(b.hotel_id),
                             format_func=lambda i: next(f"{h.name} ({h.tier}) {money(h.total, cur)}"
                                                        for h in v.hotels if h.id == i))
        if (f_new, h_new) != (b.flight_id, b.hotel_id):
            if st.button("Re-plan with these options", type="primary"):
                resume("Re-planning with your choices...", {"action": "change", "flight_id": f_new, "hotel_id": h_new})


def budget_tab(v: TripView) -> None:
    b, cur = v.budget, v.request.currency
    if not b:
        return
    share = min(1.0, (b.total + b.buffer) / b.budget)
    st.progress(share, text=f"{money(b.total, cur)} planned + {money(b.buffer, cur)} contingency of "
                            f"{money(b.budget, cur)} ({'fits' if b.within_budget else 'over budget'})")
    rows = [("Transport", b.transport), ("Hotel", b.lodging), ("Food", b.food), ("Local transport", b.local_transport),
            ("Activities planned", b.activities_planned), ("Activities allowance", b.activities_allowance),
            ("Contingency (5%)", b.buffer)]
    st.table({"Item": [r[0] for r in rows], "Amount": [money(r[1], cur) for r in rows]})
    for n in b.notes:
        st.info(n)
    st.caption("Food, local transport and activity costs are estimates from the destination brief "
               f"(per person per day at the hotel's tier), converted at {'live ECB' if v.state.get('rates', {}).get('live') else 'approximate'} rates.")


def guide_tab(v: TripView) -> None:
    br = v.brief
    if br:
        st.markdown(f"**{br.summary}**")
        c1, c2 = st.columns(2)
        c1.markdown(f"**Best areas to stay:** {', '.join(br.best_areas_to_stay)}")
        c1.markdown(f"**Getting around:** {br.getting_around}")
        c1.markdown(f"**Language:** {br.local_language} · **Currency:** {br.local_currency}")
        c2.markdown(f"**Season:** {br.seasonal_notes}")
        if br.visa_and_entry:
            c2.warning(f"**Entry / visa:** {br.visa_and_entry}")
        for tip in br.safety_tips:
            st.markdown(f"- {tip}")
    if v.weather:
        st.markdown("#### Weather")
        st.table({"Date": [w.date.isoformat() for w in v.weather], "Sky": [w.summary for w in v.weather],
                  "Temp °C": [f"{w.tmin:.0f}-{w.tmax:.0f}" if w.tmax is not None else "" for w in v.weather],
                  "Rain": [f"{w.precip_prob}%" if w.precip_prob is not None else f"{w.precip_mm or 0:.0f} mm"
                           for w in v.weather],
                  "Source": [w.source for w in v.weather]})
    cited = set((v.itinerary.sources if v.itinerary else []) + (br.sources if br else []))
    with st.expander(f"RAG sources ({len(v.chunks)} chunks indexed, {len(cited)} cited)"):
        for c in v.chunks:
            if c.id in cited:
                st.markdown(f"**[{c.id}] {c.source}**" + (f" - [link]({c.url})" if c.url else ""))
                st.caption(c.text[:600] + ("..." if len(c.text) > 600 else ""))


def extras_tab(v: TripView) -> None:
    ex = tp.extras(v.trip_id)
    if ex is None:
        st.caption("Packing list for this weather, a phrase guide and a summary to share - one AI call.")
        if st.button("Generate"):
            with st.spinner("Writing..."):
                try:
                    tp.make_extras(v.trip_id)
                    st.rerun()
                except (LLMError, ValueError) as e:
                    st.error(str(e))
        return
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Packing list")
        for i, p in enumerate(ex.packing_list):
            st.checkbox(f"**{p.item}** - {p.why}", key=f"pack-{v.trip_id}-{i}")
    with c2:
        st.markdown(f"#### Phrases ({ex.phrase_language})")
        st.table({"English": [p.english for p in ex.phrases], ex.phrase_language: [p.local for p in ex.phrases],
                  "Say it": [p.pronunciation for p in ex.phrases]})
    st.markdown("#### Share with your group")
    st.text_area("Write-up", ex.write_up, height=150, label_visibility="collapsed")


def approval_panel(v: TripView) -> None:
    b = v.budget
    st.markdown("---")
    st.markdown("### 🛂 Your approval")
    st.caption("Nothing is booked until you approve. Booking holds your chosen flight and hotel (simulated) and gives "
               "you the checkout links to pay on the provider's site.")
    if b and not b.within_budget:
        st.warning("This plan is over your budget - consider cheaper options in the Flights & Hotels tab.")
    c1, c2, c3 = st.columns([1, 2, 1])
    if c1.button("✅ Approve & book", type="primary", use_container_width=True):
        resume("Booking...", {"action": "approve"})
    with c2:
        fb = st.text_input("Ask for changes", placeholder="e.g. more beach time, skip museums, later starts")
        if st.button("✏️ Revise plan", disabled=not fb.strip(), use_container_width=True):
            resume("Revising...", {"action": "revise", "feedback": fb})
    if c3.button("❌ Cancel trip", use_container_width=True):
        resume("Cancelling...", {"action": "cancel"})


def replan_panel(v: TripView) -> None:
    st.markdown("---")
    st.markdown("### 🔁 Something changed?")
    risks = tp.weather_risks(v.trip_id)
    for r in risks:
        st.warning("Weather risk - " + r)
    presets = {"": "", "Flight delayed": "My flight is delayed by 5 hours, arriving in the evening on day 1.",
               "Rain": (risks[0] if risks else "Heavy rain expected on day 2 - move outdoor plans."),
               "Place closed": "The main museum on our plan is closed this week.",
               "Slow down": "We're tired - make the remaining days more relaxed with later starts."}
    pick = st.selectbox("Quick events", list(presets), format_func=lambda k: k or "Choose or write your own...")
    event = st.text_area("What happened?", presets[pick], height=70)
    if st.button("Re-plan", type="primary", disabled=not event.strip()):
        v2 = run("Re-planner at work...", lambda _tp: (v.trip_id, {"event": event.strip()}))
        if v2:
            st.rerun()


def proposal_panel(v: TripView) -> None:
    summary, changed, proposed = v.proposal
    st.markdown("### 🔁 Proposed changes")
    st.info(summary)
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Current**")
        render_days(Itinerary(**{**v.itinerary.model_dump(), "days": [d for d in v.itinerary.days if d.day in changed]}),
                    v.request.currency, v.request.destination)
    with c2:
        st.markdown("**Proposed**")
        render_days(Itinerary(**{**proposed.model_dump(), "days": [d for d in proposed.days if d.day in changed]}),
                    v.request.currency, v.request.destination, changed)
    c1, c2 = st.columns(2)
    if c1.button("✅ Accept changes", type="primary", use_container_width=True):
        resume("Applying...", {"accept": True})
    if c2.button("Keep original plan", use_container_width=True):
        resume("Discarding...", {"accept": False})


def trip_view(trip_id: str) -> None:
    try:
        v = tp.view(trip_id)
    except KeyError:
        st.error("Trip not found.")
        ss.trip_id = None
        return
    req, itin = v.request, v.itinerary
    if not itin:
        st.warning("This trip did not finish planning.")
        for w in v.warnings:
            st.caption(w)
        return
    cur = req.currency
    st.markdown(f"## {esc(itin.title)} {badge(v.status)}", unsafe_allow_html=True)
    st.caption(f"{req.origin} → {req.destination} · {req.start_date:%d %b} - {req.end_date:%d %b %Y} · "
               f"{req.travellers} traveller(s) · {req.pace} pace · {', '.join(req.interests) or 'general'}")
    st.write(itin.overview)

    b = v.budget
    if b:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Planned spend", money(b.total, cur), delta=f"{money(b.remaining, cur)} left",
                  delta_color="normal" if b.within_budget else "inverse")
        t, h = v.chosen_transport, v.chosen_hotel
        c2.metric("Transport", money(t.price, cur) if t else "-", t.label if t else None, delta_color="off")
        c3.metric("Hotel", money(h.total, cur) if h else "-", h.tier if h else None, delta_color="off")
        c4.metric("Activities", money(b.activities_planned, cur), f"of {money(b.activities_allowance, cur)}",
                  delta_color="off")

    if v.warnings:
        with st.expander(f"Notes ({len(v.warnings)})"):
            for w in v.warnings:
                st.caption("• " + w)

    for bk in v.bookings:
        st.success(f"**{bk.ref}** · {bk.title} · {money(bk.price, bk.currency)} · {bk.status}  \n"
                   f"Finish payment: {links_md(bk.checkout_links)}")

    tabs = st.tabs(["🗓️ Itinerary", "✈️ Flights & hotels", "💰 Budget", "🗺️ Map", "📚 Guide & sources",
                    "🎒 Packing & phrases", "🤖 Agent log"])
    with tabs[0]:
        render_days(itin, cur, req.destination)
        if itin.tips:
            st.markdown("**Tips:** " + " · ".join(itin.tips))
        c1, c2 = st.columns(2)
        c1.download_button("⬇️ Itinerary (.md)", tp.markdown(trip_id), f"{trip_id}.md", "text/markdown")
        c2.download_button("📅 Add to calendar (.ics)", tp.ics(trip_id), f"{trip_id}.ics", "text/calendar")
    with tabs[1]:
        options_tab(v)
    with tabs[2]:
        budget_tab(v)
    with tabs[3]:
        pts = tp.map_points(trip_id)
        if pts:
            st.map([{"lat": p["lat"], "lon": p["lon"]} for p in pts], size=40)
            st.caption(" · ".join(f"{'🏨' if p['kind'] == 'hotel' else 'D' + str(p['day'])} {p['name']}" for p in pts))
        else:
            st.caption("No mapped places in this plan (place names did not match the attractions list).")
    with tabs[4]:
        guide_tab(v)
    with tabs[5]:
        extras_tab(v)
    with tabs[6]:
        for line in v.log:
            st.markdown(f"- {line}")

    if v.status == "awaiting approval":
        approval_panel(v)
    elif v.status == "re-plan proposed":
        proposal_panel(v)
    elif v.status == "booked":
        replan_panel(v)
        with st.expander("⭐ Rate this trip (future plans learn from it)"):
            rating = st.slider("Rating", 1, 5, 4)
            notes = st.text_input("What did you love or hate?")
            if st.button("Save review"):
                tp.memory.review_trip(trip_id, rating, notes)
                st.success("Saved.")


if ss.trip_id:
    trip_view(ss.trip_id)
else:
    new_trip_form()
