# ✈️ AI Travel Planner & Booker

Plans a trip within your budget, compares flights and hotels, writes a day-by-day itinerary around the weather,
**asks for your approval before booking anything**, and re-plans when something changes (a delayed flight, rain,
a closed museum).

Built with **LangGraph** (parallel tool calls, a budget re-planning loop, human-in-the-loop interrupts and
SQLite checkpoints), **RAG** over Wikivoyage plus your own trips and notes, and **Gemini's free tier** (or Claude).
Every data source is free and needs no key.

## Agents

| Agent | Job |
|---|---|
| **Planner** (`agents/planner.py`) | Turns "4 days in Goa from Delhi for 2, 60k, beaches + food" into a structured request; writes a **destination brief** from the guides: cost levels per tier, best areas to stay, visa/entry rules for your nationality, getting around, safety, season |
| **Flight agent** (`agents/transport.py`) | Finds the nearest airports, prices cheapest / balanced / fastest round trips, adds train/bus/car for short trips |
| **Hotel agent** (`agents/lodging.py`) | Real hotels from OpenStreetMap grouped into budget / mid / upscale and priced per tier |
| **Budget agent** (`agents/budget.py`) | Plain arithmetic, no LLM: tries every transport × hotel combination, keeps the ones that fit (with a 5% contingency) and picks the most comfortable one that still leaves money to do things |
| **Activities agent** (`agents/activities.py`) | Day-by-day itinerary from real attractions, guide excerpts, the forecast and your preferences, within the activity allowance |
| **Re-planner** (`agents/replanner.py`) | Flags rainy or very hot days full of outdoor plans; rewrites only the affected days when something changes, as a proposal you accept or reject |
| **Extras** (`agents/extras.py`) | Weather-aware packing list, a local phrase guide and a write-up to share with your group |

## The workflow (`graph.py`)

```
START ─► parse ─► geocode ─┬─► weather ──┐
                           ├─► guides ───┤   5 research tools run in parallel
                           ├─► places ───┼─► brief ─┬─► transport ─┐   flight + hotel agents in parallel
                           ├─► airports ─┤          └─► hotels ────┴─► budget ─► itinerary ─► budget_check
                           └─► fx ───────┘                                         ▲              │
                                                                   over budget ────┘              │
                                                     ┌──────── approval (you: interrupt) ◄────────┘
                                                     ├─ approve ─► book ─► END
                                                     ├─ change flight/hotel ─► budget ─► ...
                                                     ├─ revise with feedback ─► itinerary ─► ...
                                                     └─ cancel ─► END
START (+ event, after booking) ─► replan ─► replan_review (you: interrupt) ─► END
```

- **Planning under constraints**: the budget agent allocates money before the itinerary is written; after it is
  written, `budget_check` compares the planned spend with the allowance and sends the plan back with concrete
  feedback if it overspends (up to `TRAVEL_MAX_REVISIONS` rounds) before you ever see it.
- **Parallel tool calls**: geocoding fans out to weather, guides, places, airports and exchange rates at once;
  the flight and hotel agents also run side by side. LangGraph joins each group before moving on.
- **Human approval before booking**: the graph pauses at `approval` with an `interrupt`. The state is checkpointed
  in SQLite, so a plan can wait for hours and `travelplanner approve <trip>` (or the UI) resumes it, even after a
  restart. Changing the flight or hotel re-runs the budget and itinerary; written feedback revises the itinerary.
- **Re-planning loop**: after booking, an event re-enters the same graph at `replan`, which refreshes the forecast,
  rewrites the affected days and pauses again for you to accept or reject.

## Data sources (all free)

| Need | Source | Key |
|---|---|---|
| Geocoding | OpenStreetMap Nominatim (1 request/second, identified client) | none |
| Airports | OurAirports (public domain), nearest airport with scheduled flights | none |
| Weather | Open-Meteo forecast (16 days); later dates use the same dates last year as a guide | none |
| Attractions | Wikipedia geosearch (articles with coordinates near the destination) | none |
| Hotels | OpenStreetMap via Overpass (several mirrors; falls back to generic tiers if all are busy) | none |
| Travel guides (RAG) | Wikivoyage destination page + the country's entry/safety sections for trips abroad | none |
| Exchange rates | Frankfurter (European Central Bank rates) | none |
| Live fares and room rates | SerpApi Google Flights + Google Hotels (optional, small free plan) | `SERPAPI_KEY` |

**Prices are honest about what they are.** No free API sells tickets or returns live fares without a key
(Amadeus' free self-service tier was retired; Skyscanner is partner-only). Without `SERPAPI_KEY`, fares are
estimated from distance, how soon you fly and peak seasons, and room rates come from the destination brief's
per-tier costs; every option is labelled `estimate` and links to Google Flights, Skyscanner, Kayak, Booking.com,
Google Hotels and Airbnb with your route, dates and group size filled in.

**Booking is simulated.** Approving *holds* your chosen flight and hotel: it records a booking reference, the
price and the checkout links in the trip, and you pay on the provider's site. A real booking API (for example
Duffel for flights) can plug into the `Booker` protocol in `booking.py` without touching the agents.

## RAG
Each trip gets its own index (`rag.py`): Wikivoyage sections split by heading ("Get in > By plane", "Sleep",
"Eat"), your saved preferences, your past trips with your rating and review, and your notes in `data/notes/*.md`.
Retrieval is hybrid — BM25 for exact terms ("visa on arrival") plus local embeddings in Chroma for meaning
("somewhere quiet to swim") merged with Reciprocal Rank Fusion — and runs locally, so it uses no API quota.
Chunks carry ids (`G4`, `P1`, `N2`) that the agents cite; the itinerary export lists the sources it used.

## Free-tier friendly
A plan from the form costs **2 AI calls** (brief + itinerary); a free-text request adds one, a re-plan or the
packing list one more. The light model handles parsing, the brief and extras; the stronger model writes and
re-plans itineraries. If a model is overloaded (503) it retries once and then switches to the other model.
AI responses and web API responses are cached on disk, so re-running a plan is free. `travelplanner usage`
shows today's calls.

## Quick start
```bash
cd travel-planner
uv sync
cp .env.example .env        # add GEMINI_API_KEY (free: https://aistudio.google.com/apikey)
mkdir -p data/notes && cp samples/my-travel-notes.md data/notes/   # optional: your own travel notes

uv run streamlit run app/streamlit_app.py      # UI
```

### CLI
```bash
uv run travelplanner prefs --home-city Delhi --diet vegetarian --interests "food,history"
uv run travelplanner plan "4 days in Panaji, Goa from Delhi for 2 from 12 Dec, 60k INR, beaches and food"
uv run travelplanner plan --from Delhi --to "Panaji, Goa" --start 2026-12-12 --end 2026-12-15 \
    --travellers 2 --budget 60000 --interests "beaches,food,history"

uv run travelplanner change  <trip> --hotel H-mid-0          # re-plans with that hotel
uv run travelplanner revise  <trip> "more beach time, later starts"
uv run travelplanner approve <trip>                          # books (simulated) - only now
uv run travelplanner risks   <trip>                          # rainy/hot days vs the latest forecast
uv run travelplanner replan  <trip> "flight delayed 6 hours, landing 7 pm on day 1"
uv run travelplanner accept  <trip>                          # or: reject
uv run travelplanner extras  <trip>                          # packing list + phrases
uv run travelplanner export  <trip>                          # data/outputs/<trip>/itinerary.md + .ics
uv run travelplanner review  <trip> --rating 4 --notes "loved the food walk"   # future plans learn from it
uv run travelplanner trips
```

### REST API
```bash
uv run travelplanner serve       # http://127.0.0.1:8000/docs
```
`POST /trips` → `POST /trips/{id}/decision` (approve / change / revise / cancel) → `POST /trips/{id}/replan` →
`POST /trips/{id}/replan/decision`, plus `GET /trips/{id}/itinerary.md|.ics` and `/risks`.

### Tests
```bash
uv run pytest      # 36 tests, fully offline (fake LLM + fake web APIs)
```

## Project layout
```
src/travelplanner/
  graph.py        LangGraph workflow (state, nodes, interrupts, checkpoints)
  service.py      TravelPlanner facade used by the CLI, API and UI
  agents/         planner, transport, lodging, budget, activities, replanner, extras
  tools/          geo, weather, currency, places, guides, flights, hotels
  rag.py          hybrid BM25 + embedding retrieval
  memory.py       SQLite: preferences, trips, bookings, extras; past trips as RAG documents
  booking.py      Booker protocol + simulated booking
  exporters.py    Markdown, .ics calendar, map points
  llm.py          Gemini / Claude providers, disk cache, usage tracking
  cli.py, api.py  Typer CLI, FastAPI server
app/streamlit_app.py
```

## Notes
- Trip data stays local in `data/` (SQLite). Only the text the agents need is sent to the AI provider; on Gemini's
  free tier Google may use it to improve its products.
- Guide text is from Wikivoyage/Wikipedia (CC BY-SA); map data © OpenStreetMap contributors (ODbL).
- Visa and entry notes come from the guides and the model; always check the official government source.
- The original design called for Postgres + pgvector; this build uses SQLite + Chroma so it runs with zero setup.
  Both sit behind small interfaces (`memory.py`, `rag.py`) and can be swapped.

## Roadmap
- [x] **Phase 1:** LangGraph workflow, 7 agents, hybrid RAG, budget loop, approval + simulated booking, re-planning,
      packing list / phrases, CLI, API, Streamlit UI, tests
- [ ] Group-trip mode: merge several travellers' preferences and budgets
- [ ] Trains and buses for India with real timetables
- [ ] A real booking provider behind `Booker` (e.g. Duffel sandbox)
- [ ] Voice assistant while travelling
