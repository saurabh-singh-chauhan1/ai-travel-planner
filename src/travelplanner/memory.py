"""Long-term memory in SQLite: your preferences, your trips and their bookings.

Saved preferences pre-fill new requests, and preferences + past trips (with your rating and notes) are added
to every trip's RAG index, so the planner learns what you like ("loved the food walks; hated 6 am starts").
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

from .schemas import Booking, GuideChunk

DEFAULT_PREFS = {
    "home_city": "", "nationality": "Indian", "currency": "INR", "interests": [], "pace": "balanced",
    "hotel_style": "any", "diet": "", "notes": "",
}

SCHEMA = """
CREATE TABLE IF NOT EXISTS prefs (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS trips (
    trip_id TEXT PRIMARY KEY, created TEXT NOT NULL, title TEXT, destination TEXT, start_date TEXT, end_date TEXT,
    status TEXT NOT NULL, total REAL, currency TEXT, rating INTEGER, review TEXT, summary TEXT
);
CREATE TABLE IF NOT EXISTS bookings (
    ref TEXT PRIMARY KEY, trip_id TEXT NOT NULL, kind TEXT, title TEXT, price REAL, currency TEXT, status TEXT,
    data TEXT, created TEXT
);
CREATE TABLE IF NOT EXISTS extras (trip_id TEXT PRIMARY KEY, data TEXT NOT NULL);
"""


class Memory:
    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._conn() as c:
            c.executescript(SCHEMA)

    @contextmanager
    def _conn(self):
        conn = sqlite3.connect(self.path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    # ------------------------------------------------------------------ preferences
    def get_prefs(self) -> dict:
        with self._conn() as c:
            rows = c.execute("SELECT key, value FROM prefs").fetchall()
        return {**DEFAULT_PREFS, **{r["key"]: json.loads(r["value"]) for r in rows}}

    def set_prefs(self, **prefs) -> dict:
        unknown = set(prefs) - set(DEFAULT_PREFS)
        if unknown:
            raise ValueError(f"Unknown preference(s): {', '.join(sorted(unknown))}")
        with self._conn() as c:
            c.executemany("INSERT OR REPLACE INTO prefs (key, value) VALUES (?, ?)",
                          [(k, json.dumps(v)) for k, v in prefs.items()])
        return self.get_prefs()

    # ------------------------------------------------------------------ trips
    def upsert_trip(self, trip_id: str, *, title: str, destination: str, start_date: str, end_date: str,
                    status: str, total: float | None, currency: str, summary: str = "") -> None:
        with self._conn() as c:
            c.execute("""
                INSERT INTO trips (trip_id, created, title, destination, start_date, end_date, status, total, currency, summary)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(trip_id) DO UPDATE SET title=excluded.title, destination=excluded.destination,
                    start_date=excluded.start_date, end_date=excluded.end_date, status=excluded.status,
                    total=excluded.total, currency=excluded.currency, summary=excluded.summary
            """, (trip_id, datetime.now().isoformat(timespec="seconds"), title, destination, start_date, end_date,
                  status, total, currency, summary))

    def set_status(self, trip_id: str, status: str) -> None:
        with self._conn() as c:
            c.execute("UPDATE trips SET status=? WHERE trip_id=?", (status, trip_id))

    def review_trip(self, trip_id: str, rating: int, review: str) -> None:
        if not 1 <= rating <= 5:
            raise ValueError("rating must be 1-5")
        with self._conn() as c:
            c.execute("UPDATE trips SET rating=?, review=?, status='completed' WHERE trip_id=?",
                      (rating, review, trip_id))

    def trips(self) -> list[dict]:
        with self._conn() as c:
            return [dict(r) for r in c.execute("SELECT * FROM trips ORDER BY created DESC").fetchall()]

    def trip(self, trip_id: str) -> dict | None:
        with self._conn() as c:
            r = c.execute("SELECT * FROM trips WHERE trip_id=?", (trip_id,)).fetchone()
        return dict(r) if r else None

    def delete_trip(self, trip_id: str) -> None:
        with self._conn() as c:
            c.execute("DELETE FROM bookings WHERE trip_id=?", (trip_id,))
            c.execute("DELETE FROM extras WHERE trip_id=?", (trip_id,))
            c.execute("DELETE FROM trips WHERE trip_id=?", (trip_id,))

    # ------------------------------------------------------------------ bookings
    def add_booking(self, trip_id: str, b: Booking) -> None:
        with self._conn() as c:
            c.execute("INSERT OR REPLACE INTO bookings VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                      (b.ref, trip_id, b.kind, b.title, b.price, b.currency, b.status, b.model_dump_json(),
                       datetime.now().isoformat(timespec="seconds")))

    def bookings(self, trip_id: str | None = None) -> list[Booking]:
        with self._conn() as c:
            q = "SELECT data FROM bookings" + (" WHERE trip_id=?" if trip_id else "") + " ORDER BY created"
            rows = c.execute(q, (trip_id,) if trip_id else ()).fetchall()
        return [Booking.model_validate_json(r["data"]) for r in rows]

    # ------------------------------------------------------------------ extras (packing list, phrases)
    def save_extras(self, trip_id: str, data: str) -> None:
        with self._conn() as c:
            c.execute("INSERT OR REPLACE INTO extras VALUES (?, ?)", (trip_id, data))

    def load_extras(self, trip_id: str) -> str | None:
        with self._conn() as c:
            r = c.execute("SELECT data FROM extras WHERE trip_id=?", (trip_id,)).fetchone()
        return r["data"] if r else None

    # ------------------------------------------------------------------ RAG documents
    def as_chunks(self, exclude_trip: str | None = None) -> list[GuideChunk]:
        """Preferences and past trips as retrievable chunks (ids P1, P2...)."""
        with self._conn() as c:  # only what you actually saved, not the defaults
            saved = {r["key"]: json.loads(r["value"]) for r in c.execute("SELECT key, value FROM prefs")}
        prefs = {k: v for k, v in saved.items() if v not in ("", [], None)}
        chunks = []
        if prefs:
            chunks.append(GuideChunk(id="P1", source="Your saved preferences",
                                     text="; ".join(f"{k.replace('_', ' ')}: {v}" for k, v in prefs.items())))
        for t in self.trips():
            if t["trip_id"] == exclude_trip or t["status"] not in ("booked", "completed"):
                continue
            text = f"Trip to {t['destination']} ({t['start_date']} to {t['end_date']}). {t['summary'] or ''}"
            if t["rating"]:
                text += f" You rated it {t['rating']}/5."
            if t["review"]:
                text += f" Your notes: {t['review']}"
            chunks.append(GuideChunk(id=f"P{len(chunks) + 1}", source=f"Your past trip: {t['title'] or t['destination']}",
                                     text=text))
        return chunks


def notes_chunks(notes_dir: Path) -> list[GuideChunk]:
    """Your own notes (data/notes/*.md, *.txt), one chunk per paragraph group (ids N1, N2...)."""
    from .tools.guides import split_sections

    chunks: list[GuideChunk] = []
    if not notes_dir.exists():
        return chunks
    for f in sorted(notes_dir.glob("*")):
        if f.suffix.lower() not in (".md", ".txt"):
            continue
        text = f.read_text(encoding="utf-8", errors="ignore")
        # Markdown headings -> wiki-style so the same splitter works
        text = "\n".join(("== " + ln.lstrip("#").strip() + " ==") if ln.startswith("#") else ln for ln in text.splitlines())
        for sec, body in split_sections(text):
            chunks.append(GuideChunk(id=f"N{len(chunks) + 1}", source=f"Your notes: {f.name} > {sec}", text=body))
    return chunks
