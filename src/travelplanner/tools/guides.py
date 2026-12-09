"""Travel guides for RAG: Wikivoyage (CC BY-SA), with Wikipedia as a fallback.

Pages are split by their section headings ("Get in > By plane", "See", "Sleep"...) so every chunk carries
its section in its source label, e.g. "Wikivoyage: Panaji > Get in > By plane".
"""

from __future__ import annotations

import re
from urllib.parse import quote

from ..http import DAY, Http, ToolError
from ..schemas import GuideChunk

WIKIVOYAGE = "https://en.wikivoyage.org/w/api.php"
WIKIPEDIA = "https://en.wikipedia.org/w/api.php"
_HEADING = re.compile(r"^(={2,4})\s*(.+?)\s*\1\s*$", re.M)
# Sections that rarely help plan a trip.
_SKIP = {"connect", "cybercafes", "go next", "consulates", "distances"}


def fetch_page(http: Http, api: str, title: str) -> tuple[str, str]:
    """Return (resolved title, plain text) or raise ToolError if there is no such page."""
    data = http.get_json(api, params={
        "action": "query", "prop": "extracts", "explaintext": 1, "exsectionformat": "wiki", "titles": title,
        "redirects": 1, "format": "json", "formatversion": 2,
    }, ttl=30 * DAY)
    pages = (data.get("query") or {}).get("pages") or []
    if not pages or pages[0].get("missing") or not pages[0].get("extract", "").strip():
        raise ToolError(f"No guide page for '{title}'")
    return pages[0]["title"], pages[0]["extract"]


def split_sections(text: str, max_chars: int = 900) -> list[tuple[str, str]]:
    """[(section path, text)], packing long sections into ~max_chars pieces on paragraph breaks."""
    parts: list[tuple[str, str]] = []
    path: list[str] = []
    pos, section = 0, "Overview"
    for m in list(_HEADING.finditer(text)) + [None]:
        body = text[pos:m.start() if m else len(text)].strip()
        if body:
            parts.append((section, body))
        if m is None:
            break
        level = len(m.group(1)) - 2  # "==" -> 0
        path = path[:level] + [m.group(2)]
        section, pos = " > ".join(path), m.end()

    out = []
    for sec, body in parts:
        if any(s in sec.lower() for s in _SKIP):
            continue
        buf = ""
        for para in _pieces(body, max_chars):
            if buf and len(buf) + len(para) > max_chars:
                out.append((sec, buf.strip()))
                buf = ""
            buf += para + "\n"
        if buf.strip():
            out.append((sec, buf.strip()))
    return out


def _pieces(body: str, max_chars: int):
    """Paragraphs; a paragraph longer than max_chars is cut at sentence ends."""
    for para in (p.strip() for p in body.split("\n") if p.strip()):
        if len(para) <= max_chars:
            yield para
            continue
        buf = ""
        for sent in re.split(r"(?<=[.!?])\s+", para):
            if buf and len(buf) + len(sent) > max_chars:
                yield buf.strip()
                buf = ""
            buf += sent + " "
        if buf.strip():
            yield buf.strip()


def guide_chunks(http: Http, destination: str, country: str = "", include_country: bool = False) -> list[GuideChunk]:
    """Chunks for the destination page, plus the country page's entry/safety sections for trips abroad."""
    chunks: list[GuideChunk] = []
    name = destination.split(",")[0].strip()

    def add(site: str, api: str, base_url: str, title: str, only: tuple[str, ...] = ()):
        resolved, text = fetch_page(http, api, title)
        url = f"{base_url}{quote(resolved.replace(' ', '_'))}"
        for sec, body in split_sections(text):
            if only and not any(sec.lower().startswith(o) for o in only):
                continue
            chunks.append(GuideChunk(id=f"G{len(chunks) + 1}", source=f"{site}: {resolved} > {sec}", text=body, url=url))

    for title in dict.fromkeys([destination, name]):
        try:
            add("Wikivoyage", WIKIVOYAGE, "https://en.wikivoyage.org/wiki/", title)
            break
        except ToolError:
            continue
    else:
        try:
            add("Wikipedia", WIKIPEDIA, "https://en.wikipedia.org/wiki/", name)
        except ToolError:
            pass

    if include_country and country:
        try:
            add("Wikivoyage", WIKIVOYAGE, "https://en.wikivoyage.org/wiki/", country,
                only=("get in", "stay safe", "respect", "talk", "money", "buy"))
        except ToolError:
            pass
    if not chunks:
        raise ToolError(f"No travel guide found for '{destination}'")
    return chunks
