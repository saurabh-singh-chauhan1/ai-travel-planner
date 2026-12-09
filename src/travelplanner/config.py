"""Central settings. Override any value with an environment variable (or a .env file).

Provider choice (TRAVEL_PROVIDER):
  auto (default) -> Gemini if GEMINI_API_KEY is set, else Claude if ANTHROPIC_API_KEY is set
  gemini         -> Google Gemini API (has a free tier)
  anthropic      -> Claude API (paid)
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


def _env(name: str, default: str) -> str:
    return os.getenv(name) or default


def _detect_provider() -> str:
    p = _env("TRAVEL_PROVIDER", "auto").lower()
    if p != "auto":
        return p
    if os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"):
        return "gemini"
    return "anthropic"


@dataclass(frozen=True)
class Settings:
    provider: str = field(default_factory=_detect_provider)

    # Claude
    model: str = field(default_factory=lambda: _env("TRAVEL_MODEL", "claude-opus-5-5"))

    # Gemini free tier: research/extras use the light model, itinerary writing and re-planning the stronger one.
    gemini_model: str = field(default_factory=lambda: _env("TRAVEL_GEMINI_MODEL", "gemini-3.6-flash"))
    gemini_fast_model: str = field(default_factory=lambda: _env("TRAVEL_GEMINI_FAST_MODEL", "gemini-3.5-flash-lite"))
    gemini_rpm: int = field(default_factory=lambda: int(_env("TRAVEL_GEMINI_RPM", "8")))
    gemini_thinking: str = field(default_factory=lambda: _env("TRAVEL_GEMINI_THINKING", "low").lower())
    gemini_timeout_s: int = field(default_factory=lambda: int(_env("TRAVEL_GEMINI_TIMEOUT", "120")))

    data_dir: Path = field(default_factory=lambda: Path(_env("TRAVEL_DATA_DIR", "data")))
    # hybrid = BM25 + local embeddings (Chroma, no API quota); bm25 = keywords only
    retrieval: str = field(default_factory=lambda: _env("TRAVEL_RETRIEVAL", "hybrid").lower())
    cache_enabled: bool = field(default_factory=lambda: _env("TRAVEL_CACHE", "1") != "0")
    # Itinerary <-> budget re-planning rounds before the plan goes to you for approval.
    max_revisions: int = field(default_factory=lambda: int(_env("TRAVEL_MAX_REVISIONS", "1")))
    # Fail fast and keep going with what we have if a free web API is slow.
    http_timeout_s: float = field(default_factory=lambda: float(_env("TRAVEL_HTTP_TIMEOUT", "25")))
    # Sent to OpenStreetMap / Wikimedia, which ask clients to identify themselves.
    user_agent: str = field(default_factory=lambda: _env(
        "TRAVEL_USER_AGENT", "travelplanner/0.1 (personal portfolio project)"))

    # Optional: SerpApi (Google Flights + Google Hotels) for live prices. Free plan has a small monthly quota.
    serpapi_key: str = field(default_factory=lambda: _env("SERPAPI_KEY", ""))

    @property
    def db_path(self) -> Path:
        return self.data_dir / "travel.db"

    @property
    def checkpoint_path(self) -> Path:
        return self.data_dir / "checkpoints.db"

    @property
    def cache_dir(self) -> Path:
        return self.data_dir / "llm_cache"

    @property
    def http_cache_dir(self) -> Path:
        return self.data_dir / "http_cache"

    @property
    def usage_path(self) -> Path:
        return self.data_dir / "usage.json"

    @property
    def notes_dir(self) -> Path:
        """Your own travel notes (.md / .txt). They are added to the RAG index for every trip."""
        return self.data_dir / "notes"

    @property
    def outputs_dir(self) -> Path:
        return self.data_dir / "outputs"

    def ensure_dirs(self) -> None:
        for d in (self.data_dir, self.notes_dir, self.outputs_dir):
            d.mkdir(parents=True, exist_ok=True)


settings = Settings()
