"""Weather from Open-Meteo (free, no key).

Dates within the 16-day forecast window get the real forecast. Later dates get what the weather was on the
same dates last year (Open-Meteo's historical archive), labelled "last-year", as a guide to typical conditions.
"""

from __future__ import annotations

from datetime import date, timedelta

from ..http import DAY, HOUR, Http
from ..schemas import WeatherDay

FORECAST = "https://api.open-meteo.com/v1/forecast"
ARCHIVE = "https://archive-api.open-meteo.com/v1/archive"
FORECAST_DAYS = 15

# WMO weather interpretation codes
_WMO = {
    0: "Clear", 1: "Mostly clear", 2: "Partly cloudy", 3: "Overcast", 45: "Fog", 48: "Fog",
    51: "Light drizzle", 53: "Drizzle", 55: "Heavy drizzle", 56: "Freezing drizzle", 57: "Freezing drizzle",
    61: "Light rain", 63: "Rain", 65: "Heavy rain", 66: "Freezing rain", 67: "Freezing rain",
    71: "Light snow", 73: "Snow", 75: "Heavy snow", 77: "Snow grains",
    80: "Rain showers", 81: "Rain showers", 82: "Violent rain showers", 85: "Snow showers", 86: "Snow showers",
    95: "Thunderstorm", 96: "Thunderstorm with hail", 99: "Thunderstorm with hail",
}


def describe(code: int | None) -> str:
    return _WMO.get(int(code), "Unknown") if code is not None else "Unknown"


def _shift_year(d: date, years: int) -> date:
    try:
        return d.replace(year=d.year + years)
    except ValueError:  # 29 Feb
        return d.replace(year=d.year + years, day=28)


def _rows(payload: dict, source: str, shift_years: int = 0) -> list[WeatherDay]:
    daily = payload.get("daily") or {}
    out = []
    for i, ds in enumerate(daily.get("time", [])):
        def val(key):
            seq = daily.get(key) or []
            return seq[i] if i < len(seq) else None
        out.append(WeatherDay(
            date=_shift_year(date.fromisoformat(ds), shift_years), summary=describe(val("weather_code")),
            tmax=val("temperature_2m_max"), tmin=val("temperature_2m_min"), precip_mm=val("precipitation_sum"),
            precip_prob=val("precipitation_probability_max"), source=source))
    return out


def get_weather(http: Http, lat: float, lon: float, start: date, end: date, today: date | None = None) -> list[WeatherDay]:
    today = today or date.today()
    horizon = today + timedelta(days=FORECAST_DAYS)
    days: list[WeatherDay] = []
    base = {"latitude": round(lat, 3), "longitude": round(lon, 3), "timezone": "auto"}

    if start <= horizon:
        f_end = min(end, horizon)
        payload = http.get_json(FORECAST, params={
            **base, "start_date": max(start, today).isoformat(), "end_date": f_end.isoformat(),
            "daily": "weather_code,temperature_2m_max,temperature_2m_min,precipitation_sum,precipitation_probability_max",
        }, ttl=3 * HOUR)
        days += _rows(payload, "forecast")

    if end > horizon:
        a_start = max(start, horizon + timedelta(days=1))
        payload = http.get_json(ARCHIVE, params={
            **base, "start_date": _shift_year(a_start, -1).isoformat(), "end_date": _shift_year(end, -1).isoformat(),
            "daily": "weather_code,temperature_2m_max,temperature_2m_min,precipitation_sum",
        }, ttl=30 * DAY)
        days += _rows(payload, "last-year", shift_years=1)
    return days


def weather_line(w: WeatherDay) -> str:
    t = f"{w.tmin:.0f}-{w.tmax:.0f}°C" if w.tmin is not None and w.tmax is not None else ""
    rain = f", rain {w.precip_prob}%" if w.precip_prob is not None else (
        f", {w.precip_mm:.0f} mm rain" if w.precip_mm else "")
    tag = " (last year, as a guide)" if w.source == "last-year" else ""
    return f"{w.date.isoformat()}: {w.summary} {t}{rain}{tag}".strip()
