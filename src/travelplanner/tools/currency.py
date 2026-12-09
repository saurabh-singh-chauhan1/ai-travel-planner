"""Exchange rates from Frankfurter (European Central Bank rates; free, no key)."""

from __future__ import annotations

from ..http import HOUR, Http, ToolError

FRANKFURTER = "https://api.frankfurter.dev/v1/latest"

# Rough USD rates, used only if the rates API is unreachable (the plan then says prices are approximate).
FALLBACK_USD = {"USD": 1.0, "INR": 90.0, "EUR": 0.92, "GBP": 0.78, "AED": 3.67, "THB": 34.0, "SGD": 1.33,
                "MYR": 4.4, "IDR": 16000.0, "JPY": 150.0, "LKR": 300.0, "NPR": 144.0, "AUD": 1.5, "CAD": 1.37}


class Rates:
    """USD-based rates; `convert` works between any two known currencies."""

    def __init__(self, usd_rates: dict[str, float], live: bool, as_of: str = ""):
        self.usd = {"USD": 1.0, **usd_rates}
        self.live = live
        self.as_of = as_of

    def convert(self, amount: float, frm: str, to: str) -> float:
        frm, to = frm.upper(), to.upper()
        if frm == to:
            return amount
        if frm not in self.usd or to not in self.usd:
            raise ToolError(f"No exchange rate for {frm}->{to}")
        return amount / self.usd[frm] * self.usd[to]

    def to_dict(self) -> dict:
        return {"usd": self.usd, "live": self.live, "as_of": self.as_of}

    @classmethod
    def from_dict(cls, d: dict) -> "Rates":
        return cls(d.get("usd", {}), d.get("live", False), d.get("as_of", ""))


def get_rates(http: Http) -> Rates:
    try:
        data = http.get_json(FRANKFURTER, params={"base": "USD"}, ttl=12 * HOUR)
        return Rates({k.upper(): float(v) for k, v in data["rates"].items()}, live=True, as_of=data.get("date", ""))
    except (ToolError, KeyError, TypeError, ValueError):
        return Rates(dict(FALLBACK_USD), live=False)
