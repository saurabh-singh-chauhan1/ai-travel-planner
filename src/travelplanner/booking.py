"""Booking, only ever after your explicit approval.

No free API can actually buy tickets or rooms, so the default `SimulatedBooker` *holds* your chosen options:
it records a booking reference, the price and the checkout links in your trip, and you finish payment on the
airline / hotel site. A real provider (e.g. Duffel for flights, a hotel affiliate API) can implement the same
`Booker` protocol without changing the agents or the approval flow.
"""

from __future__ import annotations

import hashlib
from typing import Protocol

from .schemas import Booking, FlightOption, HotelOption


class Booker(Protocol):
    name: str

    def book(self, trip_id: str, item: FlightOption | HotelOption, currency: str) -> Booking: ...


class SimulatedBooker:
    name = "simulated"

    def book(self, trip_id: str, item: FlightOption | HotelOption, currency: str) -> Booking:
        kind = "hotel" if isinstance(item, HotelOption) else "flight"
        ref = "TP-" + hashlib.sha1(f"{trip_id}:{kind}:{item.id}".encode()).hexdigest()[:6].upper()
        if kind == "hotel":
            title = f"{item.name} ({item.tier})"
            price = item.total
        else:
            title = (f"{item.carrier}: {item.origin_code} → {item.dest_code} round trip"
                     if item.mode == "flight" else f"{item.carrier}: {item.origin_code} ↔ {item.dest_code}")
            price = item.price
        return Booking(ref=ref, kind=kind, item_id=item.id, title=title, price=price, currency=currency,
                       status="held (simulated) - finish payment on the provider's site", provider=self.name,
                       checkout_links=item.links)
