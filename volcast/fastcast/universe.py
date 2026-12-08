"""Kalshi crypto perpetual tickers.

Snapshotted from the public ``GET /trade-api/v2/margin/markets?status=active``
response on 2026-12-08. ``asset_class`` was ``Crypto`` for these 19 markets.
``KXKSHIBPERP`` is 1,000 SHIB (title ``1K kSHIB``), not a ticker named SHIB.
``KXUNIPERP`` is listed and was not in the original 18-name sketch.

The set changes when Kalshi lists or delists a market. The volume floor in
the sizer drops a name whose trailing notional is too thin; this tuple is
only the universe the book is allowed to consider.
"""

from __future__ import annotations

# Alphabetical, matching the public ticker. Do not insert an xyz: name here.
KALSHI_CRYPTO_PERPS: tuple[str, ...] = (
    "KXAAVEPERP",
    "KXADAPERP",
    "KXBCHPERP",
    "KXBNBPERP",
    "KXBTCPERP",
    "KXDOGEPERP",
    "KXETHPERP",
    "KXHYPEPERP",
    "KXKSHIBPERP",
    "KXLINKPERP",
    "KXLTCPERP",
    "KXNEARPERP",
    "KXSOLPERP",
    "KXSUIPERP",
    "KXUNIPERP",
    "KXVVVPERP",
    "KXWLDPERP",
    "KXXRPPERP",
    "KXZECPERP",
)
