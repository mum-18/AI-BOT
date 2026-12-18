"""
MacroPilot AI — Options & Gamma Exposure (GEX) Engine.

Strict Integrity Policy:
- NEVER substitute SPX/SPY equity GEX as a proxy for COMEX Gold options GEX.
- True COMEX Gold Options (OG) Greeks, Net GEX, Gamma Flip, Vanna, and Charm require
  licensed/paid options analytics feeds (e.g., CME DataMine / OptionMetrics / FlashAlpha).
- If unavailable via free access, explicitly return UNAVAILABLE with the exact reason.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict

from data_engine import DataProvenance, DataStatus, get_secret

try:
    import yfinance as yf
except Exception:
    yf = None


def fetch_gold_options_gex() -> Dict[str, Any]:
    """
    Attempt transparent verification of COMEX Gold options availability.
    Returns explicit UNAVAILABLE status when licensed Greeks/GEX feed is absent.
    """
    flashalpha_key = get_secret("FLASHALPHA_API_KEY")
    now_iso = datetime.now(timezone.utc).isoformat(timespec="seconds")

    # Best-effort check on GLD ETF options (explicitly labeled as ETF proxy, NOT COMEX Gold GEX)
    gld_summary = None
    if yf is not None:
        try:
            gld = yf.Ticker("GLD")
            exps = gld.options
            if exps:
                nearest = exps[0]
                chain = gld.option_chain(nearest)
                calls_oi = int(chain.calls["openInterest"].fillna(0).sum()) if "openInterest" in chain.calls else 0
                puts_oi = int(chain.puts["openInterest"].fillna(0).sum()) if "openInterest" in chain.puts else 0
                call_wall_strike = None
                put_wall_strike = None
                if not chain.calls.empty and calls_oi > 0:
                    call_wall_strike = float(chain.calls.loc[chain.calls["openInterest"].fillna(0).idxmax(), "strike"])
                if not chain.puts.empty and puts_oi > 0:
                    put_wall_strike = float(chain.puts.loc[chain.puts["openInterest"].fillna(0).idxmax(), "strike"])
                pcr = round(puts_oi / max(calls_oi, 1), 3)
                gld_summary = {
                    "ticker": "GLD (SPDR Gold Shares ETF — NOT COMEX OG Futures Options)",
                    "nearest_expiration": nearest,
                    "total_calls_oi": calls_oi,
                    "total_puts_oi": puts_oi,
                    "put_call_oi_ratio": pcr,
                    "call_oi_wall_strike_gld": call_wall_strike,
                    "put_oi_wall_strike_gld": put_wall_strike,
                    "note": "ETF options open interest concentration only (delayed). Do not map strike directly to spot XAUUSD without ratio adjustment; Gamma Flip / Vanna / Charm unavailable.",
                }
        except Exception:
            gld_summary = None

    return {
        "comex_gold_gex_status": DataStatus.UNAVAILABLE.value,
        "net_gex": None,
        "gamma_flip": None,
        "vanna_charm": None,
        "reason": (
            "COMEX Gold Options (OG) live dealer Gamma Exposure (GEX), Gamma Flip, Vanna, and Charm "
            "are not available on free public APIs. SPX/SPY GEX is strictly excluded per data-integrity policy."
            + (" (FLASHALPHA_API_KEY detected; custom endpoint adapter can be wired if subscription includes metals.)" if flashalpha_key else "")
        ),
        "gld_etf_oi_proxy": gld_summary,
        "provenance": DataProvenance(
            source_name="yfinance GLD ETF Options (Proxy) / CME OG (Unavailable)",
            instrument="XAUUSD / COMEX OG Options",
            market_type="OPTIONS_DERIVATIVES",
            timeframe="Nearest Expiration",
            status=DataStatus.DELAYED if gld_summary else DataStatus.UNAVAILABLE,
            data_timestamp=now_iso,
            timezone="UTC",
            delay_info="Delayed EOD/intraday OI (no live Greeks)",
            reliability="Low (ETF OI Proxy Only — Not COMEX GEX)",
            validation_result="COMEX OG GEX UNAVAILABLE; GLD OI proxy loaded" if gld_summary else "UNAVAILABLE",
        ).model_dump(),
    }
