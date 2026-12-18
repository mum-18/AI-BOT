"""
MacroPilot AI — Order Flow, Volume Profile & CFTC COT Institutional Positioning Engine.

Data Integrity Rules enforced:
- OTC Spot FX does NOT have a consolidated global order book; volume profile from
  Yahoo/yfinance is labeled as futures/proxy volume, NOT global institutional DOM.
- Bid/ask footprint & true order-book delta require Level-2/tick-aggressor feeds
  (unavailable on free web APIs) — explicitly labeled UNAVAILABLE instead of fabricated.
- CFTC Commitments of Traders (COT) is pulled from the OFFICIAL free Socrata API
  (publicreporting.cftc.gov/resource/jun7-fc8e.json) and explicitly labeled
  HISTORICAL / WEEKLY (Tuesday cutoff, published Friday afternoon ET).
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import requests
import streamlit as st

from data_engine import DataProvenance, DataStatus

logger = logging.getLogger("macropilot.orderflow_engine")


def compute_volume_profile(df: pd.DataFrame, bins: int = 32, market_type: str = "FUTURES_EXCHANGE") -> Dict[str, Any]:
    """Compute Volume Profile (POC, VAH, VAL) when valid non-zero volume exists."""
    if df.empty or "Volume" not in df.columns or df["Volume"].sum() <= 0:
        return {
            "status": DataStatus.UNAVAILABLE.value,
            "reason": "No traded volume available for this OTC/proxy feed. Do not fabricate institutional DOM or CVD.",
            "poc": None,
            "vah": None,
            "val": None,
            "profile_df": pd.DataFrame(),
            "orderbook_footprint": "UNAVAILABLE (Requires paid exchange Level-2/MBO or CME aggressor feed)",
        }

    low_min = float(df["Low"].min())
    high_max = float(df["High"].max())
    if high_max <= low_min:
        return {"status": DataStatus.ERROR.value, "reason": "Degenerate price range", "profile_df": pd.DataFrame()}

    edges = np.linspace(low_min, high_max, bins + 1)
    mids = (edges[:-1] + edges[1:]) / 2.0
    vol_by_bin = np.zeros(bins, dtype=float)

    tp = ((df["High"] + df["Low"] + df["Close"]) / 3.0).values
    vols = df["Volume"].values
    bin_idx = np.clip(np.digitize(tp, edges) - 1, 0, bins - 1)
    for b, v in zip(bin_idx, vols):
        vol_by_bin[b] += float(v)

    total_vol = float(vol_by_bin.sum())
    if total_vol <= 0:
        return {"status": DataStatus.UNAVAILABLE.value, "reason": "Zero cumulative volume", "profile_df": pd.DataFrame()}

    poc_idx = int(np.argmax(vol_by_bin))
    poc_price = float(mids[poc_idx])

    # 70% Value Area expansion around POC
    target = total_vol * 0.70
    cum_vol = float(vol_by_bin[poc_idx])
    lo_i = hi_i = poc_idx
    while cum_vol < target and (lo_i > 0 or hi_i < bins - 1):
        next_lo = vol_by_bin[lo_i - 1] if lo_i > 0 else -1.0
        next_hi = vol_by_bin[hi_i + 1] if hi_i < bins - 1 else -1.0
        if next_hi >= next_lo and hi_i < bins - 1:
            hi_i += 1
            cum_vol += float(vol_by_bin[hi_i])
        elif lo_i > 0:
            lo_i -= 1
            cum_vol += float(vol_by_bin[lo_i])
        else:
            break

    profile_df = pd.DataFrame({"price": np.round(mids, 4), "volume": np.round(vol_by_bin, 2)})
    caveat = (
        "Exchange-proxy bar volume (NOT bid/ask footprint or true delta)."
        if market_type == "FUTURES_EXCHANGE"
        else "OTC/broker proxy volume (NOT consolidated global institutional order flow)."
    )

    # Bar-direction proxy delta (explicitly labeled ESTIMATED — never claimed as exchange aggressor delta)
    bar_dir = np.where(df["Close"] >= df["Open"], 1.0, -1.0)
    est_delta = pd.Series(bar_dir * df["Volume"].values, index=df.index)
    est_cvd = est_delta.cumsum()

    return {
        "status": DataStatus.DELAYED.value if market_type == "FUTURES_EXCHANGE" else DataStatus.ESTIMATED.value,
        "poc": round(poc_price, 4),
        "vah": round(float(mids[hi_i]), 4),
        "val": round(float(mids[lo_i]), 4),
        "total_volume": round(total_vol, 0),
        "profile_df": profile_df,
        "estimated_cvd_series": est_cvd,
        "cvd_status": "ESTIMATED (candle-direction proxy; not true bid/ask aggressor CVD)",
        "orderbook_footprint": "UNAVAILABLE (Requires exchange Level-2 / Bookmap / Sierra / ATAS feed)",
        "caveat": caveat,
    }


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_cftc_cot_gold(limit: int = 20) -> Dict[str, Any]:
    """
    Fetch official weekly CFTC Legacy Futures Only COT report for COMEX GOLD
    from publicreporting.cftc.gov Socrata API (free, no API key required).
    """
    url = "https://publicreporting.cftc.gov/resource/jun7-fc8e.json"
    params = {
        "$where": "market_and_exchange_names like '%GOLD - COMMODITY EXCHANGE%'",
        "$order": "report_date_as_yyyy_mm_dd DESC",
        "$limit": limit,
    }
    try:
        resp = requests.get(url, params=params, timeout=14, headers={"User-Agent": "MacroPilotAI/2.0"})
        if resp.status_code != 200:
            return {
                "rows": [],
                "latest": None,
                "provenance": DataProvenance(
                    source_name="CFTC Socrata API (jun7-fc8e)",
                    instrument="COMEX_GOLD_COT",
                    market_type="FUTURES_EXCHANGE",
                    timeframe="Weekly",
                    status=DataStatus.ERROR,
                    validation_result=f"HTTP {resp.status_code}",
                ).model_dump(),
            }
        data = resp.json()
        if not data:
            return {
                "rows": [],
                "latest": None,
                "provenance": DataProvenance(
                    source_name="CFTC Socrata API (jun7-fc8e)",
                    instrument="COMEX_GOLD_COT",
                    status=DataStatus.UNAVAILABLE,
                    validation_result="Empty COT dataset returned",
                ).model_dump(),
            }

        parsed: List[Dict[str, Any]] = []
        for r in data:
            oi = int(float(r.get("open_interest_all", 0) or 0))
            nc_long = int(float(r.get("noncomm_positions_long_all", 0) or 0))
            nc_short = int(float(r.get("noncomm_positions_short_all", 0) or 0))
            c_long = int(float(r.get("comm_positions_long_all", 0) or 0))
            c_short = int(float(r.get("comm_positions_short_all", 0) or 0))
            parsed.append({
                "report_date": str(r.get("report_date_as_yyyy_mm_dd", ""))[:10],
                "market": r.get("market_and_exchange_names", ""),
                "open_interest": oi,
                "spec_long": nc_long,
                "spec_short": nc_short,
                "spec_net": nc_long - nc_short,
                "comm_long": c_long,
                "comm_short": c_short,
                "comm_net": c_long - c_short,
            })

        # Compute WoW deltas
        for i in range(len(parsed)):
            if i + 1 < len(parsed):
                parsed[i]["spec_net_wow"] = parsed[i]["spec_net"] - parsed[i + 1]["spec_net"]
                parsed[i]["oi_wow"] = parsed[i]["open_interest"] - parsed[i + 1]["open_interest"]
            else:
                parsed[i]["spec_net_wow"] = 0
                parsed[i]["oi_wow"] = 0

        latest = parsed[0]
        return {
            "rows": parsed,
            "latest": latest,
            "provenance": DataProvenance(
                source_name="CFTC Public Reporting (Socrata API)",
                instrument="COMEX Gold Futures COT (Legacy)",
                symbol_used="jun7-fc8e",
                market_type="FUTURES_EXCHANGE",
                timeframe="Weekly (Tue cutoff, Fri release)",
                status=DataStatus.HISTORICAL,
                data_timestamp=latest["report_date"],
                timezone="US/Eastern",
                delay_info="Weekly lag — NOT live intraday positioning",
                reliability="High (Official US Regulator)",
                validation_result=f"OK ({len(parsed)} weekly reports)",
                notes="Large Speculators (Non-Commercial) vs Commercial Hedgers. Separate from Spot XAUUSD.",
            ).model_dump(),
        }
    except Exception as exc:
        logger.warning("CFTC COT fetch error: %s", exc)
        return {
            "rows": [],
            "latest": None,
            "provenance": DataProvenance(
                source_name="CFTC Public Reporting (Socrata API)",
                instrument="COMEX Gold Futures COT",
                status=DataStatus.ERROR,
                validation_result=str(exc),
            ).model_dump(),
        }
