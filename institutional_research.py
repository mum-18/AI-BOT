"""
MacroPilot AI — Institutional Research, Multi-Asset COT & Strategy Playbook Engine.

Aggregates verified public institutional positioning across Forex & Commodities
from the official CFTC Socrata API (FREE, NO KEY) and documents executable
institutional playbooks used by the Auto-Scanner & Supervisor.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List

import requests
import streamlit as st

from data_engine import DataProvenance, DataStatus

logger = logging.getLogger("macropilot.institutional_research")

# Official CFTC contract name filters for major MacroPilot markets
CFTC_MARKETS: Dict[str, str] = {
    "GOLD (COMEX)": "GOLD - COMMODITY EXCHANGE",
    "SILVER (COMEX)": "SILVER - COMMODITY EXCHANGE",
    "WTI CRUDE (NYMEX)": "CRUDE OIL, LIGHT SWEET",
    "EUR FX (CME)": "EURO FX - CHICAGO MERCANTILE",
    "GBP FX (CME)": "BRITISH POUND",
    "JPY FX (CME)": "JAPANESE YEN",
}

INSTITUTIONAL_PLAYBOOKS: List[Dict[str, str]] = [
    {
        "code": "TREND_SMC_CONTINUATION",
        "name": "HTF Trend + LTF SMC Continuation",
        "conditions": "HTF BOS aligns with EMA20/50 trend; LTF retraces into Discount (BUY) or Premium (SELL) near unmitigated OB/FVG.",
        "trigger": "Momentum shift (RSI crossing 48–52 with trend) or LTF BOS in HTF direction.",
        "management": "1:2 R:R fixed TP; close 50% halfway at +2.0%–3.0% account profit & move SL to Break-Even (+buffer).",
    },
    {
        "code": "LIQUIDITY_SWEEP_MSS",
        "name": "Liquidity Sweep + Market Structure Shift (ICT)",
        "conditions": "Price sweeps prior SSL (for BUY) or BSL (for SELL) and closes back inside range with rejection wick.",
        "trigger": "Immediate LTF CHoCH/MSS candle confirming displacement away from swept liquidity.",
        "management": "SL beyond sweep extreme + 0.35×ATR; TP at opposing liquidity pool (minimum 1:2 R:R).",
    },
    {
        "code": "MACRO_REAL_YIELD_DIVERGENCE",
        "name": "Real Yield & Dollar Divergence (Gold Macro Play)",
        "conditions": "US 10Y Real Yield (DFII10) falling while Gold holds key HTF Demand/Order Block, or DXY losing momentum.",
        "trigger": "Cross-asset alignment confirmed with intermarket correlation & COT institutional tilt.",
        "management": "Scale risk conservatively around high-impact CPI/NFP/FOMC releases; enforce strict 1:2 R:R.",
    },
    {
        "code": "VOLUME_VALUE_AREA_ROTATION",
        "name": "Volume Profile POC / Value Area Rotation",
        "conditions": "Futures/proxy bar volume builds clear POC, VAH, VAL (transparently flagged as proxy volume, NOT global OTC DOM).",
        "trigger": "Rejection at VAL targeting POC/VAH (BUY) or rejection at VAH targeting POC/VAL (SELL).",
        "management": "Invalidation outside Value Area by 0.5×ATR; target opposing edge with minimum 1:2 R:R.",
    },
]


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_multi_asset_cot() -> Dict[str, Any]:
    """
    Fetch latest official weekly CFTC Legacy COT positioning across Gold, Silver,
    WTI Crude, EUR, GBP, and JPY futures (FREE, NO API KEY).
    """
    url = "https://publicreporting.cftc.gov/resource/jun7-fc8e.json"
    rows: List[Dict[str, Any]] = []

    for label, pattern in CFTC_MARKETS.items():
        try:
            params = {
                "$where": f"market_and_exchange_names like '%{pattern}%'",
                "$order": "report_date_as_yyyy_mm_dd DESC",
                "$limit": 2,
            }
            resp = requests.get(url, params=params, timeout=8, headers={"User-Agent": "MacroPilotAI/2.0"})
            if resp.status_code != 200:
                continue
            data = resp.json()
            if not data:
                continue
            cur = data[0]
            prev = data[1] if len(data) > 1 else cur
            nc_net_cur = int(float(cur.get("noncomm_positions_long_all", 0) or 0)) - int(float(cur.get("noncomm_positions_short_all", 0) or 0))
            nc_net_prev = int(float(prev.get("noncomm_positions_long_all", 0) or 0)) - int(float(prev.get("noncomm_positions_short_all", 0) or 0))
            c_net_cur = int(float(cur.get("comm_positions_long_all", 0) or 0)) - int(float(cur.get("comm_positions_short_all", 0) or 0))
            oi = int(float(cur.get("open_interest_all", 0) or 0))
            wow = nc_net_cur - nc_net_prev
            rows.append({
                "Market": label,
                "Report Date": str(cur.get("report_date_as_yyyy_mm_dd", ""))[:10],
                "Open Interest": oi,
                "Spec Net": nc_net_cur,
                "WoW Change": wow,
                "Commercial Net": c_net_cur,
                "Weekly Tilt": "BULLISH" if wow > 0 else ("BEARISH" if wow < 0 else "FLAT"),
            })
        except Exception as exc:
            logger.warning("Multi-asset COT error for %s: %s", label, exc)
            continue

    return {
        "rows": rows,
        "provenance": DataProvenance(
            source_name="CFTC Public Reporting (Socrata API)",
            instrument="MULTI_ASSET_COT",
            market_type="FUTURES_EXCHANGE",
            timeframe="Weekly (Tue cutoff, Fri release)",
            status=DataStatus.HISTORICAL if rows else DataStatus.UNAVAILABLE,
            data_timestamp=rows[0]["Report Date"] if rows else None,
            timezone="US/Eastern",
            delay_info="Weekly regulatory release — NOT live intraday positioning",
            reliability="High (Official US Regulator)",
            validation_result=f"OK ({len(rows)}/{len(CFTC_MARKETS)} contracts)",
        ).model_dump(),
    }


def get_institutional_playbooks() -> List[Dict[str, str]]:
    return INSTITUTIONAL_PLAYBOOKS