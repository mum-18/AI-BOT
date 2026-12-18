"""
MacroPilot AI — Economic Calendar & Event Reaction Engine.

Uses Finnhub Economic Calendar API when FINNHUB_API_KEY is configured.
Never scrapes ForexFactory, Investing.com, or TradingView in violation of ToS.
When no calendar API key is configured, returns UNAVAILABLE with direct manual links
to official/reference calendars (never fabricates actual/forecast figures).
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import requests
import streamlit as st

from data_engine import DataProvenance, DataStatus, get_secret

logger = logging.getLogger("macropilot.calendar_engine")

REFERENCE_CALENDARS: List[Dict[str, str]] = [
    {"name": "Federal Reserve FOMC Calendar", "url": "https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm", "type": "Official"},
    {"name": "US BLS Release Schedule", "url": "https://www.bls.gov/schedule/news_release/", "type": "Official"},
    {"name": "TradingView Economic Calendar", "url": "https://www.tradingview.com/economic-calendar/", "type": "Reference UI"},
    {"name": "Forex Factory Calendar", "url": "https://www.forexfactory.com/calendar", "type": "Reference UI"},
    {"name": "Investing.com Economic Calendar", "url": "https://www.investing.com/economic-calendar/", "type": "Reference UI"},
]

HIGH_IMPACT_KEYWORDS = ("CPI", "PCE", "NFP", "Nonfarm", "FOMC", "Fed", "Interest Rate", "PPI", "GDP", "Unemployment", "Retail Sales", "Jobless")


@st.cache_data(ttl=900, show_spinner=False)
def fetch_economic_calendar(days_ahead: int = 7, days_back: int = 3) -> Dict[str, Any]:
    """Fetch economic calendar events from Finnhub if API key is provided."""
    finnhub_key = get_secret("FINNHUB_API_KEY")
    now = datetime.now(timezone.utc)
    dt_from = (now - timedelta(days=days_back)).strftime("%Y-%m-%d")
    dt_to = (now + timedelta(days=days_ahead)).strftime("%Y-%m-%d")

    if not finnhub_key:
        return {
            "events": [],
            "high_impact_count": 0,
            "reference_links": REFERENCE_CALENDARS,
            "provenance": DataProvenance(
                source_name="Finnhub Economic Calendar API",
                instrument="MACRO_CALENDAR",
                market_type="MACRO_SERIES",
                timeframe=f"{dt_from} to {dt_to}",
                status=DataStatus.UNAVAILABLE,
                validation_result="FINNHUB_API_KEY not configured. No fabricated events generated.",
                notes="Configure FINNHUB_API_KEY in Streamlit secrets / Render env vars to enable live calendar feed.",
            ).model_dump(),
        }

    try:
        url = "https://finnhub.io/api/v1/calendar/economic"
        params = {"from": dt_from, "to": dt_to, "token": finnhub_key}
        resp = requests.get(url, params=params, timeout=12)
        if resp.status_code != 200:
            return {
                "events": [],
                "high_impact_count": 0,
                "reference_links": REFERENCE_CALENDARS,
                "provenance": DataProvenance(
                    source_name="Finnhub Economic Calendar API",
                    instrument="MACRO_CALENDAR",
                    status=DataStatus.ERROR,
                    validation_result=f"HTTP {resp.status_code}: {resp.text[:140]}",
                ).model_dump(),
            }
        raw = resp.json().get("economicCalendar", [])
        events: List[Dict[str, Any]] = []
        for ev in raw:
            country = str(ev.get("country", "")).upper()
            title = str(ev.get("event", ""))
            impact = str(ev.get("impact", "low")).lower()
            if country not in ("US", "EU", "GB", "JP", "CN", "CH"):
                continue
            if impact not in ("high", "medium") and not any(k.lower() in title.lower() for k in HIGH_IMPACT_KEYWORDS):
                continue
            actual = ev.get("actual")
            estimate = ev.get("estimate")
            prev = ev.get("prev")
            surprise = None
            try:
                if actual is not None and estimate is not None:
                    surprise = round(float(actual) - float(estimate), 4)
            except Exception:
                surprise = None
            events.append({
                "time_utc": ev.get("time", ""),
                "country": country,
                "event": title,
                "impact": impact.upper(),
                "actual": actual,
                "forecast": estimate,
                "previous": prev,
                "surprise": surprise,
                "unit": ev.get("unit", ""),
            })
        events.sort(key=lambda x: x["time_utc"], reverse=False)
        high_cnt = sum(1 for e in events if e["impact"] == "HIGH")
        return {
            "events": events[:40],
            "high_impact_count": high_cnt,
            "reference_links": REFERENCE_CALENDARS,
            "provenance": DataProvenance(
                source_name="Finnhub Economic Calendar API",
                instrument="MACRO_CALENDAR",
                market_type="MACRO_SERIES",
                timeframe=f"{dt_from} to {dt_to}",
                status=DataStatus.DELAYED,
                data_timestamp=now.isoformat(timespec="seconds"),
                timezone="UTC",
                delay_info="API snapshot (15m cache)",
                reliability="High",
                validation_result=f"OK ({len(events)} relevant events, {high_cnt} high impact)",
            ).model_dump(),
        }
    except Exception as exc:
        logger.warning("Calendar fetch error: %s", exc)
        return {
            "events": [],
            "high_impact_count": 0,
            "reference_links": REFERENCE_CALENDARS,
            "provenance": DataProvenance(
                source_name="Finnhub Economic Calendar API",
                instrument="MACRO_CALENDAR",
                status=DataStatus.ERROR,
                validation_result=str(exc),
            ).model_dump(),
        }


def analyze_event_reaction(df: pd.DataFrame, event_time_str: str, event_name: str, bars_window: int = 4) -> Dict[str, Any]:
    """
    Measure price reaction immediately before and after a timestamped economic release.
    Requires OHLC DataFrame with UTC DatetimeIndex.
    """
    if df.empty or not event_time_str:
        return {"status": "UNAVAILABLE", "reason": "Missing price bars or event timestamp"}
    try:
        evt_ts = pd.to_datetime(event_time_str, utc=True)
        idx = df.index
        pos = idx.searchsorted(evt_ts)
        if pos <= 1 or pos >= len(df) - 1:
            return {"status": "OUT_OF_RANGE", "reason": "Event timestamp outside loaded chart window"}

        pre_start = max(0, pos - bars_window)
        post_end = min(len(df), pos + bars_window + 1)

        pre_slice = df.iloc[pre_start:pos]
        post_slice = df.iloc[pos:post_end]

        pre_close = float(pre_slice["Close"].iloc[-1])
        pre_range_pct = float(((pre_slice["High"].max() - pre_slice["Low"].min()) / pre_close) * 100.0)
        post_close = float(post_slice["Close"].iloc[-1])
        post_high = float(post_slice["High"].max())
        post_low = float(post_slice["Low"].min())
        post_range_pct = float(((post_high - post_low) / pre_close) * 100.0)
        move_abs = post_close - pre_close
        move_pct = (move_abs / pre_close) * 100.0

        # Reaction persistence: compare initial release bar direction vs end-of-window direction
        first_bar_dir = np.sign(float(post_slice["Close"].iloc[0]) - pre_close)
        net_dir = np.sign(move_abs)
        persistence = "SUSTAINED" if first_bar_dir != 0 and first_bar_dir == net_dir else "REVERSED_OR_CHOPPY"

        return {
            "status": "OK",
            "event": event_name,
            "event_time_utc": evt_ts.isoformat(),
            "pre_price": round(pre_close, 4),
            "post_price": round(post_close, 4),
            "move_abs": round(move_abs, 4),
            "move_pct": round(move_pct, 3),
            "pre_volatility_pct": round(pre_range_pct, 3),
            "post_volatility_pct": round(post_range_pct, 3),
            "volatility_ratio": round(post_range_pct / max(pre_range_pct, 1e-6), 2),
            "direction": "BULLISH" if move_abs > 0 else "BEARISH" if move_abs < 0 else "FLAT",
            "persistence": persistence,
        }
    except Exception as exc:
        return {"status": "ERROR", "reason": str(exc)}
