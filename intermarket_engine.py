"""
MacroPilot AI — Intermarket Correlation Engine.

Computes rolling daily correlations between Gold (GC=F) and major macro drivers:
DXY, US10Y (^TNX), Silver (SI=F), WTI Crude (CL=F), S&P 500 (^GSPC), NASDAQ (^IXIC), VIX (^VIX), BTC-USD.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List

import pandas as pd
import streamlit as st

from data_engine import DataProvenance, DataStatus

try:
    import yfinance as yf
except Exception:
    yf = None

logger = logging.getLogger("macropilot.intermarket_engine")

CORR_TICKERS = {
    "Gold (GC=F)": "GC=F",
    "DXY": "DX-Y.NYB",
    "US10Y": "^TNX",
    "Silver": "SI=F",
    "WTI Oil": "CL=F",
    "S&P 500": "^GSPC",
    "NASDAQ": "^IXIC",
    "VIX": "^VIX",
    "EURUSD": "EURUSD=X",
    "USDJPY": "USDJPY=X",
    "BTC": "BTC-USD",
}


@st.cache_data(ttl=1800, show_spinner=False)
def compute_intermarket_matrix(period: str = "6mo", window: int = 30) -> Dict[str, Any]:
    """Download aligned daily closes and compute return correlation matrix vs Gold."""
    if yf is None:
        return {
            "matrix": pd.DataFrame(),
            "gold_correlations": {},
            "regime_notes": ["yfinance unavailable"],
            "provenance": DataProvenance(
                source_name="yfinance",
                instrument="INTERMARKET_BASKET",
                status=DataStatus.UNAVAILABLE,
            ).model_dump(),
        }
    try:
        raw = yf.download(
            list(CORR_TICKERS.values()),
            period=period,
            interval="1d",
            auto_adjust=True,
            progress=False,
        )
        if raw is None or raw.empty:
            raise ValueError("Empty intermarket download")

        closes = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw
        inv_map = {v: k for k, v in CORR_TICKERS.items()}
        closes = closes.rename(columns=inv_map).dropna(how="all")
        returns = closes.pct_change().dropna(how="all")

        recent_rets = returns.tail(window)
        corr_matrix = recent_rets.corr().round(3)

        gold_corrs: Dict[str, float] = {}
        if "Gold (GC=F)" in corr_matrix.columns:
            for col in corr_matrix.columns:
                if col != "Gold (GC=F)" and pd.notna(corr_matrix.loc["Gold (GC=F)", col]):
                    gold_corrs[col] = float(corr_matrix.loc["Gold (GC=F)", col])

        regime_notes: List[str] = []
        dxy_c = gold_corrs.get("DXY")
        if dxy_c is not None:
            if dxy_c < -0.3:
                regime_notes.append(f"Normal inverse Gold–DXY correlation ({dxy_c:+.2f}, {window}d).")
            elif dxy_c > 0.15:
                regime_notes.append(f"Regime divergence: Gold–DXY positively correlated ({dxy_c:+.2f}) — safe-haven bid overriding USD strength.")
            else:
                regime_notes.append(f"Weak Gold–DXY correlation ({dxy_c:+.2f}).")

        us10_c = gold_corrs.get("US10Y")
        if us10_c is not None:
            if us10_c < -0.25:
                regime_notes.append(f"Rates-sensitive regime: Gold–US10Y inverse ({us10_c:+.2f}).")
            else:
                regime_notes.append(f"Gold decoupling from nominal US10Y ({us10_c:+.2f}).")

        last_date = closes.index[-1].strftime("%Y-%m-%d") if not closes.empty else None
        return {
            "matrix": corr_matrix,
            "gold_correlations": gold_corrs,
            "regime_notes": regime_notes,
            "window_days": window,
            "provenance": DataProvenance(
                source_name="yfinance Daily Basket",
                instrument="INTERMARKET_BASKET",
                market_type="CROSS_ASSET",
                timeframe="1d",
                status=DataStatus.DELAYED,
                data_timestamp=last_date,
                timezone="UTC",
                delay_info="Daily close alignment (30m cache)",
                reliability="Medium",
                validation_result=f"OK ({len(corr_matrix)} assets)",
            ).model_dump(),
        }
    except Exception as exc:
        logger.warning("Intermarket error: %s", exc)
        return {
            "matrix": pd.DataFrame(),
            "gold_correlations": {},
            "regime_notes": [f"Error: {exc}"],
            "provenance": DataProvenance(
                source_name="yfinance Daily Basket",
                instrument="INTERMARKET_BASKET",
                status=DataStatus.ERROR,
                validation_result=str(exc),
            ).model_dump(),
        }
