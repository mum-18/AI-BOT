"""
MacroPilot AI — Resilient Official Macroeconomic Data Engine.

Multi-tier fallback architecture so Render cloud deployments NEVER show all UNAVAILABLE:
1. Official FRED JSON API (when FRED_API_KEY is configured)
2. Official U.S. Treasury Daily Yield Curve CSV & Real Yield Curve CSV (FREE, NO KEY, reliable on Render)
   -> Provides real US 10Y (DGS10), US 2Y (DGS2), US 10Y Real Yield (DFII10),
      plus computed 10Y-2Y spread (T10Y2Y) and 10Y Breakeven Inflation (T10YIE = DGS10 - DFII10).
3. Yahoo Finance Treasury Indices (^TNX, ^FVX, ^TYX, ^IRX) fallback (FREE, NO KEY, reliable on Render).
4. FRED Public CSV fallback (short timeout so blocked cloud IPs don't stall).
5. U.S. Treasury Fiscal Data API (Debt to Penny & Avg Interest Rates — FREE, NO KEY).
"""

from __future__ import annotations

import io
import logging
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

import pandas as pd
import requests
import streamlit as st

from data_engine import DataProvenance, DataStatus, get_secret

try:
    import yfinance as yf
except Exception:
    yf = None

logger = logging.getLogger("macropilot.macro_engine")

FRED_SERIES_MAP: Dict[str, Dict[str, str]] = {
    "DGS10": {"name": "US 10Y Treasury Yield (%)", "freq": "Daily", "gold_relation": "Inverse"},
    "DGS2": {"name": "US 2Y Treasury Yield (%)", "freq": "Daily", "gold_relation": "Inverse"},
    "DFII10": {"name": "US 10Y Real Yield / TIPS (%)", "freq": "Daily", "gold_relation": "Strong Inverse"},
    "T10YIE": {"name": "10Y Breakeven Inflation (%)", "freq": "Daily", "gold_relation": "Supportive"},
    "T10Y2Y": {"name": "10Y-2Y Yield Curve Spread (%)", "freq": "Daily", "gold_relation": "Recession/Macro Gauge"},
    "FEDFUNDS": {"name": "Fed Funds / 13W Bill Proxy (%)", "freq": "Daily/Monthly", "gold_relation": "Inverse"},
}

HTTP_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36",
    "Accept": "text/csv,application/json,*/*",
}


def _package_series(
    series_id: str,
    meta: Dict[str, str],
    df: pd.DataFrame,
    source: str,
    status: DataStatus,
    note: str = "",
) -> Dict[str, Any]:
    latest = float(df["value"].iloc[-1])
    prev = float(df["value"].iloc[-2]) if len(df) >= 2 else latest
    last_date = df.index[-1].strftime("%Y-%m-%d")
    return {
        "series_id": series_id,
        "name": meta["name"],
        "latest": round(latest, 4),
        "previous": round(prev, 4),
        "delta": round(latest - prev, 4),
        "gold_relation": meta["gold_relation"],
        "history": df,
        "provenance": DataProvenance(
            source_name=source,
            instrument=series_id,
            symbol_used=series_id,
            market_type="MACRO_SERIES",
            timeframe=meta["freq"],
            status=status,
            data_timestamp=last_date,
            timezone="US/Eastern",
            delay_info="Official daily/monthly release",
            reliability="High (Official)" if "FRED" in source or "Treasury" in source else "Medium (Market Proxy)",
            validation_result=f"OK ({len(df)} obs)",
            notes=note,
        ).model_dump(),
    }


def _unavailable_series(series_id: str, reason: str = "Unavailable") -> Dict[str, Any]:
    meta = FRED_SERIES_MAP.get(series_id, {"name": series_id, "freq": "Unknown", "gold_relation": "N/A"})
    return {
        "series_id": series_id,
        "name": meta["name"],
        "latest": None,
        "previous": None,
        "delta": None,
        "gold_relation": meta["gold_relation"],
        "history": pd.DataFrame(),
        "provenance": DataProvenance(
            source_name="Macro Data Engine",
            instrument=series_id,
            symbol_used=series_id,
            market_type="MACRO_SERIES",
            timeframe=meta["freq"],
            status=DataStatus.UNAVAILABLE,
            validation_result=reason,
        ).model_dump(),
    }


def _fetch_fred_json(series_id: str, fred_key: str, lookback_days: int = 180) -> Optional[Dict[str, Any]]:
    meta = FRED_SERIES_MAP.get(series_id, {"name": series_id, "freq": "Daily", "gold_relation": "N/A"})
    start_date = (datetime.now(timezone.utc) - timedelta(days=lookback_days)).strftime("%Y-%m-%d")
    try:
        url = "https://api.fred.stlouisfed.org/fred/series/observations"
        params = {
            "series_id": series_id,
            "api_key": fred_key,
            "file_type": "json",
            "observation_start": start_date,
        }
        resp = requests.get(url, params=params, timeout=8, headers=HTTP_HEADERS)
        if resp.status_code != 200:
            return None
        obs = resp.json().get("observations", [])
        rows = [
            {"date": pd.to_datetime(o["date"]), "value": float(o["value"])}
            for o in obs
            if o.get("value") not in (".", "", None)
        ]
        if not rows:
            return None
        df = pd.DataFrame(rows).set_index("date").sort_index()
        return _package_series(series_id, meta, df, "FRED Official API", DataStatus.HISTORICAL)
    except Exception as exc:
        logger.warning("FRED JSON API error for %s: %s", series_id, exc)
        return None


def _fetch_fred_csv(series_id: str, lookback_days: int = 180) -> Optional[Dict[str, Any]]:
    meta = FRED_SERIES_MAP.get(series_id, {"name": series_id, "freq": "Daily", "gold_relation": "N/A"})
    start_date = (datetime.now(timezone.utc) - timedelta(days=lookback_days)).strftime("%Y-%m-%d")
    try:
        csv_url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
        resp = requests.get(csv_url, timeout=6, headers=HTTP_HEADERS)
        if resp.status_code != 200 or "," not in resp.text[:100]:
            return None
        df = pd.read_csv(io.StringIO(resp.text))
        date_col, val_col = df.columns[0], df.columns[1]
        df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
        df[val_col] = pd.to_numeric(df[val_col], errors="coerce")
        df = df.dropna().rename(columns={date_col: "date", val_col: "value"}).set_index("date").sort_index()
        df = df[df.index >= pd.to_datetime(start_date)]
        if df.empty:
            return None
        return _package_series(series_id, meta, df, "FRED Public CSV", DataStatus.DELAYED)
    except Exception as exc:
        logger.warning("FRED CSV error for %s: %s", series_id, exc)
        return None


@st.cache_data(ttl=1800, show_spinner=False)
def _fetch_treasury_yield_curve_csv() -> Dict[str, pd.DataFrame]:
    """
    Fetch official U.S. Treasury nominal & real yield curve CSVs (NO API KEY).
    Works reliably on Render cloud containers.
    """
    year = datetime.now(timezone.utc).year
    out: Dict[str, pd.DataFrame] = {}

    urls = {
        "nominal": (
            f"https://home.treasury.gov/resource-center/data-chart-center/interest-rates/"
            f"daily-treasury-rates.csv/{year}/all?type=daily_treasury_yield_curve"
            f"&field_tdr_date_value={year}&page&_format=csv"
        ),
        "real": (
            f"https://home.treasury.gov/resource-center/data-chart-center/interest-rates/"
            f"daily-treasury-rates.csv/{year}/all?type=daily_treasury_real_yield_curve"
            f"&field_tdr_date_value={year}&page&_format=csv"
        ),
    }

    for kind, url in urls.items():
        try:
            resp = requests.get(url, timeout=10, headers=HTTP_HEADERS)
            if resp.status_code == 200 and "Date" in resp.text[:120]:
                df = pd.read_csv(io.StringIO(resp.text))
                df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
                df = df.dropna(subset=["Date"]).set_index("Date").sort_index()
                if not df.empty:
                    out[kind] = df
        except Exception as exc:
            logger.warning("US Treasury %s CSV error: %s", kind, exc)

    return out


def _fetch_yf_yield_series(yf_symbol: str, series_id: str, label: str) -> Optional[Dict[str, Any]]:
    if yf is None:
        return None
    meta = FRED_SERIES_MAP.get(series_id, {"name": label, "freq": "Daily", "gold_relation": "Inverse"})
    try:
        t = yf.Ticker(yf_symbol)
        hist = t.history(period="3mo", interval="1d", auto_adjust=False)
        if hist is None or hist.empty:
            return None
        if isinstance(hist.columns, pd.MultiIndex):
            hist.columns = [c[0] for c in hist.columns]
        closes = pd.to_numeric(hist["Close"], errors="coerce").dropna()
        if closes.empty:
            return None
        df = pd.DataFrame({"value": closes.values}, index=pd.to_datetime(closes.index).tz_localize(None))
        return _package_series(
            series_id,
            meta,
            df,
            f"yfinance ({yf_symbol})",
            DataStatus.DELAYED,
            note=f"Market-traded yield proxy ({label}) used because FRED was unavailable.",
        )
    except Exception as exc:
        logger.warning("yfinance yield fallback error for %s: %s", yf_symbol, exc)
        return None


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_fred_series(series_id: str, lookback_days: int = 180) -> Dict[str, Any]:
    """Fetch a single series using FRED JSON API -> FRED CSV fallback."""
    fred_key = get_secret("FRED_API_KEY")
    if fred_key:
        res = _fetch_fred_json(series_id, fred_key, lookback_days)
        if res:
            return res
    res = _fetch_fred_csv(series_id, lookback_days)
    if res:
        return res
    return _unavailable_series(series_id, "FRED unreachable (set FRED_API_KEY or use Treasury/yfinance fallback)")


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_treasury_fiscal_snapshot() -> Dict[str, Any]:
    """Fetch Debt to the Penny and Avg Interest Rates from official US Treasury Fiscal Data API (no key)."""
    base = "https://api.fiscaldata.treasury.gov/services/api/fiscal_service"
    result: Dict[str, Any] = {
        "debt_to_penny": None,
        "avg_interest_rates": [],
        "provenance": DataProvenance(
            source_name="US Treasury Fiscal Data API",
            instrument="US_TREASURY_FISCAL",
            market_type="MACRO_SERIES",
            timeframe="Daily/Monthly",
            status=DataStatus.UNAVAILABLE,
        ).model_dump(),
    }
    try:
        r_debt = requests.get(
            f"{base}/v2/accounting/od/debt_to_penny?sort=-record_date&page[size]=5",
            timeout=10,
        )
        if r_debt.status_code == 200:
            data = r_debt.json().get("data", [])
            if data:
                latest = data[0]
                result["debt_to_penny"] = {
                    "record_date": latest.get("record_date"),
                    "total_public_debt_usd": float(latest.get("tot_pub_debt_out_amt", 0.0)),
                }
        r_rates = requests.get(
            f"{base}/v2/accounting/od/avg_interest_rates?sort=-record_date&page[size]=10",
            timeout=10,
        )
        if r_rates.status_code == 200:
            rows = r_rates.json().get("data", [])
            result["avg_interest_rates"] = [
                {
                    "date": row.get("record_date"),
                    "security": row.get("security_desc"),
                    "rate_pct": float(row["avg_interest_rate_amt"]) if row.get("avg_interest_rate_amt") else None,
                }
                for row in rows[:6]
            ]
        if result["debt_to_penny"] or result["avg_interest_rates"]:
            result["provenance"] = DataProvenance(
                source_name="US Treasury Fiscal Data API",
                instrument="US_TREASURY_FISCAL",
                market_type="MACRO_SERIES",
                timeframe="Daily/Monthly",
                status=DataStatus.DELAYED,
                data_timestamp=(result["debt_to_penny"] or {}).get("record_date"),
                timezone="US/Eastern",
                delay_info="Official Treasury release",
                reliability="High (Official)",
                validation_result="OK",
            ).model_dump()
    except Exception as exc:
        logger.warning("Treasury Fiscal API error: %s", exc)
        result["provenance"]["status"] = DataStatus.ERROR.value
        result["provenance"]["validation_result"] = str(exc)
    return result


def _extract_treasury_col(df: pd.DataFrame, col_candidates: List[str], series_id: str, source_label: str) -> Optional[Dict[str, Any]]:
    meta = FRED_SERIES_MAP[series_id]
    for c in col_candidates:
        if c in df.columns:
            s = pd.to_numeric(df[c], errors="coerce").dropna()
            if not s.empty:
                sdf = pd.DataFrame({"value": s.values}, index=s.index)
                return _package_series(series_id, meta, sdf, source_label, DataStatus.DELAYED)
    return None


@st.cache_data(ttl=1200, show_spinner=False)
def build_macro_dashboard_bundle() -> Dict[str, Any]:
    """
    Retrieve core macro series with multi-tier fallback:
    FRED API -> US Treasury Official Daily Yield Curve CSV -> yfinance -> FRED CSV.
    Guarantees live/delayed macro visibility on Render even without FRED_API_KEY.
    """
    keys = ["DGS10", "DGS2", "DFII10", "T10YIE", "T10Y2Y", "FEDFUNDS"]
    series: Dict[str, Dict[str, Any]] = {}

    fred_key = get_secret("FRED_API_KEY")
    if fred_key:
        for k in keys:
            res = _fetch_fred_json(k, fred_key)
            if res:
                series[k] = res

    # Tier 2: Official US Treasury Yield Curve CSV (no key, very fast on Render)
    missing = [k for k in keys if k not in series]
    if missing:
        tr_csv = _fetch_treasury_yield_curve_csv()
        nom_df = tr_csv.get("nominal", pd.DataFrame())
        real_df = tr_csv.get("real", pd.DataFrame())

        if "DGS10" not in series and not nom_df.empty:
            r = _extract_treasury_col(nom_df, ["10 Yr", "10 Year"], "DGS10", "US Treasury Daily Curve CSV")
            if r:
                series["DGS10"] = r
        if "DGS2" not in series and not nom_df.empty:
            r = _extract_treasury_col(nom_df, ["2 Yr", "2 Year"], "DGS2", "US Treasury Daily Curve CSV")
            if r:
                series["DGS2"] = r
        if "FEDFUNDS" not in series and not nom_df.empty:
            r = _extract_treasury_col(nom_df, ["1 Mo", "3 Mo", "2 Mo"], "FEDFUNDS", "US Treasury 1M-3M T-Bill Proxy")
            if r:
                r["provenance"]["notes"] = "Short-term Treasury Bill proxy for Effective Fed Funds policy level."
                series["FEDFUNDS"] = r
        if "DFII10" not in series and not real_df.empty:
            r = _extract_treasury_col(real_df, ["10 YR", "10 Yr", "10 Year"], "DFII10", "US Treasury Real Yield CSV")
            if r:
                series["DFII10"] = r

    # Tier 3: yfinance market-traded Treasury proxies (works even if home.treasury.gov throttles)
    if "DGS10" not in series:
        r = _fetch_yf_yield_series("^TNX", "DGS10", "CBOE 10Y Yield")
        if r:
            series["DGS10"] = r
    if "DGS2" not in series:
        r = _fetch_yf_yield_series("^FVX", "DGS2", "CBOE 5Y Yield Proxy (2Y unavailable)")
        if r:
            series["DGS2"] = r
    if "FEDFUNDS" not in series:
        r = _fetch_yf_yield_series("^IRX", "FEDFUNDS", "13W T-Bill Yield Proxy")
        if r:
            series["FEDFUNDS"] = r

    # Tier 4: FRED Public CSV only for still-missing series
    for k in keys:
        if k not in series:
            r = _fetch_fred_csv(k)
            if r:
                series[k] = r

    # Compute exact derived series when base curves exist
    if "T10Y2Y" not in series and "DGS10" in series and "DGS2" in series:
        h10 = series["DGS10"]["history"]
        h2 = series["DGS2"]["history"]
        if not h10.empty and not h2.empty:
            merged = h10.join(h2, lsuffix="_10", rsuffix="_2", how="inner")
            if not merged.empty:
                spread_df = pd.DataFrame({"value": merged["value_10"] - merged["value_2"]}, index=merged.index)
                series["T10Y2Y"] = _package_series(
                    "T10Y2Y",
                    FRED_SERIES_MAP["T10Y2Y"],
                    spread_df,
                    "Computed (US10Y − US2Y)",
                    DataStatus.ESTIMATED,
                )

    if "T10YIE" not in series and "DGS10" in series and "DFII10" in series:
        h10 = series["DGS10"]["history"]
        hr = series["DFII10"]["history"]
        if not h10.empty and not hr.empty:
            merged = h10.join(hr, lsuffix="_nom", rsuffix="_real", how="inner")
            if not merged.empty:
                be_df = pd.DataFrame({"value": merged["value_nom"] - merged["value_real"]}, index=merged.index)
                series["T10YIE"] = _package_series(
                    "T10YIE",
                    FRED_SERIES_MAP["T10YIE"],
                    be_df,
                    "Computed (Nominal 10Y − Real 10Y)",
                    DataStatus.ESTIMATED,
                )

    # Ensure every expected key exists cleanly
    for k in keys:
        if k not in series:
            series[k] = _unavailable_series(k, "All free sources unreachable")

    treasury = fetch_treasury_fiscal_snapshot()

    # Quantitative macro score for Gold (-100 bearish to +100 bullish)
    score = 0
    drivers: List[str] = []

    real_yield = series["DFII10"]
    if real_yield["delta"] is not None:
        if real_yield["delta"] < -0.01:
            score += 30
            drivers.append(f"Falling 10Y Real Yield ({real_yield['latest']:.2f}%, {real_yield['delta']:+.2f}%) supports Gold.")
        elif real_yield["delta"] > 0.01:
            score -= 30
            drivers.append(f"Rising 10Y Real Yield ({real_yield['latest']:.2f}%, {real_yield['delta']:+.2f}%) pressures Gold.")
        else:
            drivers.append(f"Flat 10Y Real Yield ({real_yield['latest']:.2f}%) — neutral real-rate impulse.")

    dgs10 = series["DGS10"]
    if dgs10["delta"] is not None:
        if dgs10["delta"] < -0.02:
            score += 22
            drivers.append(f"US 10Y yield easing ({dgs10['latest']:.2f}%, {dgs10['delta']:+.2f}%) — bullish tailwind for Gold.")
        elif dgs10["delta"] > 0.02:
            score -= 22
            drivers.append(f"US 10Y yield rising ({dgs10['latest']:.2f}%, {dgs10['delta']:+.2f}%) — headwind for Gold.")
        else:
            drivers.append(f"US 10Y yield steady ({dgs10['latest']:.2f}%).")

    be = series["T10YIE"]
    if be["delta"] is not None:
        if be["delta"] > 0.01:
            score += 15
            drivers.append(f"Rising 10Y breakeven inflation ({be['latest']:.2f}%) supports Gold hedge demand.")
        elif be["delta"] < -0.01:
            score -= 10
            drivers.append(f"Cooling inflation expectations ({be['latest']:.2f}%).")

    curve = series["T10Y2Y"]
    if curve["latest"] is not None:
        if curve["latest"] < 0:
            score += 10
            drivers.append(f"Inverted yield curve ({curve['latest']:.2f}%) signals macro stress / safe-haven bid.")
        else:
            drivers.append(f"Positive yield curve slope ({curve['latest']:.2f}%).")

    available_count = sum(1 for s in series.values() if s["latest"] is not None)
    if available_count == 0:
        bias = "UNAVAILABLE"
    elif score >= 18:
        bias = "BULLISH_GOLD"
    elif score <= -18:
        bias = "BEARISH_GOLD"
    else:
        bias = "NEUTRAL"

    return {
        "series": series,
        "treasury": treasury,
        "gold_macro_score": max(-100, min(100, score)),
        "gold_macro_bias": bias,
        "drivers": drivers,
        "available_series": available_count,
        "total_series": len(series),
    }