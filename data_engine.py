"""
MacroPilot AI — Market Data Engine, Provenance Schemas & Resource Registry.

Strictly separates Spot XAUUSD from COMEX Gold Futures (GC=F), tracks data
status (LIVE, DELAYED, CACHED, HISTORICAL, ESTIMATED, UNAVAILABLE, ERROR),
and validates every free data source before consumption.
"""

from __future__ import annotations

import logging
import os
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests
import streamlit as st
from pydantic import BaseModel, Field

logger = logging.getLogger("macropilot.data_engine")

# Optional MT5 import (Windows only — never breaks Linux/Render deployments)
try:
    import MetaTrader5 as mt5  # type: ignore

    MT5_AVAILABLE = True
except Exception:
    mt5 = None
    MT5_AVAILABLE = False

try:
    import yfinance as yf

    YFINANCE_AVAILABLE = True
except Exception:
    yf = None
    YFINANCE_AVAILABLE = False


# ---------------------------------------------------------------------------
# Data Quality & Provenance Models
# ---------------------------------------------------------------------------

class DataStatus(str, Enum):
    LIVE = "LIVE"
    DELAYED = "DELAYED"
    CACHED = "CACHED"
    HISTORICAL = "HISTORICAL"
    ESTIMATED = "ESTIMATED"
    UNAVAILABLE = "UNAVAILABLE"
    ERROR = "ERROR"


class DataProvenance(BaseModel):
    source_name: str
    instrument: str
    symbol_used: str = ""
    market_type: str = "UNSPECIFIED"  # SPOT_OTC, FUTURES_EXCHANGE, INDEX_PROXY, MACRO_SERIES
    timeframe: str = "N/A"
    status: DataStatus = DataStatus.UNAVAILABLE
    data_timestamp: Optional[str] = None
    last_updated_utc: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds")
    )
    timezone: str = "UTC"
    delay_info: str = "Unknown"
    reliability: str = "Medium"
    validation_result: str = "Unvalidated"
    notes: str = ""


class MarketSnapshot(BaseModel):
    instrument: str
    display_name: str
    symbol_used: str
    market_type: str
    timeframe: str
    last_price: Optional[float] = None
    prev_close: Optional[float] = None
    change_abs: Optional[float] = None
    change_pct: Optional[float] = None
    high_24h: Optional[float] = None
    low_24h: Optional[float] = None
    volume_last: Optional[float] = None
    bar_count: int = 0
    provenance: DataProvenance


# ---------------------------------------------------------------------------
# Instrument Catalog (explicit separation between Spot & Futures proxies)
# ---------------------------------------------------------------------------

INSTRUMENT_MAP: Dict[str, Dict[str, Any]] = {
    "XAUUSD (COMEX Proxy GC=F)": {
        "display_name": "Gold Futures (COMEX GC=F — proxy for XAUUSD)",
        "yf_symbol": "GC=F",
        "twelvedata_symbol": "XAU/USD",
        "finnhub_symbol": "OANDA:XAU_USD",
        "mt5_symbol": "XAUUSD",
        "market_type": "FUTURES_EXCHANGE",
        "spot_warning": "yfinance provides COMEX GC=F futures (basis spread vs OTC Spot XAUUSD). Connect MT5 Demo or TwelveData/Finnhub API for Spot XAUUSD.",
        "pip_size": 0.1,
        "contract_size": 100.0,
        "category": "Metals",
    },
    "XAGUSD (Silver SI=F)": {
        "display_name": "Silver Futures (COMEX SI=F)",
        "yf_symbol": "SI=F",
        "twelvedata_symbol": "XAG/USD",
        "finnhub_symbol": "OANDA:XAG_USD",
        "mt5_symbol": "XAGUSD",
        "market_type": "FUTURES_EXCHANGE",
        "spot_warning": "COMEX Silver futures proxy.",
        "pip_size": 0.01,
        "contract_size": 5000.0,
        "category": "Metals",
    },
    "EURUSD": {
        "display_name": "EUR/USD Spot FX",
        "yf_symbol": "EURUSD=X",
        "twelvedata_symbol": "EUR/USD",
        "finnhub_symbol": "OANDA:EUR_USD",
        "mt5_symbol": "EURUSD",
        "market_type": "SPOT_OTC",
        "spot_warning": "OTC spot FX has no consolidated global order book; volume is broker/feed-specific.",
        "pip_size": 0.0001,
        "contract_size": 100000.0,
        "category": "Forex",
    },
    "GBPUSD": {
        "display_name": "GBP/USD Spot FX",
        "yf_symbol": "GBPUSD=X",
        "twelvedata_symbol": "GBP/USD",
        "finnhub_symbol": "OANDA:GBP_USD",
        "mt5_symbol": "GBPUSD",
        "market_type": "SPOT_OTC",
        "spot_warning": "OTC spot FX has no consolidated global order book.",
        "pip_size": 0.0001,
        "contract_size": 100000.0,
        "category": "Forex",
    },
    "USDJPY": {
        "display_name": "USD/JPY Spot FX",
        "yf_symbol": "USDJPY=X",
        "twelvedata_symbol": "USD/JPY",
        "finnhub_symbol": "OANDA:USD_JPY",
        "mt5_symbol": "USDJPY",
        "market_type": "SPOT_OTC",
        "spot_warning": "OTC spot FX has no consolidated global order book.",
        "pip_size": 0.01,
        "contract_size": 100000.0,
        "category": "Forex",
    },
    "DXY (Dollar Index)": {
        "display_name": "US Dollar Index (ICE DX-Y.NYB)",
        "yf_symbol": "DX-Y.NYB",
        "twelvedata_symbol": "DXY",
        "finnhub_symbol": "",
        "mt5_symbol": "USDX",
        "market_type": "INDEX_PROXY",
        "spot_warning": "ICE US Dollar Index delayed feed.",
        "pip_size": 0.01,
        "contract_size": 1000.0,
        "category": "Macro",
    },
    "US10Y Yield": {
        "display_name": "US 10Y Treasury Yield (^TNX)",
        "yf_symbol": "^TNX",
        "twelvedata_symbol": "",
        "finnhub_symbol": "",
        "mt5_symbol": "",
        "market_type": "INDEX_PROXY",
        "spot_warning": "CBOE 10-Year Treasury Note Yield index.",
        "pip_size": 0.01,
        "contract_size": 1.0,
        "category": "Bonds",
    },
    "WTI Crude Oil": {
        "display_name": "WTI Crude Oil Futures (CL=F)",
        "yf_symbol": "CL=F",
        "twelvedata_symbol": "WTI/USD",
        "finnhub_symbol": "OANDA:WTICO_USD",
        "mt5_symbol": "USOIL",
        "market_type": "FUTURES_EXCHANGE",
        "spot_warning": "NYMEX WTI futures proxy.",
        "pip_size": 0.01,
        "contract_size": 1000.0,
        "category": "Energy",
    },
    "S&P 500": {
        "display_name": "S&P 500 Index (^GSPC)",
        "yf_symbol": "^GSPC",
        "twelvedata_symbol": "SPX",
        "finnhub_symbol": "OANDA:SPX500_USD",
        "mt5_symbol": "US500",
        "market_type": "INDEX_PROXY",
        "spot_warning": "Cash index (delayed).",
        "pip_size": 0.1,
        "contract_size": 1.0,
        "category": "Indices",
    },
    "NASDAQ 100": {
        "display_name": "NASDAQ Composite (^IXIC)",
        "yf_symbol": "^IXIC",
        "twelvedata_symbol": "IXIC",
        "finnhub_symbol": "OANDA:NAS100_USD",
        "mt5_symbol": "USTEC",
        "market_type": "INDEX_PROXY",
        "spot_warning": "Cash index (delayed).",
        "pip_size": 0.1,
        "contract_size": 1.0,
        "category": "Indices",
    },
    "VIX": {
        "display_name": "CBOE Volatility Index (^VIX)",
        "yf_symbol": "^VIX",
        "twelvedata_symbol": "VIX",
        "finnhub_symbol": "",
        "mt5_symbol": "VIX",
        "market_type": "INDEX_PROXY",
        "spot_warning": "Equity implied volatility index — do not confuse with Gold GVZ.",
        "pip_size": 0.01,
        "contract_size": 1.0,
        "category": "Volatility",
    },
    "BTCUSD": {
        "display_name": "Bitcoin / USD (BTC-USD)",
        "yf_symbol": "BTC-USD",
        "twelvedata_symbol": "BTC/USD",
        "finnhub_symbol": "BINANCE:BTCUSDT",
        "mt5_symbol": "BTCUSD",
        "market_type": "SPOT_OTC",
        "spot_warning": "Aggregated crypto spot feed.",
        "pip_size": 1.0,
        "contract_size": 1.0,
        "category": "Crypto",
    },
}

TIMEFRAME_CONFIG: Dict[str, Dict[str, str]] = {
    "15m": {"yf_interval": "15m", "yf_period": "1mo", "td_interval": "15min"},
    "1h": {"yf_interval": "60m", "yf_period": "3mo", "td_interval": "1h"},
    "4h": {"yf_interval": "60m", "yf_period": "6mo", "td_interval": "4h"},  # resampled from 1h if via yf
    "1d": {"yf_interval": "1d", "yf_period": "2y", "td_interval": "1day"},
    "1wk": {"yf_interval": "1wk", "yf_period": "5y", "td_interval": "1week"},
}


# ---------------------------------------------------------------------------
# Resource Registry (Audited transparency on APIs vs non-API websites)
# ---------------------------------------------------------------------------

RESOURCE_REGISTRY: List[Dict[str, str]] = [
    {
        "name": "yfinance (Yahoo Finance)",
        "url": "https://github.com/ranaroussi/yfinance",
        "category": "Market Prices & Historical",
        "instruments": "GC=F, SI=F, EURUSD=X, DX-Y.NYB, ^TNX, CL=F, ^GSPC, BTC-USD",
        "api": "Unofficial Python wrapper (No key)",
        "free_limits": "Rate-limited by Yahoo; no SLA; delayed/best-effort",
        "frequency": "Intraday 15m/1h/1d (delayed)",
        "reliability": "Medium",
        "status": "INTEGRATED",
    },
    {
        "name": "FRED API (St. Louis Fed)",
        "url": "https://fred.stlouisfed.org/docs/api/fred/",
        "category": "Official Macro & Yields",
        "instruments": "DGS10, DGS2, DFII10, T10YIE, FEDFUNDS, CPIAUCSL, PCEPI, PAYEMS",
        "api": "Official REST API (Free key; CSV fallback no key)",
        "free_limits": "120 req/min with free key",
        "frequency": "Daily / Monthly (official release schedule)",
        "reliability": "High (Official)",
        "status": "INTEGRATED",
    },
    {
        "name": "US Treasury Fiscal Data API",
        "url": "https://fiscaldata.treasury.gov/api-documentation/",
        "category": "Official Government Data",
        "instruments": "Avg Interest Rates, Debt to Penny, Exchange Rates, Auctions",
        "api": "Official REST API (No key required)",
        "free_limits": "Public unrestricted federal API",
        "frequency": "Daily / Monthly",
        "reliability": "High (Official)",
        "status": "INTEGRATED",
    },
    {
        "name": "CFTC Public Reporting (Socrata API)",
        "url": "https://publicreporting.cftc.gov/",
        "category": "Institutional Positioning (COT)",
        "instruments": "COMEX Gold, Silver, WTI, FX Futures, S&P 500, Treasuries",
        "api": "Official SODA REST API (No key required)",
        "free_limits": "Public (optional app token for higher throughput)",
        "frequency": "Weekly (Tuesday cutoff, released Friday afternoon ET)",
        "reliability": "High (Official)",
        "status": "INTEGRATED",
    },
    {
        "name": "GDELT 2.0 Doc API",
        "url": "https://www.gdeltproject.org/",
        "category": "News & Geopolitical Intelligence",
        "instruments": "Global macro, gold, Fed, sanctions, conflicts, central banks",
        "api": "Public REST API (No key required)",
        "free_limits": "Rate-limited best-effort public endpoint",
        "frequency": "~15 min updates",
        "reliability": "Medium",
        "status": "INTEGRATED",
    },
    {
        "name": "Finnhub API",
        "url": "https://finnhub.io/docs/api",
        "category": "Prices, News & Economic Calendar",
        "instruments": "FX, Crypto, News, Economic Calendar (free tier varies)",
        "api": "Official REST API (Free API key required)",
        "free_limits": "60 calls/min free tier",
        "frequency": "Real-time / Near real-time",
        "reliability": "High",
        "status": "OPTIONAL_KEY",
    },
    {
        "name": "Twelve Data API",
        "url": "https://twelvedata.com/",
        "category": "Spot XAU/USD & FX Prices",
        "instruments": "XAU/USD, EUR/USD, GBP/USD, USD/JPY, Metals, Crypto",
        "api": "Official REST API (Free API key required)",
        "free_limits": "800 credits/day, 8 req/min free tier",
        "frequency": "1min–1day (low latency)",
        "reliability": "High",
        "status": "OPTIONAL_KEY",
    },
    {
        "name": "Alpha Vantage API",
        "url": "https://www.alphavantage.co/documentation/",
        "category": "Macro, FX & News Sentiment",
        "instruments": "FX, Commodities, News & Sentiment",
        "api": "Official REST API (Free API key required)",
        "free_limits": "25 requests/day free tier",
        "frequency": "Delayed/Daily",
        "reliability": "High",
        "status": "OPTIONAL_KEY",
    },
    {
        "name": "MetaTrader 5 (Python API)",
        "url": "https://www.metatrader5.com/en/terminal/help",
        "category": "Broker Demo Data & Execution",
        "instruments": "Broker-specific Spot XAUUSD, FX, Indices",
        "api": "Local Windows Terminal IPC (Not available on Linux/Render)",
        "free_limits": "Broker demo account required",
        "frequency": "Real-time broker ticks (not global DOM)",
        "reliability": "High (Local Windows)",
        "status": "LOCAL_DEMO_ONLY",
    },
    {
        "name": "CME Group Gold Options / GEX",
        "url": "https://www.cmegroup.com/markets/metals/precious/gold.quotes.options.html",
        "category": "Options & Gamma Exposure",
        "instruments": "COMEX OG Gold Options",
        "api": "Paid/licensed CME DataMine or delayed web pages (no free GEX API)",
        "free_limits": "No free real-time Greeks/GEX API",
        "frequency": "Delayed web / EOD",
        "reliability": "High (if licensed)",
        "status": "NO_FREE_API",
    },
    {
        "name": "TradingView / ForexFactory / Investing.com",
        "url": "https://www.tradingview.com/",
        "category": "Terminals & Calendars",
        "instruments": "Global Multi-Asset & Calendars",
        "api": "No free public REST API; automated scraping restricted by ToS",
        "free_limits": "UI viewing only (respect ToS — do not scrape)",
        "frequency": "Real-time / Delayed in browser",
        "reliability": "High (Manual Reference)",
        "status": "MANUAL_LINK_ONLY",
    },
    {
        "name": "Tradfye / NewsHunterFX / Arka / HeatCharting / SwiftEdge / World Monitor",
        "url": "https://finance.worldmonitor.app/dashboard",
        "category": "Specialist Intelligence Portals",
        "instruments": "XAUUSD depth, macro maps, news terminals",
        "api": "No verified free public API documented",
        "free_limits": "Web UI access; verify ToS before any automation",
        "frequency": "Browser-based",
        "reliability": "Reference Only",
        "status": "MANUAL_LINK_ONLY",
    },
]


def get_secret(key: str, default: str = "") -> str:
    """Safely retrieve API key from Streamlit secrets or environment variables."""
    try:
        if hasattr(st, "secrets") and key in st.secrets:
            return str(st.secrets[key]).strip()
    except Exception:
        pass
    return os.getenv(key, default).strip()


# ---------------------------------------------------------------------------
# Price Fetchers (with Caching, Resampling & Strict Provenance)
# ---------------------------------------------------------------------------

def _resample_to_4h(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    agg = {
        "Open": "first",
        "High": "max",
        "Low": "min",
        "Close": "last",
        "Volume": "sum",
    }
    cols = {k: v for k, v in agg.items() if k in df.columns}
    resampled = df.resample("4h").agg(cols).dropna(subset=["Open", "High", "Low", "Close"])
    return resampled


def _fetch_twelvedata(symbol: str, interval: str, api_key: str, outputsize: int = 300) -> Tuple[pd.DataFrame, DataProvenance]:
    url = "https://api.twelvedata.com/time_series"
    params = {
        "symbol": symbol,
        "interval": interval,
        "outputsize": outputsize,
        "apikey": api_key,
        "timezone": "UTC",
    }
    try:
        resp = requests.get(url, params=params, timeout=12)
        payload = resp.json()
        if resp.status_code != 200 or payload.get("status") == "error" or "values" not in payload:
            msg = payload.get("message", f"HTTP {resp.status_code}")
            return pd.DataFrame(), DataProvenance(
                source_name="Twelve Data API",
                instrument=symbol,
                symbol_used=symbol,
                market_type="SPOT_OTC",
                timeframe=interval,
                status=DataStatus.ERROR,
                validation_result=f"Failed: {msg}",
            )
        rows = payload["values"]
        df = pd.DataFrame(rows)
        df["datetime"] = pd.to_datetime(df["datetime"], utc=True)
        for col in ["open", "high", "low", "close"]:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        df["volume"] = pd.to_numeric(df["volume"], errors="coerce").fillna(0.0) if "volume" in df.columns else 0.0
        df = df.rename(columns={"open": "Open", "high": "High", "low": "Low", "close": "Close", "volume": "Volume"})
        df = df.set_index("datetime").sort_index().dropna(subset=["Open", "High", "Low", "Close"])
        last_ts = df.index[-1].isoformat() if not df.empty else None
        return df, DataProvenance(
            source_name="Twelve Data API",
            instrument=symbol,
            symbol_used=symbol,
            market_type="SPOT_OTC",
            timeframe=interval,
            status=DataStatus.LIVE if interval in ("15min", "1h", "4h") else DataStatus.DELAYED,
            data_timestamp=last_ts,
            timezone="UTC",
            delay_info="Low latency API (free tier 8 req/min)",
            reliability="High",
            validation_result=f"OK ({len(df)} bars)",
        )
    except Exception as exc:
        logger.warning("Twelve Data fetch error for %s: %s", symbol, exc)
        return pd.DataFrame(), DataProvenance(
            source_name="Twelve Data API",
            instrument=symbol,
            symbol_used=symbol,
            timeframe=interval,
            status=DataStatus.ERROR,
            validation_result=str(exc),
        )


def _fetch_yfinance(yf_symbol: str, timeframe: str, market_type: str, note: str = "") -> Tuple[pd.DataFrame, DataProvenance]:
    if not YFINANCE_AVAILABLE:
        return pd.DataFrame(), DataProvenance(
            source_name="yfinance",
            instrument=yf_symbol,
            symbol_used=yf_symbol,
            market_type=market_type,
            timeframe=timeframe,
            status=DataStatus.UNAVAILABLE,
            validation_result="yfinance package not installed",
        )
    cfg = TIMEFRAME_CONFIG.get(timeframe, TIMEFRAME_CONFIG["1h"])
    try:
        ticker = yf.Ticker(yf_symbol)
        df = ticker.history(period=cfg["yf_period"], interval=cfg["yf_interval"], auto_adjust=False)
        if df is None or df.empty:
            return pd.DataFrame(), DataProvenance(
                source_name="yfinance (Yahoo Finance)",
                instrument=yf_symbol,
                symbol_used=yf_symbol,
                market_type=market_type,
                timeframe=timeframe,
                status=DataStatus.UNAVAILABLE,
                validation_result="Empty dataframe returned",
            )
        # Flatten MultiIndex columns if present
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = [c[0] for c in df.columns]
        keep_cols = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in df.columns]
        df = df[keep_cols].copy()
        if "Volume" not in df.columns:
            df["Volume"] = 0.0
        df["Volume"] = pd.to_numeric(df["Volume"], errors="coerce").fillna(0.0)
        if df.index.tz is None:
            df.index = df.index.tz_localize("UTC")
        else:
            df.index = df.index.tz_convert("UTC")
        if timeframe == "4h":
            df = _resample_to_4h(df)
        df = df.dropna(subset=["Open", "High", "Low", "Close"])
        if df.empty:
            return pd.DataFrame(), DataProvenance(
                source_name="yfinance (Yahoo Finance)",
                instrument=yf_symbol,
                symbol_used=yf_symbol,
                market_type=market_type,
                timeframe=timeframe,
                status=DataStatus.UNAVAILABLE,
                validation_result="No valid OHLC bars after cleaning",
            )
        last_ts = df.index[-1]
        age_minutes = (datetime.now(timezone.utc) - last_ts.to_pydatetime()).total_seconds() / 60.0
        status = DataStatus.DELAYED if age_minutes < 60 * 24 * 4 else DataStatus.HISTORICAL
        return df, DataProvenance(
            source_name="yfinance (Yahoo Finance)",
            instrument=yf_symbol,
            symbol_used=yf_symbol,
            market_type=market_type,
            timeframe=timeframe,
            status=status,
            data_timestamp=last_ts.isoformat(),
            timezone="UTC",
            delay_info=f"~10-20 min delayed / last bar age: {age_minutes:.0f}m",
            reliability="Medium",
            validation_result=f"OK ({len(df)} bars)",
            notes=note,
        )
    except Exception as exc:
        logger.warning("yfinance error for %s (%s): %s", yf_symbol, timeframe, exc)
        return pd.DataFrame(), DataProvenance(
            source_name="yfinance (Yahoo Finance)",
            instrument=yf_symbol,
            symbol_used=yf_symbol,
            market_type=market_type,
            timeframe=timeframe,
            status=DataStatus.ERROR,
            validation_result=str(exc),
        )


@st.cache_data(ttl=120, show_spinner=False)
def fetch_ohlcv(instrument_key: str, timeframe: str = "1h", prefer_api: bool = True) -> Tuple[pd.DataFrame, DataProvenance]:
    """
    Fetch OHLCV data for an instrument using the best available verified source.
    Priority: Twelve Data (if key provided & symbol mapped) -> yfinance fallback.
    """
    meta = INSTRUMENT_MAP.get(instrument_key)
    if not meta:
        return pd.DataFrame(), DataProvenance(
            source_name="Internal Catalog",
            instrument=instrument_key,
            timeframe=timeframe,
            status=DataStatus.ERROR,
            validation_result=f"Unknown instrument key: {instrument_key}",
        )

    td_key = get_secret("TWELVEDATA_API_KEY")
    if prefer_api and td_key and meta.get("twelvedata_symbol"):
        td_interval = TIMEFRAME_CONFIG.get(timeframe, TIMEFRAME_CONFIG["1h"])["td_interval"]
        df_td, prov_td = _fetch_twelvedata(meta["twelvedata_symbol"], td_interval, td_key)
        if not df_td.empty:
            prov_td.instrument = instrument_key
            prov_td.notes = meta.get("spot_warning", "")
            return df_td, prov_td

    df_yf, prov_yf = _fetch_yfinance(
        meta["yf_symbol"],
        timeframe=timeframe,
        market_type=meta["market_type"],
        note=meta.get("spot_warning", ""),
    )
    prov_yf.instrument = instrument_key
    return df_yf, prov_yf


def build_market_snapshot(instrument_key: str, timeframe: str, df: pd.DataFrame, prov: DataProvenance) -> MarketSnapshot:
    meta = INSTRUMENT_MAP.get(instrument_key, {})
    if df.empty:
        return MarketSnapshot(
            instrument=instrument_key,
            display_name=meta.get("display_name", instrument_key),
            symbol_used=prov.symbol_used,
            market_type=meta.get("market_type", "UNSPECIFIED"),
            timeframe=timeframe,
            provenance=prov,
        )
    last_close = float(df["Close"].iloc[-1])
    prev_close = float(df["Close"].iloc[-2]) if len(df) >= 2 else last_close
    chg_abs = last_close - prev_close
    chg_pct = (chg_abs / prev_close * 100.0) if prev_close else 0.0
    tail_24 = df.tail(24 if timeframe == "1h" else 1)
    return MarketSnapshot(
        instrument=instrument_key,
        display_name=meta.get("display_name", instrument_key),
        symbol_used=prov.symbol_used,
        market_type=prov.market_type,
        timeframe=timeframe,
        last_price=round(last_close, 5),
        prev_close=round(prev_close, 5),
        change_abs=round(chg_abs, 5),
        change_pct=round(chg_pct, 3),
        high_24h=round(float(tail_24["High"].max()), 5),
        low_24h=round(float(tail_24["Low"].min()), 5),
        volume_last=round(float(df["Volume"].iloc[-1]), 2),
        bar_count=len(df),
        provenance=prov,
    )


def get_mt5_connection_status() -> Dict[str, Any]:
    """Check whether local MT5 demo terminal is reachable (Windows local only)."""
    if not MT5_AVAILABLE:
        return {
            "available": False,
            "connected": False,
            "mode": "CLOUD_READ_ONLY",
            "message": "MetaTrader5 package unavailable on Linux/Render. Use local Windows environment for MT5 Demo execution.",
        }
    try:
        if mt5.initialize():
            info = mt5.account_info()
            is_demo = bool(info and info.trade_mode == mt5.ACCOUNT_TRADE_MODE_DEMO)
            res = {
                "available": True,
                "connected": True,
                "mode": "DEMO" if is_demo else "NON_DEMO_BLOCKED",
                "login": getattr(info, "login", None),
                "server": getattr(info, "server", None),
                "balance": getattr(info, "balance", None),
                "message": "Connected to MT5 Demo" if is_demo else "Non-demo account detected — execution blocked by safety policy.",
            }
            mt5.shutdown()
            return res
        return {
            "available": True,
            "connected": False,
            "mode": "DISCONNECTED",
            "message": f"MT5 initialize failed: {mt5.last_error()}",
        }
    except Exception as exc:
        return {
            "available": True,
            "connected": False,
            "mode": "ERROR",
            "message": str(exc),
        }
