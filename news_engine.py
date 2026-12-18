"""
MacroPilot AI — Financial News & Geopolitical Intelligence Engine.

Uses official/public endpoints:
1. GDELT 2.0 Doc API (free, no key required)
2. Finnhub General/Forex News API (optional key)
3. Alpha Vantage News & Sentiment (optional key)
4. Federal Reserve Press Releases RSS (official public XML feed)
"""

from __future__ import annotations

import logging
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from typing import Any, Dict, List

import requests
import streamlit as st

from data_engine import DataProvenance, DataStatus, get_secret

logger = logging.getLogger("macropilot.news_engine")

SEVERITY_RULES = {
    "HIGH": ("fomc", "federal reserve", "rate hike", "rate cut", "cpi", "inflation", "nfp", "war", "sanction", "central bank", "default", "gold reserve", "missile", "tariff", "powell", "treasury yield"),
    "MEDIUM": ("gold", "xau", "dollar", "dxy", "oil", "opec", "ecb", "boj", "boe", "recession", "bond", "gdp", "pmi", "payroll", "geopolitical", "china"),
}

BULLISH_GOLD_WORDS = ("cut", "dovish", "war", "conflict", "sanction", "safe haven", "crisis", "buying gold", "central bank purchase", "recession", "weak dollar", "falling yields", "tariff", "escalation")
BEARISH_GOLD_WORDS = ("hike", "hawkish", "strong dollar", "surging yields", "beats forecast", "strong payroll", "de-escalation", "ceasefire", "risk-on", "selloff in gold")


def _classify_headline(title: str) -> Dict[str, str]:
    t = title.lower()
    severity = "LOW"
    for lvl in ("HIGH", "MEDIUM"):
        if any(k in t for k in SEVERITY_RULES[lvl]):
            severity = lvl
            break
    bull_hits = sum(1 for w in BULLISH_GOLD_WORDS if w in t)
    bear_hits = sum(1 for w in BEARISH_GOLD_WORDS if w in t)
    if bull_hits > bear_hits:
        gold_impact = "BULLISH_BIAS"
    elif bear_hits > bull_hits:
        gold_impact = "BEARISH_BIAS"
    else:
        gold_impact = "NEUTRAL_OR_MIXED"
    return {"severity": severity, "gold_impact": gold_impact}


def _fetch_gdelt_news(query: str = "gold OR Federal Reserve OR XAUUSD OR geopolitical", max_records: int = 12) -> List[Dict[str, Any]]:
    try:
        url = "https://api.gdeltproject.org/api/v2/doc/doc"
        params = {
            "query": f"({query}) sourcelang:english",
            "mode": "ArtList",
            "maxrecords": max_records,
            "format": "json",
            "sort": "DateDesc",
        }
        resp = requests.get(url, params=params, timeout=10, headers={"User-Agent": "MacroPilotAI/2.0"})
        if resp.status_code != 200:
            return []
        articles = resp.json().get("articles", [])
        items: List[Dict[str, Any]] = []
        for a in articles:
            title = str(a.get("title", "")).strip()
            if not title:
                continue
            cls = _classify_headline(title)
            items.append({
                "title": title,
                "source": a.get("domain", "GDELT"),
                "published": a.get("seendate", ""),
                "url": a.get("url", ""),
                "provider": "GDELT 2.0",
                "credibility": "Public News Index",
                **cls,
            })
        return items
    except Exception as exc:
        logger.warning("GDELT news error: %s", exc)
        return []


def _fetch_fed_rss(max_items: int = 6) -> List[Dict[str, Any]]:
    try:
        url = "https://www.federalreserve.gov/feeds/press_all.xml"
        resp = requests.get(url, timeout=10, headers={"User-Agent": "MacroPilotAI/2.0"})
        if resp.status_code != 200:
            return []
        root = ET.fromstring(resp.content)
        items: List[Dict[str, Any]] = []
        for item in root.findall(".//item")[:max_items]:
            title = (item.findtext("title") or "").strip()
            if not title:
                continue
            cls = _classify_headline(title)
            items.append({
                "title": title,
                "source": "Federal Reserve",
                "published": (item.findtext("pubDate") or "").strip(),
                "url": (item.findtext("link") or "").strip(),
                "provider": "Fed Official RSS",
                "credibility": "HIGH (Official Central Bank)",
                **cls,
            })
        return items
    except Exception as exc:
        logger.warning("Fed RSS error: %s", exc)
        return []


def _fetch_finnhub_news(api_key: str, max_items: int = 10) -> List[Dict[str, Any]]:
    try:
        url = "https://finnhub.io/api/v1/news"
        resp = requests.get(url, params={"category": "forex", "token": api_key}, timeout=10)
        if resp.status_code != 200:
            return []
        raw = resp.json()
        if not isinstance(raw, list):
            return []
        items: List[Dict[str, Any]] = []
        for a in raw[:max_items]:
            title = str(a.get("headline", "")).strip()
            if not title:
                continue
            ts = a.get("datetime")
            pub = datetime.fromtimestamp(ts, tz=timezone.utc).isoformat(timespec="minutes") if ts else ""
            cls = _classify_headline(title)
            items.append({
                "title": title,
                "source": a.get("source", "Finnhub"),
                "published": pub,
                "url": a.get("url", ""),
                "provider": "Finnhub API",
                "credibility": "Market Wire",
                **cls,
            })
        return items
    except Exception as exc:
        logger.warning("Finnhub news error: %s", exc)
        return []


@st.cache_data(ttl=600, show_spinner=False)
def fetch_news_bundle(focus_keyword: str = "gold") -> Dict[str, Any]:
    """Aggregate news across official Fed RSS, Finnhub (if keyed), and GDELT 2.0."""
    items: List[Dict[str, Any]] = []
    sources_ok: List[str] = []

    fed_items = _fetch_fed_rss()
    if fed_items:
        items.extend(fed_items)
        sources_ok.append("Fed Official RSS")

    finnhub_key = get_secret("FINNHUB_API_KEY")
    if finnhub_key:
        fh_items = _fetch_finnhub_news(finnhub_key)
        if fh_items:
            items.extend(fh_items)
            sources_ok.append("Finnhub News API")

    gdelt_query = f"{focus_keyword} OR Federal Reserve OR Treasury yields OR central bank"
    gdelt_items = _fetch_gdelt_news(gdelt_query)
    if gdelt_items:
        items.extend(gdelt_items)
        sources_ok.append("GDELT 2.0")

    # Deduplicate by lowercased title
    seen = set()
    unique_items: List[Dict[str, Any]] = []
    for it in items:
        key = it["title"].lower()
        if key not in seen:
            seen.add(key)
            unique_items.append(it)

    high_count = sum(1 for i in unique_items if i["severity"] == "HIGH")
    bull_count = sum(1 for i in unique_items if i["gold_impact"] == "BULLISH_BIAS")
    bear_count = sum(1 for i in unique_items if i["gold_impact"] == "BEARISH_BIAS")

    status = DataStatus.DELAYED if unique_items else DataStatus.UNAVAILABLE
    return {
        "articles": unique_items[:25],
        "total_count": len(unique_items),
        "high_severity_count": high_count,
        "bullish_headlines": bull_count,
        "bearish_headlines": bear_count,
        "sources_active": sources_ok,
        "provenance": DataProvenance(
            source_name=", ".join(sources_ok) if sources_ok else "News Aggregator",
            instrument="MACRO_GEO_NEWS",
            market_type="NEWS_FEED",
            timeframe="Rolling",
            status=status,
            data_timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            timezone="UTC",
            delay_info="10m cache / ~15m GDELT lag",
            reliability="High (Fed RSS) / Medium (GDELT)",
            validation_result=f"OK ({len(unique_items)} deduplicated headlines)" if unique_items else "No articles returned",
        ).model_dump(),
    }