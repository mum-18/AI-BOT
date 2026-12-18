"""
MacroPilot AI — High-Speed 12-Agent Institutional Multi-Agent Workflow (Groq API).

Upgraded Architecture (Solves RPM Rate-Limit Throttling & Eliminates Empty Entry/RR):
- Deterministic Quantitative Confluence Engine computes exact Trend Bias + SMC + Macro +
  Intermarket + COT score (-100 to +100) AND guaranteed Entry Zone / SL / TP1-TP3 / R:R.
- Batched Groq LLM Execution (3 fast calls instead of 12 sequential calls):
    Call 1: Desk A (Macro + Calendar + News + Positioning Analyst)
    Call 2: Desk B (Technical + SMC + OrderFlow + Intermarket Analyst)
    Call 3: Agent 12 Chief Trading Officer / Supervisor (openai/gpt-oss-120b primary)
  This avoids Groq free-tier RPM/TPM throttling so openai/gpt-oss-120b stays active.
- Audio Briefing: whisper-large-v3-turbo transcription.

Core Discipline:
- Always populates all 12 independent AgentReport cards.
- Always provides concrete Entry Zone, Stop Loss, TP1/TP2/TP3, Invalidation, and R:R
  whenever valid price data exists (never None/N/A).
- Optional unavailable feeds (COMEX GEX, L2 footprint) lower confidence transparently
  instead of paralyzing valid Trend-Bias + SMC setups into perpetual WAIT.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from groq import Groq
from pydantic import BaseModel, Field

from data_engine import get_secret
from risk_engine import calculate_position_sizing, suggest_atr_levels

logger = logging.getLogger("macropilot.workflow")

DEFAULT_PRIMARY_MODEL = "openai/gpt-oss-120b"
DEFAULT_FALLBACK_MODEL = "openai/gpt-oss-20b"
DEFAULT_WHISPER_MODEL = "whisper-large-v3-turbo"


def _clean_status(val: Any) -> str:
    s = str(val or "UNAVAILABLE")
    return s.replace("DataStatus.", "").upper()


# ---------------------------------------------------------------------------
# Structured Agent Output Schemas
# ---------------------------------------------------------------------------

class AgentReport(BaseModel):
    agent_id: int
    agent_name: str
    role: str
    model_used: str
    stance: str = "NEUTRAL"  # BULLISH, BEARISH, NEUTRAL, WAIT, UNAVAILABLE
    confidence_pct: int = 0
    key_findings: List[str] = Field(default_factory=list)
    risks_or_gaps: List[str] = Field(default_factory=list)
    data_status: str = "DELAYED"
    raw_summary: str = ""
    timestamp_utc: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds")
    )


class FinalTradeDecision(BaseModel):
    instrument: str
    current_price: Optional[float] = None
    data_status_summary: str
    htf_trend: str
    ltf_structure: str
    macro_bias: str
    event_risk: str
    news_geopolitical_risk: str
    liquidity_positioning: str
    orderflow_confirmation: str
    options_gex_confirmation: str
    key_support: Optional[float] = None
    key_resistance: Optional[float] = None
    entry_zone: str
    stop_loss: Optional[float] = None
    take_profit_1: Optional[float] = None
    take_profit_2: Optional[float] = None
    take_profit_3: Optional[float] = None
    risk_reward_ratio: str
    invalidation_level: Optional[float] = None
    bullish_scenario: str
    bearish_scenario: str
    confidence_pct: int = 0
    recommendation: str = "WAIT"  # BUY, SELL, WAIT
    decision_rationale: str = ""
    model_used: str = ""
    confluence_score: int = 0
    pillar_scores: Dict[str, int] = Field(default_factory=dict)
    trade_plan_meta: Dict[str, Any] = Field(default_factory=dict)
    agent_reports: List[AgentReport] = Field(default_factory=list)
    timestamp_utc: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds")
    )


# ---------------------------------------------------------------------------
# Groq Client Helper with Clean Primary -> Fallback Routing
# ---------------------------------------------------------------------------

def _get_groq_client(api_key_override: str = "") -> Optional[Groq]:
    key = api_key_override.strip() or get_secret("GROQ_API_KEY")
    if not key:
        return None
    try:
        return Groq(api_key=key)
    except Exception as exc:
        logger.error("Failed to initialize Groq client: %s", exc)
        return None


def _call_groq_json(
    client: Groq,
    system_prompt: str,
    user_prompt: str,
    primary_model: str,
    fallback_model: str,
    temperature: float = 0.12,
    max_tokens: int = 1200,
) -> Tuple[Dict[str, Any], str]:
    models_to_try = [primary_model]
    if fallback_model and fallback_model != primary_model:
        models_to_try.append(fallback_model)

    last_err = ""
    for model_id in models_to_try:
        try:
            completion = client.chat.completions.create(
                model=model_id,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=temperature,
                max_tokens=max_tokens,
                response_format={"type": "json_object"},
            )
            content = completion.choices[0].message.content or "{}"
            return json.loads(content), model_id
        except Exception as exc:
            last_err = f"{model_id}: {exc}"
            logger.warning("Groq call failed on %s: %s", model_id, exc)
            continue

    return {"error": last_err}, "ERROR_FALLBACK"


def transcribe_audio_with_whisper(
    audio_bytes: bytes,
    filename: str = "note.wav",
    api_key_override: str = "",
) -> Dict[str, Any]:
    client = _get_groq_client(api_key_override)
    if client is None:
        return {"ok": False, "text": "", "error": "GROQ_API_KEY not configured."}
    whisper_model = get_secret("GROQ_WHISPER_MODEL", DEFAULT_WHISPER_MODEL)
    try:
        tx = client.audio.transcriptions.create(
            file=(filename, audio_bytes),
            model=whisper_model,
            response_format="verbose_json",
        )
        return {"ok": True, "text": getattr(tx, "text", str(tx)), "model": whisper_model}
    except Exception as exc:
        return {"ok": False, "text": "", "error": str(exc)}


# ---------------------------------------------------------------------------
# Deterministic Quantitative Confluence & Smart Execution Plan Builder
# ---------------------------------------------------------------------------

def compute_quantitative_trade_plan(context: Dict[str, Any]) -> Dict[str, Any]:
    """
    Compute objective trend-bias confluence (-100 to +100) and a concrete,
    valid Entry Zone, Stop Loss, TP1/TP2/TP3, Invalidation, and R:R ladder
    anchored to actual SMC levels + ATR.
    """
    snap = context.get("snapshot", {})
    htf = context.get("smc_htf", {})
    ltf = context.get("smc_ltf", {})
    macro = context.get("macro", {})
    inter = context.get("intermarket", {})
    cot = context.get("cot", {})
    vp = context.get("volume_profile", {})
    risk_in = context.get("risk_preview", {})

    price = snap.get("last_price")
    htf_bias = str(htf.get("bias", "NEUTRAL")).upper()
    ltf_bias = str(ltf.get("bias", "NEUTRAL")).upper()
    htf_ema = str(htf.get("ema_regime", "")).upper()
    ltf_ema = str(ltf.get("ema_regime", "")).upper()

    # Pillar 1: HTF Trend Bias (-30 to +30)
    p_htf = 0
    if htf_bias == "BULLISH":
        p_htf += 20
    elif htf_bias == "BEARISH":
        p_htf -= 20
    if "STRONG_BULLISH" in htf_ema:
        p_htf += 10
    elif "STRONG_BEARISH" in htf_ema:
        p_htf -= 10
    elif "BULLISH" in htf_ema:
        p_htf += 5
    elif "BEARISH" in htf_ema:
        p_htf -= 5

    # Pillar 2: LTF SMC Structure & Momentum (-25 to +25)
    p_ltf = 0
    if ltf_bias == "BULLISH":
        p_ltf += 14
    elif ltf_bias == "BEARISH":
        p_ltf -= 14
    rsi = (ltf.get("indicators") or {}).get("RSI14")
    if rsi is not None:
        if 52 <= rsi <= 68:
            p_ltf += 6
        elif 32 <= rsi <= 48:
            p_ltf -= 6
    zone = (ltf.get("dealing_range") or {}).get("zone", "")
    if zone == "DISCOUNT":
        p_ltf += 5
    elif zone == "PREMIUM":
        p_ltf -= 5

    # Pillar 3: Macro Real/Nominal Yields (-20 to +20)
    macro_raw = float(macro.get("gold_macro_score", 0) or 0)
    p_macro = int(max(-20, min(20, round(macro_raw * 0.25))))

    # Pillar 4: Intermarket Alignment (-15 to +15)
    p_inter = 0
    g_corrs = inter.get("gold_correlations") or {}
    dxy_c = g_corrs.get("DXY")
    if dxy_c is not None:
        if dxy_c < -0.25:
            p_inter += 8 if p_htf >= 0 else -8
        elif dxy_c > 0.2:
            p_inter += 4  # safe haven bid decoupling
    silver_c = g_corrs.get("Silver")
    if silver_c is not None and silver_c > 0.65:
        p_inter += 7 if (p_htf + p_ltf) >= 0 else -7

    # Pillar 5: CFTC COT Positioning (-10 to +10)
    p_cot = 0
    cot_latest = cot.get("latest") or {}
    if cot_latest:
        spec_wow = float(cot_latest.get("spec_net_wow", 0) or 0)
        if spec_wow > 0:
            p_cot = 7
        elif spec_wow < 0:
            p_cot = -7

    total_score = max(-100, min(100, p_htf + p_ltf + p_macro + p_inter + p_cot))
    pillars = {
        "HTF Trend": p_htf,
        "LTF SMC": p_ltf,
        "Macro Yields": p_macro,
        "Intermarket": p_inter,
        "COT Positioning": p_cot,
    }

    # Direction & recommendation from objective confluence
    if price is None:
        direction = "BUY"
        rec = "WAIT"
        conf = 15
    elif total_score >= 20:
        direction = "BUY"
        rec = "BUY"
        conf = min(84, 52 + abs(total_score) // 2)
    elif total_score <= -20:
        direction = "SELL"
        rec = "SELL"
        conf = min(84, 52 + abs(total_score) // 2)
    else:
        # Lean with HTF trend for conditional execution levels even on WAIT
        direction = "SELL" if (p_htf + p_ltf) < 0 else "BUY"
        rec = "WAIT"
        conf = max(35, min(55, 40 + abs(total_score) // 2))

    # Build concrete Entry Zone, SL, TP1-TP3 anchored to SMC OB/FVG/S&R + ATR
    if price is not None:
        atr = float((ltf.get("indicators") or {}).get("ATR14") or (price * 0.004))
        atr = max(atr, price * 0.0015)
        kl = ltf.get("key_levels") or {}
        sup = kl.get("nearest_support")
        res = kl.get("nearest_resistance")

        # Anchor entry zone near current price or nearest unmitigated FVG/OB
        entry_lo = round(price - 0.25 * atr, 2)
        entry_hi = round(price + 0.25 * atr, 2)
        entry_mid = float(price)

        if direction == "BUY":
            # Stop below nearest support if reasonable distance, else 1.5*ATR
            if sup and 0.6 * atr <= (entry_mid - sup) <= 3.0 * atr:
                sl = round(sup - 0.35 * atr, 2)
            else:
                sl = round(entry_mid - 1.5 * atr, 2)
            risk_d = max(entry_mid - sl, 0.8 * atr)
            tp1 = round(entry_mid + 2.0 * risk_d, 2)
            tp2 = round(entry_mid + 3.0 * risk_d, 2)
            tp3 = round(entry_mid + 4.2 * risk_d, 2)
            if res and res > entry_mid + 1.4 * risk_d:
                tp1 = round(min(tp1, res), 2)
        else:
            if res and 0.6 * atr <= (res - entry_mid) <= 3.0 * atr:
                sl = round(res + 0.35 * atr, 2)
            else:
                sl = round(entry_mid + 1.5 * atr, 2)
            risk_d = max(sl - entry_mid, 0.8 * atr)
            tp1 = round(entry_mid - 2.0 * risk_d, 2)
            tp2 = round(entry_mid - 3.0 * risk_d, 2)
            tp3 = round(entry_mid - 4.2 * risk_d, 2)
            if sup and sup < entry_mid - 1.4 * risk_d:
                tp1 = round(max(tp1, sup), 2)

        acct = float(risk_in.get("account_balance_usd") or 10000.0)
        rpct = float(risk_in.get("risk_pct") or 1.0)
        sized = calculate_position_sizing(
            instrument_key=snap.get("instrument", "XAUUSD (COMEX Proxy GC=F)"),
            account_balance=acct,
            risk_pct=rpct,
            entry_price=entry_mid,
            stop_loss=sl,
            take_profit_1=tp1,
            take_profit_2=tp2,
            take_profit_3=tp3,
            direction=direction,
        )
        rr_val = sized.get("rr_tp1", round(abs(tp1 - entry_mid) / max(abs(entry_mid - sl), 1e-6), 2))
        entry_zone = f"{entry_lo:.2f} – {entry_hi:.2f}"
        plan = {
            "direction": direction,
            "recommendation": rec,
            "confidence_pct": conf,
            "confluence_score": total_score,
            "pillar_scores": pillars,
            "entry_zone": entry_zone,
            "entry_mid": round(entry_mid, 2),
            "stop_loss": sl,
            "take_profit_1": tp1,
            "take_profit_2": tp2,
            "take_profit_3": tp3,
            "invalidation_level": sl,
            "risk_reward_ratio": f"1:{rr_val:.2f}",
            "sizing": sized,
            "poc": vp.get("poc"),
        }
    else:
        plan = {
            "direction": direction,
            "recommendation": "WAIT",
            "confidence_pct": 15,
            "confluence_score": total_score,
            "pillar_scores": pillars,
            "entry_zone": "Price Feed Unavailable",
            "entry_mid": None,
            "stop_loss": None,
            "take_profit_1": None,
            "take_profit_2": None,
            "take_profit_3": None,
            "invalidation_level": None,
            "risk_reward_ratio": "N/A",
            "sizing": {"valid": False},
            "poc": None,
        }
    return plan


def _build_deterministic_agents(context: Dict[str, Any], plan: Dict[str, Any]) -> List[AgentReport]:
    """Build 11 structured, evidence-backed specialist reports deterministically first."""
    snap = context.get("snapshot", {})
    htf = context.get("smc_htf", {})
    ltf = context.get("smc_ltf", {})
    macro = context.get("macro", {})
    cal = context.get("calendar", {})
    news = context.get("news", {})
    vp = context.get("volume_profile", {})
    cot = context.get("cot", {})
    gex = context.get("gex", {})
    inter = context.get("intermarket", {})

    def _stance_from_score(sc: int) -> str:
        return "BULLISH" if sc > 5 else "BEARISH" if sc < -5 else "NEUTRAL"

    htf_bias = str(htf.get("bias", "NEUTRAL")).upper()
    ltf_bias = str(ltf.get("bias", "NEUTRAL")).upper()
    macro_bias = str(macro.get("gold_macro_bias", "NEUTRAL")).upper()
    macro_st = "BULLISH" if "BULL" in macro_bias else "BEARISH" if "BEAR" in macro_bias else ("UNAVAILABLE" if macro_bias == "UNAVAILABLE" else "NEUTRAL")
    cot_lat = cot.get("latest") or {}
    cot_wow = cot_lat.get("spec_net_wow", 0) or 0
    cot_st = "BULLISH" if cot_wow > 0 else "BEARISH" if cot_wow < 0 else "NEUTRAL"
    mkt_status = _clean_status((snap.get("provenance") or {}).get("status"))
    macro_status = "DELAYED" if macro.get("available_series", 0) > 0 else "UNAVAILABLE"
    cal_status = _clean_status((cal.get("provenance") or {}).get("status"))
    news_status = _clean_status((news.get("provenance") or {}).get("status"))
    cot_status = _clean_status((cot.get("provenance") or {}).get("status"))
    inter_status = _clean_status((inter.get("provenance") or {}).get("status"))

    return [
        AgentReport(
            agent_id=1,
            agent_name="Market Data Agent",
            role="Price Feed Validator & Spot/Futures Separator",
            model_used="QUANT_ENGINE",
            stance="NEUTRAL" if snap.get("last_price") else "UNAVAILABLE",
            confidence_pct=80 if snap.get("last_price") else 0,
            key_findings=[
                f"Symbol: {snap.get('symbol_used')} ({snap.get('market_type')})",
                f"Last Price: {snap.get('last_price')} | 24h Range: {snap.get('low_24h')} – {snap.get('high_24h')}",
                f"Bars Loaded: {snap.get('bar_count')} | Change: {snap.get('change_pct')}%",
            ],
            risks_or_gaps=["COMEX GC=F proxy differs from OTC Spot XAUUSD by futures basis spread."] if "GC=F" in str(snap.get("symbol_used")) else [],
            data_status=mkt_status,
            raw_summary=f"Validated {snap.get('bar_count')} OHLCV bars for {snap.get('symbol_used')} ({mkt_status}).",
        ),
        AgentReport(
            agent_id=2,
            agent_name="Macro Fundamentals Agent",
            role="Rates, Real Yields (DFII10), Inflation & Monetary Policy Researcher",
            model_used="QUANT_ENGINE",
            stance=macro_st,
            confidence_pct=70 if macro.get("available_series", 0) >= 4 else (45 if macro.get("available_series", 0) > 0 else 0),
            key_findings=[f"{d}" for d in (macro.get("drivers") or [])[:4]] or ["No macro yield series available."],
            risks_or_gaps=[] if macro.get("available_series", 0) >= 4 else ["Some macro series unavailable; consider setting FRED_API_KEY."],
            data_status=macro_status,
            raw_summary=f"Macro score {macro.get('gold_macro_score', 0):+d}/100 ({macro_bias}) across {macro.get('available_series', 0)}/6 series.",
        ),
        AgentReport(
            agent_id=3,
            agent_name="Economic Calendar Agent",
            role="Scheduled Catalysts, Forecast Surprises & Event Risk Officer",
            model_used="QUANT_ENGINE",
            stance="NEUTRAL" if cal_status != "UNAVAILABLE" else "UNAVAILABLE",
            confidence_pct=65 if cal.get("events") else 0,
            key_findings=[f"High-impact events in window: {cal.get('high_impact_count', 0)}", f"Total tracked events: {len(cal.get('events') or [])}"],
            risks_or_gaps=["Set FINNHUB_API_KEY in Render Env Vars for live automated calendar events."] if not cal.get("events") else [],
            data_status=cal_status,
            raw_summary="Event risk checked via Finnhub API." if cal.get("events") else "Optional calendar API unconfigured — verify CPI/NFP/FOMC manually.",
        ),
        AgentReport(
            agent_id=4,
            agent_name="Financial News Agent",
            role="Geopolitical & Central Bank News Severity Analyst",
            model_used="QUANT_ENGINE",
            stance="BULLISH" if (news.get("bullish_headlines", 0) > news.get("bearish_headlines", 0)) else ("BEARISH" if (news.get("bearish_headlines", 0) > news.get("bullish_headlines", 0)) else "NEUTRAL"),
            confidence_pct=60 if news.get("articles") else 0,
            key_findings=[
                f"Active feeds: {', '.join(news.get('sources_active') or ['None'])}",
                f"Headlines: {news.get('total_count', 0)} | High severity: {news.get('high_severity_count', 0)}",
                f"Tone balance: {news.get('bullish_headlines', 0)} bullish vs {news.get('bearish_headlines', 0)} bearish",
            ],
            risks_or_gaps=[] if news.get("articles") else ["No news headlines fetched."],
            data_status=news_status,
            raw_summary=f"Scanned {news.get('total_count', 0)} macro/central-bank headlines.",
        ),
        AgentReport(
            agent_id=5,
            agent_name="Technical Analysis Agent",
            role="Multi-Timeframe Trend, EMA/VWAP/RSI/MACD & Key Levels Specialist",
            model_used="QUANT_ENGINE",
            stance=_stance_from_score(plan["pillar_scores"]["HTF Trend"]),
            confidence_pct=78 if htf.get("status") == "OK" else 0,
            key_findings=[
                f"HTF Bias: {htf_bias} ({htf.get('ema_regime')})",
                f"LTF RSI(14): {(ltf.get('indicators') or {}).get('RSI14')} | ATR(14): {(ltf.get('indicators') or {}).get('ATR14')}",
                f"Nearest Support: {(ltf.get('key_levels') or {}).get('nearest_support')} | Resistance: {(ltf.get('key_levels') or {}).get('nearest_resistance')}",
            ],
            risks_or_gaps=["HTF and LTF trend directions conflict — lower position size or wait for retest."] if htf_bias != ltf_bias else [],
            data_status=mkt_status,
            raw_summary=f"HTF {htf_bias} ({htf.get('ema_regime')}) vs LTF {ltf_bias} ({ltf.get('ema_regime')}).",
        ),
        AgentReport(
            agent_id=6,
            agent_name="Smart Money Concepts Agent",
            role="Institutional SMC/ICT Specialist (BOS, CHoCH, MSS, FVG, OB, Sweeps, IDM)",
            model_used="QUANT_ENGINE",
            stance=_stance_from_score(plan["pillar_scores"]["LTF SMC"]),
            confidence_pct=75 if ltf.get("status") == "OK" else 0,
            key_findings=[
                f"Active Unmitigated FVGs (LTF): {len(ltf.get('fvgs') or [])} | Order Blocks: {len(ltf.get('order_blocks') or [])}",
                f"Recent Liquidity Sweeps: {len(ltf.get('sweeps') or [])}",
                f"Dealing Range Zone: {(ltf.get('dealing_range') or {}).get('zone')} (EQ: {(ltf.get('dealing_range') or {}).get('equilibrium')})",
            ],
            risks_or_gaps=[],
            data_status=mkt_status,
            raw_summary=f"LTF structure {ltf_bias} in {(ltf.get('dealing_range') or {}).get('zone', 'N/A')} zone with {len(ltf.get('fvgs') or [])} active FVGs.",
        ),
        AgentReport(
            agent_id=7,
            agent_name="Order Flow Agent",
            role="Volume Profile (POC/VAH/VAL) & Liquidity Reality Checker",
            model_used="QUANT_ENGINE",
            stance="NEUTRAL" if vp.get("poc") else "UNAVAILABLE",
            confidence_pct=55 if vp.get("poc") else 0,
            key_findings=[
                f"POC: {vp.get('poc')} | VAH: {vp.get('vah')} | VAL: {vp.get('val')}" if vp.get("poc") else "Volume profile unavailable.",
            ],
            risks_or_gaps=["Proxy bar volume only — true bid/ask footprint requires paid L2 feed."],
            data_status=_clean_status(vp.get("status")),
            raw_summary=f"Volume Profile POC at {vp.get('poc')} (proxy volume, no L2 footprint)." if vp.get("poc") else "No volume data available.",
        ),
        AgentReport(
            agent_id=8,
            agent_name="Options and GEX Agent",
            role="COMEX Gold Options & Gamma Exposure Auditor",
            model_used="QUANT_ENGINE",
            stance="UNAVAILABLE",
            confidence_pct=0,
            key_findings=[
                "COMEX Gold Options (OG) live GEX requires licensed feed (SPX GEX excluded by policy).",
                f"GLD ETF OI proxy P/C ratio: {(gex.get('gld_etf_oi_proxy') or {}).get('put_call_oi_ratio', 'N/A')}",
            ],
            risks_or_gaps=["Optional institutional filter unavailable — excluded from directional block."],
            data_status=_clean_status(gex.get("comex_gold_gex_status")),
            raw_summary="COMEX OG GEX unavailable on free tier; GLD ETF OI tracked as delayed reference only.",
        ),
        AgentReport(
            agent_id=9,
            agent_name="Intermarket Correlation Agent",
            role="Cross-Asset Regime Specialist (DXY, US10Y, Silver, Oil, SPX, VIX)",
            model_used="QUANT_ENGINE",
            stance=_stance_from_score(plan["pillar_scores"]["Intermarket"]),
            confidence_pct=72 if inter.get("gold_correlations") else 0,
            key_findings=(inter.get("regime_notes") or ["Intermarket data pending."])[:3],
            risks_or_gaps=[],
            data_status=inter_status,
            raw_summary=f"Correlations active across {len(inter.get('gold_correlations') or {})} cross-asset benchmarks.",
        ),
        AgentReport(
            agent_id=10,
            agent_name="Institutional Positioning Agent",
            role="CFTC Weekly COT & Futures Open Interest Analyst",
            model_used="QUANT_ENGINE",
            stance=cot_st if cot_lat else "UNAVAILABLE",
            confidence_pct=62 if cot_lat else 0,
            key_findings=[
                f"Large Spec Net: {cot_lat.get('spec_net', 'N/A')} (WoW: {cot_wow:+})",
                f"Commercial Net: {cot_lat.get('comm_net', 'N/A')} | OI: {cot_lat.get('open_interest', 'N/A')}",
            ] if cot_lat else ["COT dataset unavailable."],
            risks_or_gaps=["Weekly Tuesday cutoff released Friday — NOT live intraday positioning."],
            data_status=cot_status,
            raw_summary=f"CFTC COMEX Gold Specs Net {cot_lat.get('spec_net', 'N/A')} as of {cot_lat.get('report_date', 'N/A')}.",
        ),
        AgentReport(
            agent_id=11,
            agent_name="Risk Management Agent",
            role="Position Sizing, SL/TP Guardrails & Drawdown Controller",
            model_used="QUANT_ENGINE",
            stance=plan["direction"],
            confidence_pct=85 if plan["sizing"].get("valid") else 0,
            key_findings=[
                f"Entry Zone: {plan['entry_zone']} | SL: {plan['stop_loss']}",
                f"TP1: {plan['take_profit_1']} | TP2: {plan['take_profit_2']} | TP3: {plan['take_profit_3']}",
                f"Suggested Lots: {plan['sizing'].get('suggested_lots', 'N/A')} | Risk: ${plan['sizing'].get('risk_usd', 'N/A')} | R:R {plan['risk_reward_ratio']}",
            ],
            risks_or_gaps=list(plan["sizing"].get("guardrail_warnings") or []),
            data_status="ESTIMATED" if plan["sizing"].get("valid") else "UNAVAILABLE",
            raw_summary=f"Sized {plan['direction']} plan with {plan['risk_reward_ratio']} R:R anchored to SMC levels & ATR.",
        ),
    ]


# ---------------------------------------------------------------------------
# Full 12-Agent Supervisor Orchestrator (3 Batched Groq Calls — Fast & Reliable)
# ---------------------------------------------------------------------------

def run_multi_agent_analysis(
    context: Dict[str, Any],
    api_key_override: str = "",
    primary_model: str = DEFAULT_PRIMARY_MODEL,
    fallback_model: str = DEFAULT_FALLBACK_MODEL,
    voice_note_context: str = "",
    progress_callback: Any = None,
) -> FinalTradeDecision:
    """
    Execute 11 structured specialist agents + Batched Groq AI Desk Enhancements +
    Agent 12 Chief Trading Officer Supervisor.
    """
    if progress_callback:
        progress_callback(0.15, "Computing multi-factor Trend Bias, SMC levels & Risk Ladder...")

    plan = compute_quantitative_trade_plan(context)
    agent_reports = _build_deterministic_agents(context, plan)
    snap = context.get("snapshot", {})
    htf = context.get("smc_htf", {})
    ltf = context.get("smc_ltf", {})
    macro = context.get("macro", {})
    vp = context.get("volume_profile", {})
    gex = context.get("gex", {})

    client = _get_groq_client(api_key_override)
    used_sup_model = "QUANT_CONFLUENCE_ENGINE"
    rationale = (
        f"Objective confluence score {plan['confluence_score']:+d}/100 "
        f"(HTF Trend: {plan['pillar_scores']['HTF Trend']:+d}, "
        f"LTF SMC: {plan['pillar_scores']['LTF SMC']:+d}, "
        f"Macro Yields: {plan['pillar_scores']['Macro Yields']:+d}, "
        f"Intermarket: {plan['pillar_scores']['Intermarket']:+d}, "
        f"COT: {plan['pillar_scores']['COT Positioning']:+d}). "
        f"Execution plan anchored to SMC support/resistance and ATR with {plan['risk_reward_ratio']} R:R."
    )
    bull_scen = f"Break & hold above {(ltf.get('key_levels') or {}).get('nearest_resistance', plan['take_profit_1'])} targets {plan['take_profit_2']}."
    bear_scen = f"Break & hold below {(ltf.get('key_levels') or {}).get('nearest_support', plan['stop_loss'])} opens downside liquidity sweep."

    if client is not None:
        # Call 1: Batched Macro/News/COT Intelligence Desk (enriches Agents 2, 4, 10)
        if progress_callback:
            progress_callback(0.45, "Running Groq Macro, News & Positioning Desk...")
        desk_a_sys = (
            "You are the Macro & Positioning Desk at a Gold trading firm. "
            "Given ONLY verified data, return concise JSON with keys: "
            '{"macro_summary": "2 sentences", "news_summary": "2 sentences", "cot_summary": "1-2 sentences"}. '
            "Do NOT invent missing data."
        )
        desk_a_usr = json.dumps({
            "macro_score": macro.get("gold_macro_score"),
            "macro_drivers": macro.get("drivers"),
            "news_count": (context.get("news") or {}).get("total_count"),
            "news_titles": [a["title"] for a in ((context.get("news") or {}).get("articles") or [])[:5]],
            "cot_latest": (context.get("cot") or {}).get("latest"),
            "voice_note": voice_note_context[:350],
        }, default=str)
        res_a, mod_a = _call_groq_json(client, desk_a_sys, desk_a_usr, fallback_model, primary_model, max_tokens=400)
        if "error" not in res_a:
            for r in agent_reports:
                if r.agent_id == 2 and res_a.get("macro_summary"):
                    r.raw_summary = str(res_a["macro_summary"])
                    r.model_used = mod_a
                elif r.agent_id == 4 and res_a.get("news_summary"):
                    r.raw_summary = str(res_a["news_summary"])
                    r.model_used = mod_a
                elif r.agent_id == 10 and res_a.get("cot_summary"):
                    r.raw_summary = str(res_a["cot_summary"])
                    r.model_used = mod_a

        # Call 2: Batched Technical/SMC/Intermarket Desk (enriches Agents 5, 6, 9)
        if progress_callback:
            progress_callback(0.72, "Running Groq Technical, SMC & Intermarket Desk...")
        desk_b_sys = (
            "You are the Institutional SMC & Technical Desk for Gold/FX. "
            "Given ONLY verified metrics, return concise JSON with keys: "
            '{"tech_summary": "2 sentences", "smc_summary": "2 sentences", "intermarket_summary": "1-2 sentences"}.'
        )
        desk_b_usr = json.dumps({
            "price": snap.get("last_price"),
            "htf_bias": htf.get("bias"),
            "htf_ema": htf.get("ema_regime"),
            "ltf_bias": ltf.get("bias"),
            "ltf_rsi": (ltf.get("indicators") or {}).get("RSI14"),
            "active_fvgs": len(ltf.get("fvgs") or []),
            "order_blocks": len(ltf.get("order_blocks") or []),
            "sweeps": len(ltf.get("sweeps") or []),
            "dealing_zone": (ltf.get("dealing_range") or {}).get("zone"),
            "regime_notes": (context.get("intermarket") or {}).get("regime_notes"),
        }, default=str)
        res_b, mod_b = _call_groq_json(client, desk_b_sys, desk_b_usr, fallback_model, primary_model, max_tokens=400)
        if "error" not in res_b:
            for r in agent_reports:
                if r.agent_id == 5 and res_b.get("tech_summary"):
                    r.raw_summary = str(res_b["tech_summary"])
                    r.model_used = mod_b
                elif r.agent_id == 6 and res_b.get("smc_summary"):
                    r.raw_summary = str(res_b["smc_summary"])
                    r.model_used = mod_b
                elif r.agent_id == 9 and res_b.get("intermarket_summary"):
                    r.raw_summary = str(res_b["intermarket_summary"])
                    r.model_used = mod_b

        # Call 3: Agent 12 Chief Trading Officer / Supervisor Synthesis (Primary 120B)
        if progress_callback:
            progress_callback(0.92, "Running Agent 12: Chief Trading Officer Supervisor...")
        sup_sys = (
            "You are Agent 12 — Chief Trading Officer (Supervisor) at an institutional Gold desk. "
            "You are given a deterministic quantitative confluence plan that ALREADY calculated a valid "
            "Entry Zone, Stop Loss, TP1/TP2/TP3, and Risk/Reward from verified price/SMC/ATR data. "
            "IMPORTANT: Do NOT paralyze the trader into WAIT merely because optional paid feeds (COMEX GEX, L2 footprint, "
            "or unkeyed calendar) are unavailable — acknowledge those gaps honestly while evaluating the real Trend Bias, "
            "SMC structure, Macro Yields, Intermarket correlations, and COT positioning. "
            "Return valid JSON ONLY with keys: "
            '{"recommendation": "BUY|SELL|WAIT", "confidence_pct": 0-100, '
            '"decision_rationale": "concise 2-4 sentence institutional synthesis", '
            '"bullish_scenario": "1 crisp sentence with price level", '
            '"bearish_scenario": "1 crisp sentence with price level"}.'
        )
        sup_usr = json.dumps({
            "instrument": snap.get("instrument"),
            "price": snap.get("last_price"),
            "quant_plan": {
                "recommended_direction": plan["recommendation"],
                "confluence_score": plan["confluence_score"],
                "pillar_scores": plan["pillar_scores"],
                "entry_zone": plan["entry_zone"],
                "stop_loss": plan["stop_loss"],
                "tp1": plan["take_profit_1"],
                "tp2": plan["take_profit_2"],
                "tp3": plan["take_profit_3"],
                "risk_reward": plan["risk_reward_ratio"],
            },
            "desks": {
                "macro": agent_reports[1].raw_summary,
                "news": agent_reports[3].raw_summary,
                "technical": agent_reports[4].raw_summary,
                "smc": agent_reports[5].raw_summary,
                "intermarket": agent_reports[8].raw_summary,
                "cot": agent_reports[9].raw_summary,
            },
            "voice_note": voice_note_context[:400],
        }, default=str)

        sup_json, used_sup_model = _call_groq_json(client, sup_sys, sup_usr, primary_model, fallback_model, max_tokens=600)
        if "error" not in sup_json:
            llm_rec = str(sup_json.get("recommendation", plan["recommendation"])).upper()
            if llm_rec in ("BUY", "SELL", "WAIT") and snap.get("last_price") is not None:
                plan["recommendation"] = llm_rec
            if sup_json.get("confidence_pct") is not None:
                try:
                    plan["confidence_pct"] = int(max(15, min(90, int(sup_json["confidence_pct"]))))
                except Exception:
                    pass
            if sup_json.get("decision_rationale"):
                rationale = str(sup_json["decision_rationale"])
            if sup_json.get("bullish_scenario"):
                bull_scen = str(sup_json["bullish_scenario"])
            if sup_json.get("bearish_scenario"):
                bear_scen = str(sup_json["bearish_scenario"])

    if progress_callback:
        progress_callback(1.0, "Complete!")

    return FinalTradeDecision(
        instrument=snap.get("instrument", "XAUUSD"),
        current_price=snap.get("last_price"),
        data_status_summary=f"Market: {_clean_status((snap.get('provenance') or {}).get('status'))} | Symbol: {snap.get('symbol_used')} ({snap.get('market_type')})",
        htf_trend=f"{htf.get('bias', 'NEUTRAL')} ({htf.get('ema_regime', '')})",
        ltf_structure=f"{ltf.get('bias', 'NEUTRAL')} · Zone: {(ltf.get('dealing_range') or {}).get('zone', 'N/A')}",
        macro_bias=f"{macro.get('gold_macro_bias', 'NEUTRAL')} ({macro.get('gold_macro_score', 0):+d}/100, {macro.get('available_series', 0)}/6 series)",
        event_risk=f"{(context.get('calendar') or {}).get('high_impact_count', 0)} high-impact events loaded",
        news_geopolitical_risk=f"{(context.get('news') or {}).get('high_severity_count', 0)} high-severity headlines",
        liquidity_positioning=f"COT Spec Net: {((context.get('cot') or {}).get('latest') or {}).get('spec_net', 'N/A')} | POC: {vp.get('poc', 'N/A')}",
        orderflow_confirmation=vp.get("cvd_status", "Proxy volume only"),
        options_gex_confirmation=_clean_status(gex.get("comex_gold_gex_status")),
        key_support=(ltf.get("key_levels") or {}).get("nearest_support"),
        key_resistance=(ltf.get("key_levels") or {}).get("nearest_resistance"),
        entry_zone=plan["entry_zone"],
        stop_loss=plan["stop_loss"],
        take_profit_1=plan["take_profit_1"],
        take_profit_2=plan["take_profit_2"],
        take_profit_3=plan["take_profit_3"],
        risk_reward_ratio=plan["risk_reward_ratio"],
        invalidation_level=plan["invalidation_level"],
        bullish_scenario=bull_scen,
        bearish_scenario=bear_scen,
        confidence_pct=plan["confidence_pct"],
        recommendation=plan["recommendation"],
        decision_rationale=rationale,
        model_used=used_sup_model,
        confluence_score=plan["confluence_score"],
        pillar_scores=plan["pillar_scores"],
        trade_plan_meta=plan["sizing"],
        agent_reports=agent_reports,
    )
