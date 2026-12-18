"""
MacroPilot AI — Multi-Asset Automated Trade Setup Scanner (Render + Local Safe).

Scans Forex, Metals, Energy, Indices & Crypto across HTF/LTF:
- Integrates SMC/ICT (BOS, CHoCH, FVG, OB, Sweeps, Equilibrium)
- Integrates Macro Yields (FRED -> US Treasury CSV -> yfinance)
- Integrates Volume Profile (POC, VAH, VAL — proxy volume transparency)
- Integrates GEX Proxy Status (GLD ETF OI; never substitutes SPX GEX for COMEX)
- Integrates CFTC COT Weekly Tilt & Intermarket Correlations
- Computes strict 1:2 Risk/Reward setups with Halfway Partial Close target (2%–3% profit)
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List

import streamlit as st

from data_engine import INSTRUMENT_MAP, build_market_snapshot, fetch_ohlcv
from gex_engine import fetch_gold_options_gex
from institutional_research import fetch_multi_asset_cot
from intermarket_engine import compute_intermarket_matrix
from macro_engine import build_macro_dashboard_bundle
from orderflow_engine import compute_volume_profile
from risk_engine import calculate_position_sizing
from smc_engine import analyze_smc

logger = logging.getLogger("macropilot.auto_scanner")

DEFAULT_SCAN_LIST: List[str] = [
    "XAUUSD (COMEX Proxy GC=F)",
    "XAGUSD (Silver SI=F)",
    "EURUSD",
    "GBPUSD",
    "USDJPY",
    "WTI Crude Oil",
    "S&P 500",
    "NASDAQ 100",
    "BTCUSD",
]


def _pick_setup_type(smc_ltf: Dict[str, Any], htf_bias: str, macro_score: int, is_gold: bool) -> str:
    if smc_ltf.get("sweeps"):
        return "LIQUIDITY_SWEEP_MSS"
    if is_gold and abs(macro_score) >= 20:
        return "MACRO_REAL_YIELD_DIVERGENCE"
    if smc_ltf.get("fvgs") or smc_ltf.get("order_blocks"):
        return "TREND_SMC_CONTINUATION"
    return f"TREND_{htf_bias}"


@st.cache_data(ttl=240, show_spinner=False)
def run_multi_asset_scan(
    symbols: tuple[str, ...] | None = None,
    ltf: str = "1h",
    htf: str = "4h",
    account_balance: float = 10000.0,
    risk_pct: float = 1.0,
    rr_ratio: float = 2.0,
    partial_profit_pct: float = 2.0,
) -> Dict[str, Any]:
    """
    Scan multiple Forex & Commodity instruments and return ranked trade setups
    with strict 1:2 R:R, Halfway Partial Close levels, and full provenance.
    """
    scan_keys = list(symbols or DEFAULT_SCAN_LIST)
    macro_bundle = build_macro_dashboard_bundle()
    inter_bundle = compute_intermarket_matrix()
    cot_multi = fetch_multi_asset_cot()
    gex_bundle = fetch_gold_options_gex()

    cot_map = {r["Market"]: r for r in (cot_multi.get("rows") or [])}
    macro_score = int(macro_bundle.get("gold_macro_score", 0) or 0)
    dxy_corr = (inter_bundle.get("gold_correlations") or {}).get("DXY")

    results: List[Dict[str, Any]] = []
    for key in scan_keys:
        meta = INSTRUMENT_MAP.get(key)
        if not meta:
            continue
        try:
            df_l, prov_l = fetch_ohlcv(key, timeframe=ltf)
            df_h, _ = fetch_ohlcv(key, timeframe=htf)
            if df_l.empty or df_h.empty:
                continue

            snap = build_market_snapshot(key, ltf, df_l, prov_l)
            smc_l = analyze_smc(df_l)
            smc_h = analyze_smc(df_h)
            vp = compute_volume_profile(df_l, market_type=meta["market_type"])

            price = snap.last_price
            if price is None or price <= 0:
                continue

            htf_bias = str(smc_h.get("bias", "NEUTRAL")).upper()
            ltf_bias = str(smc_l.get("bias", "NEUTRAL")).upper()
            htf_ema = str(smc_h.get("ema_regime", "")).upper()
            rsi = float((smc_l.get("indicators") or {}).get("RSI14", 50.0))
            atr = float((smc_l.get("indicators") or {}).get("ATR14") or (price * 0.004))
            atr = max(atr, price * 0.0012)
            zone = str((smc_l.get("dealing_range") or {}).get("zone", "EQUILIBRIUM"))

            # Multi-factor institutional score (-100 to +100)
            score = 0
            if htf_bias == "BULLISH":
                score += 28
            elif htf_bias == "BEARISH":
                score -= 28
            if "STRONG_BULLISH" in htf_ema:
                score += 12
            elif "STRONG_BEARISH" in htf_ema:
                score -= 12
            if ltf_bias == "BULLISH":
                score += 20
            elif ltf_bias == "BEARISH":
                score -= 20
            if 52 <= rsi <= 68:
                score += 8
            elif 32 <= rsi <= 48:
                score -= 8
            if zone == "DISCOUNT":
                score += 8
            elif zone == "PREMIUM":
                score -= 8

            # Macro & COT overlay tailored by instrument class
            is_gold = "XAU" in key
            is_metal = is_gold or "XAG" in key
            cot_tilt = "N/A"
            if is_metal:
                score += int(round(macro_score * 0.20))
                cot_row = cot_map.get("GOLD (COMEX)" if is_gold else "SILVER (COMEX)")
                if cot_row:
                    cot_tilt = cot_row["Weekly Tilt"]
                    score += 6 if cot_tilt == "BULLISH" else (-6 if cot_tilt == "BEARISH" else 0)
            elif "EURUSD" in key or "GBPUSD" in key:
                cot_row = cot_map.get("EUR FX (CME)" if "EUR" in key else "GBP FX (CME)")
                if cot_row:
                    cot_tilt = cot_row["Weekly Tilt"]
                    score += 6 if cot_tilt == "BULLISH" else (-6 if cot_tilt == "BEARISH" else 0)
            elif "USDJPY" in key:
                cot_row = cot_map.get("JPY FX (CME)")
                if cot_row:
                    # Strong JPY futures net long = bearish USDJPY
                    cot_tilt = "BEARISH_USDJPY" if cot_row["Weekly Tilt"] == "BULLISH" else "BULLISH_USDJPY"
                    score -= 6 if cot_row["Weekly Tilt"] == "BULLISH" else 6
            elif "WTI" in key:
                cot_row = cot_map.get("WTI CRUDE (NYMEX)")
                if cot_row:
                    cot_tilt = cot_row["Weekly Tilt"]
                    score += 6 if cot_tilt == "BULLISH" else (-6 if cot_tilt == "BEARISH" else 0)

            score = max(-100, min(100, score))

            if score >= 25:
                signal = "BUY"
                direction = "BUY"
                conf = min(86, 52 + abs(score) // 2)
            elif score <= -25:
                signal = "SELL"
                direction = "SELL"
                conf = min(86, 52 + abs(score) // 2)
            else:
                signal = "WAIT"
                direction = "BUY" if score >= 0 else "SELL"
                conf = max(35, min(55, 38 + abs(score) // 2))

            # Strict 1:2 Risk/Reward geometry anchored to ATR & SMC levels
            sl_dist = 1.5 * atr
            if direction == "BUY":
                sl = round(price - sl_dist, 4)
                tp1_half = round(price + sl_dist * 1.0, 4)
                tp2_final = round(price + sl_dist * rr_ratio, 4)
            else:
                sl = round(price + sl_dist, 4)
                tp1_half = round(price - sl_dist * 1.0, 4)
                tp2_final = round(price - sl_dist * rr_ratio, 4)

            sized = calculate_position_sizing(
                instrument_key=key,
                account_balance=account_balance,
                risk_pct=risk_pct,
                entry_price=price,
                stop_loss=sl,
                take_profit_1=tp1_half,
                take_profit_2=tp2_final,
                direction=direction,
            )

            setup_type = _pick_setup_type(smc_l, htf_bias, macro_score, is_gold)
            entry_zone = f"{price - 0.25 * atr:.2f} – {price + 0.25 * atr:.2f}" if price > 50 else f"{price - 0.25 * atr:.4f} – {price + 0.25 * atr:.4f}"
            gex_note = (
                f"GLD P/C OI: {(gex_bundle.get('gld_etf_oi_proxy') or {}).get('put_call_oi_ratio', 'N/A')} (Proxy)"
                if is_gold
                else "N/A (No Free Options GEX)"
            )

            results.append({
                "instrument": key,
                "category": meta.get("category", "Other"),
                "mt5_symbol": meta.get("mt5_symbol", key),
                "signal": signal,
                "direction": direction,
                "score": score,
                "confidence_pct": conf,
                "price": round(price, 4),
                "entry_zone": entry_zone,
                "stop_loss": sl,
                "tp1_partial": tp1_half,
                "tp2_final": tp2_final,
                "rr_ratio": rr_ratio,
                "lots": sized.get("suggested_lots", 0.01),
                "htf_bias": htf_bias,
                "ltf_bias": ltf_bias,
                "zone": zone,
                "poc": vp.get("poc"),
                "cot_tilt": cot_tilt,
                "gex_status": gex_note,
                "setup_type": setup_type,
                "data_status": str(prov_l.status.value),
                "partial_trigger_pct": partial_profit_pct,
                "rationale": f"{setup_type} | HTF {htf_bias} / LTF {ltf_bias} in {zone} | RSI {rsi:.1f} | COT {cot_tilt} | DXY corr {dxy_corr}",
            })
        except Exception as exc:
            logger.warning("Scanner skipped %s: %s", key, exc)
            continue

    results.sort(key=lambda x: abs(x["score"]), reverse=True)
    return {
        "setups": results,
        "macro_score": macro_score,
        "macro_bias": macro_bundle.get("gold_macro_bias", "NEUTRAL"),
        "cot_rows": cot_multi.get("rows", []),
        "cot_provenance": cot_multi.get("provenance", {}),
        "actionable_count": sum(1 for r in results if r["signal"] in ("BUY", "SELL")),
    }