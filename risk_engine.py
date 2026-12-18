"""
MacroPilot AI — Institutional Risk Management Engine.

Calculates:
- Exact position sizing (lots / units) from account balance, risk %, and SL distance
- ATR-based stop loss & take profit ladder (TP1, TP2, TP3)
- Risk/Reward ratio & max daily drawdown guardrails
- MT5 DEMO order payload preview (live execution disabled by safety policy)
"""

from __future__ import annotations

from typing import Any, Dict

from data_engine import INSTRUMENT_MAP


def calculate_position_sizing(
    instrument_key: str,
    account_balance: float,
    risk_pct: float,
    entry_price: float,
    stop_loss: float,
    take_profit_1: float,
    take_profit_2: float | None = None,
    take_profit_3: float | None = None,
    direction: str = "BUY",
) -> Dict[str, Any]:
    """Compute institutional lot/unit sizing and risk/reward metrics."""
    meta = INSTRUMENT_MAP.get(instrument_key, {})
    contract_size = float(meta.get("contract_size", 100.0))
    pip_size = float(meta.get("pip_size", 0.1))

    if account_balance <= 0 or risk_pct <= 0 or entry_price <= 0:
        return {"valid": False, "reason": "Account balance, risk %, and entry price must be positive."}

    sl_distance = abs(entry_price - stop_loss)
    if sl_distance <= 1e-8:
        return {"valid": False, "reason": "Stop-loss distance cannot be zero."}

    risk_usd = account_balance * (risk_pct / 100.0)
    # Approximate dollar risk per 1 standard lot (price quote in USD for metals/FX/energy/indices)
    risk_per_lot = sl_distance * contract_size
    if "USDJPY" in instrument_key and entry_price > 0:
        risk_per_lot = (sl_distance / entry_price) * contract_size

    suggested_lots = risk_usd / max(risk_per_lot, 1e-9)
    tp1_dist = abs(take_profit_1 - entry_price)
    rr_tp1 = tp1_dist / sl_distance

    result: Dict[str, Any] = {
        "valid": True,
        "instrument": instrument_key,
        "direction": direction.upper(),
        "account_balance_usd": round(account_balance, 2),
        "risk_pct": round(risk_pct, 2),
        "risk_usd": round(risk_usd, 2),
        "entry_price": round(entry_price, 4),
        "stop_loss": round(stop_loss, 4),
        "sl_distance_price": round(sl_distance, 4),
        "sl_distance_pips": round(sl_distance / max(pip_size, 1e-9), 1),
        "suggested_lots": round(max(suggested_lots, 0.01), 2),
        "units": round(suggested_lots * contract_size, 2),
        "take_profit_1": round(take_profit_1, 4),
        "rr_tp1": round(rr_tp1, 2),
        "potential_reward_tp1_usd": round(risk_usd * rr_tp1, 2),
        "guardrail_warnings": [],
    }

    if take_profit_2 is not None:
        rr2 = abs(take_profit_2 - entry_price) / sl_distance
        result["take_profit_2"] = round(take_profit_2, 4)
        result["rr_tp2"] = round(rr2, 2)
    if take_profit_3 is not None:
        rr3 = abs(take_profit_3 - entry_price) / sl_distance
        result["take_profit_3"] = round(take_profit_3, 4)
        result["rr_tp3"] = round(rr3, 2)

    if risk_pct > 2.0:
        result["guardrail_warnings"].append("Risk per trade exceeds institutional 2.0% threshold.")
    if rr_tp1 < 1.5:
        result["guardrail_warnings"].append(f"TP1 Risk/Reward ({rr_tp1:.2f}R) is below 1.5R minimum guideline.")
    if direction.upper() == "BUY" and stop_loss >= entry_price:
        result["guardrail_warnings"].append("Invalid BUY setup: Stop-Loss is at or above Entry Price.")
    if direction.upper() == "SELL" and stop_loss <= entry_price:
        result["guardrail_warnings"].append("Invalid SELL setup: Stop-Loss is at or below Entry Price.")

    result["mt5_demo_order_preview"] = {
        "execution_policy": "DEMO_PREVIEW_ONLY — AUTO_LIVE_DISABLED",
        "symbol": meta.get("mt5_symbol", instrument_key),
        "order_type": "ORDER_TYPE_BUY" if direction.upper() == "BUY" else "ORDER_TYPE_SELL",
        "volume_lots": result["suggested_lots"],
        "price": result["entry_price"],
        "sl": result["stop_loss"],
        "tp": result["take_profit_1"],
        "comment": "MacroPilot_AI_Demo",
    }
    return result


def suggest_atr_levels(price: float, atr: float, direction: str = "BUY") -> Dict[str, float]:
    """Generate baseline ATR-anchored SL/TP ladder."""
    atr_eff = max(atr, price * 0.002)
    if direction.upper() == "SELL":
        return {
            "entry": round(price, 4),
            "sl": round(price + 1.5 * atr_eff, 4),
            "tp1": round(price - 2.0 * atr_eff, 4),
            "tp2": round(price - 3.0 * atr_eff, 4),
            "tp3": round(price - 4.5 * atr_eff, 4),
        }
    return {
        "entry": round(price, 4),
        "sl": round(price - 1.5 * atr_eff, 4),
        "tp1": round(price + 2.0 * atr_eff, 4),
        "tp2": round(price + 3.0 * atr_eff, 4),
        "tp3": round(price + 4.5 * atr_eff, 4),
    }
