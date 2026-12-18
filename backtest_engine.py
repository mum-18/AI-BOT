"""
MacroPilot AI — Lightweight Vectorized Strategy Backtest Engine.

Tests a transparent EMA + RSI + Structure momentum baseline directly on the
loaded historical OHLCV bars (zero look-ahead bias: signals shift by 1 bar).
"""

from __future__ import annotations

from typing import Any, Dict

import numpy as np
import pandas as pd

from smc_engine import compute_indicators


def run_baseline_backtest(
    df: pd.DataFrame,
    initial_capital: float = 10000.0,
    fee_bps: float = 2.0,
    fast_ema: int = 20,
    slow_ema: int = 50,
    rsi_filter: bool = True,
) -> Dict[str, Any]:
    """Run vectorized EMA crossover (+ optional RSI filter) backtest with 1-bar shift."""
    if df.empty or len(df) < max(slow_ema + 10, 60):
        return {"status": "INSUFFICIENT_DATA", "reason": "Need at least 60+ bars for backtest."}

    data = compute_indicators(df).copy()
    data["EMA_FAST"] = data["Close"].ewm(span=fast_ema, adjust=False).mean()
    data["EMA_SLOW"] = data["Close"].ewm(span=slow_ema, adjust=False).mean()

    long_sig = data["EMA_FAST"] > data["EMA_SLOW"]
    short_sig = data["EMA_FAST"] < data["EMA_SLOW"]
    if rsi_filter:
        long_sig = long_sig & (data["RSI14"] > 48) & (data["RSI14"] < 75)
        short_sig = short_sig & (data["RSI14"] < 52) & (data["RSI14"] > 25)

    data["position"] = np.where(long_sig, 1.0, np.where(short_sig, -1.0, 0.0))
    # Strict shift(1) to eliminate look-ahead bias
    data["pos_held"] = data["position"].shift(1).fillna(0.0)
    data["market_ret"] = data["Close"].pct_change().fillna(0.0)
    data["trades"] = data["pos_held"].diff().abs().fillna(0.0)
    fee_rate = fee_bps / 10000.0
    data["strat_ret"] = data["pos_held"] * data["market_ret"] - data["trades"] * fee_rate
    data["equity"] = initial_capital * (1.0 + data["strat_ret"]).cumprod()
    data["bh_equity"] = initial_capital * (1.0 + data["market_ret"]).cumprod()

    # Metrics
    running_max = data["equity"].cummax()
    drawdown = (data["equity"] - running_max) / running_max
    max_dd_pct = float(drawdown.min() * 100.0)

    total_ret_pct = float((data["equity"].iloc[-1] / initial_capital - 1.0) * 100.0)
    bh_ret_pct = float((data["bh_equity"].iloc[-1] / initial_capital - 1.0) * 100.0)

    ret_std = float(data["strat_ret"].std())
    sharpe = float((data["strat_ret"].mean() / ret_std) * np.sqrt(252)) if ret_std > 1e-10 else 0.0

    neg_std = float(data["strat_ret"][data["strat_ret"] < 0].std())
    sortino = float((data["strat_ret"].mean() / neg_std) * np.sqrt(252)) if neg_std > 1e-10 else 0.0

    active_bars = data[data["pos_held"] != 0]
    win_rate_bar = float((active_bars["strat_ret"] > 0).mean() * 100.0) if not active_bars.empty else 0.0
    gross_profit = float(active_bars.loc[active_bars["strat_ret"] > 0, "strat_ret"].sum())
    gross_loss = float(-active_bars.loc[active_bars["strat_ret"] < 0, "strat_ret"].sum())
    profit_factor = float(gross_profit / gross_loss) if gross_loss > 1e-9 else 0.0

    return {
        "status": "OK",
        "curve_df": data[["equity", "bh_equity", "pos_held"]],
        "metrics": {
            "initial_capital": round(initial_capital, 2),
            "final_equity": round(float(data["equity"].iloc[-1]), 2),
            "total_return_pct": round(total_ret_pct, 2),
            "buy_hold_return_pct": round(bh_ret_pct, 2),
            "max_drawdown_pct": round(max_dd_pct, 2),
            "sharpe_approx": round(sharpe, 2),
            "sortino_approx": round(sortino, 2),
            "bar_win_rate_pct": round(win_rate_bar, 1),
            "profit_factor": round(profit_factor, 2),
            "total_transitions": int(data["trades"].sum()),
        },
        "caveat": "Illustrative bar-level backtest (no slippage/spread spike modeling; annualized using sqrt(252)). Not a guarantee of future performance.",
    }
