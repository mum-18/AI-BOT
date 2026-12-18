"""
MacroPilot AI — Technical Analysis & Smart Money Concepts (SMC/ICT) Engine.

Quantitatively detects:
- EMA (20, 50, 200), RSI (14), MACD (12, 26, 9), ATR (14), Anchored Session VWAP
- Swing Highs / Swing Lows (fractal pivot confirmation)
- Break of Structure (BOS), Change of Character (CHoCH), Market Structure Shift (MSS)
- Fair Value Gaps (FVG) with fill/mitigation status
- Bullish / Bearish Order Blocks (OB) & Breaker Blocks
- Liquidity Sweeps (Stop Hunts above prior swing highs / below prior swing lows)
- Inducement (IDM) minor pivot sweep before structure continuation
- Premium / Discount / Equilibrium dealing range
- Supply & Demand Zones
"""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd


def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Append standard institutional technical indicators to OHLCV DataFrame."""
    out = df.copy()
    if out.empty or len(out) < 20:
        return out

    close = out["Close"]
    high = out["High"]
    low = out["Low"]
    vol = out["Volume"] if "Volume" in out.columns else pd.Series(0.0, index=out.index)

    out["EMA20"] = close.ewm(span=20, adjust=False).mean()
    out["EMA50"] = close.ewm(span=50, adjust=False).mean()
    out["EMA200"] = close.ewm(span=200, adjust=False).mean()

    # RSI 14
    delta = close.diff()
    gain = delta.clip(lower=0.0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0.0)).ewm(alpha=1 / 14, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    out["RSI14"] = (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)

    # MACD 12/26/9
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    out["MACD"] = ema12 - ema26
    out["MACD_SIGNAL"] = out["MACD"].ewm(span=9, adjust=False).mean()
    out["MACD_HIST"] = out["MACD"] - out["MACD_SIGNAL"]

    # ATR 14
    tr = pd.concat(
        [
            high - low,
            (high - close.shift(1)).abs(),
            (low - close.shift(1)).abs(),
        ],
        axis=1,
    ).max(axis=1)
    out["ATR14"] = tr.ewm(alpha=1 / 14, adjust=False).mean()

    # Rolling/Cumulative VWAP (falls back to equal-weighted typical price when volume is zero)
    tp = (high + low + close) / 3.0
    if vol.sum() > 0:
        session_key = out.index.date if hasattr(out.index, "date") else pd.Series(0, index=out.index)
        tpv = tp * vol
        out["VWAP"] = tpv.groupby(session_key).cumsum() / vol.groupby(session_key).cumsum().replace(0, np.nan)
        out["VWAP"] = out["VWAP"].fillna(tp)
    else:
        out["VWAP"] = np.nan

    return out


def detect_swings(df: pd.DataFrame, left: int = 3, right: int = 3) -> Dict[str, List[Dict[str, Any]]]:
    highs: List[Dict[str, Any]] = []
    lows: List[Dict[str, Any]] = []
    n = len(df)
    if n < left + right + 1:
        return {"swing_highs": highs, "swing_lows": lows}

    h_arr = df["High"].values
    l_arr = df["Low"].values
    idx = df.index

    for i in range(left, n - right):
        window_h = h_arr[i - left : i + right + 1]
        window_l = l_arr[i - left : i + right + 1]
        if h_arr[i] == np.max(window_h) and np.sum(window_h == h_arr[i]) == 1:
            highs.append({"pos": i, "time": idx[i], "price": float(h_arr[i])})
        if l_arr[i] == np.min(window_l) and np.sum(window_l == l_arr[i]) == 1:
            lows.append({"pos": i, "time": idx[i], "price": float(l_arr[i])})

    return {"swing_highs": highs, "swing_lows": lows}


def analyze_smc(df: pd.DataFrame, left: int = 3, right: int = 3) -> Dict[str, Any]:
    """Run full quantitative SMC/ICT detection suite on OHLCV dataframe."""
    if df.empty or len(df) < 30:
        return {"status": "INSUFFICIENT_DATA", "bias": "NEUTRAL", "events": [], "fvgs": [], "order_blocks": [], "sweeps": [], "zones": {}}

    ind_df = compute_indicators(df)
    swings = detect_swings(ind_df, left=left, right=right)
    sh = swings["swing_highs"]
    sl = swings["swing_lows"]

    closes = ind_df["Close"].values
    highs = ind_df["High"].values
    lows = ind_df["Low"].values
    opens = ind_df["Open"].values
    idx = ind_df.index

    # 1. Structure events: BOS, CHoCH, MSS
    structure_events: List[Dict[str, Any]] = []
    trend = "NEUTRAL"
    last_sh = sh[0]["price"] if sh else float(np.max(highs[:10]))
    last_sl = sl[0]["price"] if sl else float(np.min(lows[:10]))
    sh_ptr, sl_ptr = 0, 0

    for i in range(1, len(ind_df)):
        while sh_ptr < len(sh) and sh[sh_ptr]["pos"] <= i - right:
            last_sh = sh[sh_ptr]["price"]
            sh_ptr += 1
        while sl_ptr < len(sl) and sl[sl_ptr]["pos"] <= i - right:
            last_sl = sl[sl_ptr]["price"]
            sl_ptr += 1

        c_prev, c_now = closes[i - 1], closes[i]
        if c_prev <= last_sh and c_now > last_sh:
            evt_type = "CHoCH_BULL" if trend == "BEARISH" else "BOS_BULL"
            structure_events.append({
                "type": evt_type,
                "label": "MSS/CHoCH ↑" if evt_type == "CHoCH_BULL" else "BOS ↑",
                "pos": i,
                "time": idx[i],
                "price": float(last_sh),
                "direction": "BULLISH",
            })
            trend = "BULLISH"
        elif c_prev >= last_sl and c_now < last_sl:
            evt_type = "CHoCH_BEAR" if trend == "BULLISH" else "BOS_BEAR"
            structure_events.append({
                "type": evt_type,
                "label": "MSS/CHoCH ↓" if evt_type == "CHoCH_BEAR" else "BOS ↓",
                "pos": i,
                "time": idx[i],
                "price": float(last_sl),
                "direction": "BEARISH",
            })
            trend = "BEARISH"

    # 2. Fair Value Gaps (FVG) — 3-candle imbalance with mitigation check
    fvgs: List[Dict[str, Any]] = []
    for i in range(2, len(ind_df)):
        # Bullish FVG: candle[i].low > candle[i-2].high
        if lows[i] > highs[i - 2]:
            bottom, top = float(highs[i - 2]), float(lows[i])
            mitigated = bool(np.any(lows[i + 1 :] <= bottom)) if i + 1 < len(ind_df) else False
            fvgs.append({
                "type": "BULL_FVG",
                "start_time": idx[i - 2],
                "end_time": idx[min(i + 12, len(ind_df) - 1)],
                "top": round(top, 4),
                "bottom": round(bottom, 4),
                "mid": round((top + bottom) / 2.0, 4),
                "mitigated": mitigated,
            })
        # Bearish FVG: candle[i].high < candle[i-2].low
        elif highs[i] < lows[i - 2]:
            top, bottom = float(lows[i - 2]), float(highs[i])
            mitigated = bool(np.any(highs[i + 1 :] >= top)) if i + 1 < len(ind_df) else False
            fvgs.append({
                "type": "BEAR_FVG",
                "start_time": idx[i - 2],
                "end_time": idx[min(i + 12, len(ind_df) - 1)],
                "top": round(top, 4),
                "bottom": round(bottom, 4),
                "mid": round((top + bottom) / 2.0, 4),
                "mitigated": mitigated,
            })

    active_fvgs = [f for f in fvgs if not f["mitigated"]][-8:]

    # 3. Order Blocks (last opposite candle before BOS/CHoCH impulse) + Breaker check
    order_blocks: List[Dict[str, Any]] = []
    for evt in structure_events[-12:]:
        pos = evt["pos"]
        lookback = range(max(0, pos - 12), pos)
        if evt["direction"] == "BULLISH":
            for j in reversed(list(lookback)):
                if closes[j] < opens[j]:  # last bearish candle
                    top, bottom = float(highs[j]), float(lows[j])
                    broken = bool(np.any(closes[pos + 1 :] < bottom)) if pos + 1 < len(ind_df) else False
                    order_blocks.append({
                        "type": "BREAKER_BEAR" if broken else "BULL_OB",
                        "time": idx[j],
                        "top": round(top, 4),
                        "bottom": round(bottom, 4),
                        "broken": broken,
                    })
                    break
        else:
            for j in reversed(list(lookback)):
                if closes[j] > opens[j]:  # last bullish candle
                    top, bottom = float(highs[j]), float(lows[j])
                    broken = bool(np.any(closes[pos + 1 :] > top)) if pos + 1 < len(ind_df) else False
                    order_blocks.append({
                        "type": "BREAKER_BULL" if broken else "BEAR_OB",
                        "time": idx[j],
                        "top": round(top, 4),
                        "bottom": round(bottom, 4),
                        "broken": broken,
                    })
                    break

    # 4. Liquidity Sweeps (wick pierces prior swing high/low, closes back inside)
    sweeps: List[Dict[str, Any]] = []
    for sh_pt in sh[-12:]:
        p_pos, p_price = sh_pt["pos"], sh_pt["price"]
        for k in range(p_pos + right + 1, min(len(ind_df), p_pos + 35)):
            if highs[k] > p_price and closes[k] < p_price:
                sweeps.append({
                    "type": "BSL_SWEEP",
                    "label": "BSL Sweep",
                    "time": idx[k],
                    "price": round(float(highs[k]), 4),
                    "level_swept": round(p_price, 4),
                })
                break
    for sl_pt in sl[-12:]:
        p_pos, p_price = sl_pt["pos"], sl_pt["price"]
        for k in range(p_pos + right + 1, min(len(ind_df), p_pos + 35)):
            if lows[k] < p_price and closes[k] > p_price:
                sweeps.append({
                    "type": "SSL_SWEEP",
                    "label": "SSL Sweep",
                    "time": idx[k],
                    "price": round(float(lows[k]), 4),
                    "level_swept": round(p_price, 4),
                })
                break

    # 5. Dealing Range: Premium / Discount / Equilibrium
    recent_window = ind_df.tail(min(80, len(ind_df)))
    range_high = float(recent_window["High"].max())
    range_low = float(recent_window["Low"].min())
    eq = (range_high + range_low) / 2.0
    last_price = float(closes[-1])
    range_pos_pct = ((last_price - range_low) / max(range_high - range_low, 1e-9)) * 100.0
    if range_pos_pct > 62:
        zone_label = "PREMIUM"
    elif range_pos_pct < 38:
        zone_label = "DISCOUNT"
    else:
        zone_label = "EQUILIBRIUM"

    # 6. Technical summary snapshot
    last_row = ind_df.iloc[-1]
    ema_trend = "BULLISH" if last_row["EMA20"] > last_row["EMA50"] else "BEARISH"
    if last_row["Close"] > last_row["EMA200"] and ema_trend == "BULLISH":
        ema_regime = "STRONG_BULLISH"
    elif last_row["Close"] < last_row["EMA200"] and ema_trend == "BEARISH":
        ema_regime = "STRONG_BEARISH"
    else:
        ema_regime = f"MIXED_{ema_trend}"

    # Inducement (IDM): most recent minor un-swept/swept swing pivot opposite trend
    idm = None
    if trend == "BULLISH" and sl:
        idm = {"side": "SELL_SIDE_IDM", "price": round(sl[-1]["price"], 4), "time": str(sl[-1]["time"])}
    elif trend == "BEARISH" and sh:
        idm = {"side": "BUY_SIDE_IDM", "price": round(sh[-1]["price"], 4), "time": str(sh[-1]["time"])}

    return {
        "status": "OK",
        "df": ind_df,
        "bias": trend,
        "ema_regime": ema_regime,
        "last_price": round(last_price, 4),
        "indicators": {
            "EMA20": round(float(last_row["EMA20"]), 4),
            "EMA50": round(float(last_row["EMA50"]), 4),
            "EMA200": round(float(last_row["EMA200"]), 4),
            "RSI14": round(float(last_row["RSI14"]), 2),
            "MACD": round(float(last_row["MACD"]), 4),
            "MACD_SIGNAL": round(float(last_row["MACD_SIGNAL"]), 4),
            "MACD_HIST": round(float(last_row["MACD_HIST"]), 4),
            "ATR14": round(float(last_row["ATR14"]), 4),
            "VWAP": round(float(last_row["VWAP"]), 4) if pd.notna(last_row["VWAP"]) else None,
        },
        "swing_highs": sh[-8:],
        "swing_lows": sl[-8:],
        "structure_events": structure_events[-12:],
        "fvgs": active_fvgs,
        "all_fvg_count": len(fvgs),
        "order_blocks": order_blocks[-6:],
        "sweeps": sweeps[-8:],
        "inducement": idm,
        "dealing_range": {
            "range_high": round(range_high, 4),
            "range_low": round(range_low, 4),
            "equilibrium": round(eq, 4),
            "position_pct": round(range_pos_pct, 1),
            "zone": zone_label,
        },
        "key_levels": {
            "nearest_resistance": round(max([s["price"] for s in sh[-5:] if s["price"] > last_price], default=range_high), 4),
            "nearest_support": round(min([s["price"] for s in sl[-5:] if s["price"] < last_price], default=range_low), 4),
        },
    }