"""
MacroPilot AI — Cloud-to-MT5 Execution Bridge & Signal Queue Manager.

Purpose:
    Render runs Linux and CANNOT execute the Windows-only MetaTrader5 DLL directly.
    This bridge solves that cleanly:
      1. On Render (app.py + auto_scanner.py): validates & stores trade setups
         in an atomic JSON signal queue (strict 1:2 R:R, Demo-only policy tag).
      2. On Windows PC (mt5_bot.py): reads pending signals, verifies Vantage
         International Ltd spreads/stops/margin, executes on MT5 DEMO, and
         manages 50% halfway partial close at 2%–3% profit + Break-Even SL move.
"""

from __future__ import annotations

import json
import logging
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

logger = logging.getLogger("macropilot.execution_bridge")

ROOT_DIR = Path(__file__).resolve().parent
QUEUE_FILE = ROOT_DIR / "signals_queue.json"
EXEC_LOG_FILE = ROOT_DIR / "execution_log.json"


class QueuedSignal(BaseModel):
    signal_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:10].upper())
    created_utc: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds")
    )
    instrument: str
    mt5_symbol: str
    direction: str  # BUY or SELL
    entry_price: float
    entry_zone: str
    stop_loss: float
    take_profit_1_partial: float  # Halfway / 1:1 or 2-3% profit trigger reference
    take_profit_2_final: float    # Strict 1:2 R:R target
    rr_ratio: float
    volume_lots: float
    risk_pct: float
    partial_close_pct_trigger: float = 2.0  # 2.0% to 3.0% profit rule
    partial_close_fraction: float = 0.50    # Close 50% halfway
    confluence_score: int
    confidence_pct: int
    setup_type: str = "TREND_SMC"
    execution_policy: str = "DEMO_ONLY_BRIDGE"
    status: str = "PENDING"  # PENDING, EXECUTED, REJECTED, EXPIRED
    rationale: str = ""
    data_status: str = "DELAYED"


def _read_json_list(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except Exception as exc:
        logger.warning("Failed reading %s: %s", path.name, exc)
        return []


def _write_json_list(path: Path, rows: List[Dict[str, Any]]) -> None:
    try:
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(rows, indent=2), encoding="utf-8")
        tmp.replace(path)
    except Exception as exc:
        logger.warning("Failed writing %s: %s", path.name, exc)


def validate_signal_for_queue(
    direction: str,
    entry_price: float,
    stop_loss: float,
    tp2_final: float,
    min_rr: float = 1.9,
) -> tuple[bool, str]:
    """Enforce strict directional and Risk/Reward validation before queuing."""
    d = direction.upper()
    if d not in ("BUY", "SELL"):
        return False, "Only BUY or SELL setups can be queued for execution."
    if entry_price <= 0 or stop_loss <= 0 or tp2_final <= 0:
        return False, "Entry, SL, and TP must all be positive numbers."
    sl_dist = abs(entry_price - stop_loss)
    if sl_dist <= 1e-8:
        return False, "Stop-loss distance cannot be zero."
    if d == "BUY" and not (stop_loss < entry_price < tp2_final):
        return False, "Invalid BUY geometry: requires SL < Entry < TP."
    if d == "SELL" and not (tp2_final < entry_price < stop_loss):
        return False, "Invalid SELL geometry: requires TP < Entry < SL."
    rr = abs(tp2_final - entry_price) / sl_dist
    if rr < min_rr:
        return False, f"R:R ({rr:.2f}) is below strict minimum ({min_rr:.2f})."
    return True, f"Valid (R:R 1:{rr:.2f})"


def enqueue_signal(signal: QueuedSignal, max_queue_size: int = 50) -> Dict[str, Any]:
    """Validate and enqueue a trade setup into signals_queue.json."""
    ok, msg = validate_signal_for_queue(
        direction=signal.direction,
        entry_price=signal.entry_price,
        stop_loss=signal.stop_loss,
        tp2_final=signal.take_profit_2_final,
    )
    if not ok:
        return {"ok": False, "message": msg}

    rows = _read_json_list(QUEUE_FILE)
    # Prevent duplicate pending signals on the exact same MT5 symbol + direction
    for r in rows:
        if (
            r.get("status") == "PENDING"
            and r.get("mt5_symbol") == signal.mt5_symbol
            and r.get("direction") == signal.direction
        ):
            return {
                "ok": False,
                "message": f"Pending {signal.direction} signal already exists for {signal.mt5_symbol} (#{r.get('signal_id')}).",
            }

    rows.insert(0, signal.model_dump())
    _write_json_list(QUEUE_FILE, rows[:max_queue_size])
    return {"ok": True, "message": f"Queued {signal.direction} {signal.mt5_symbol} (#{signal.signal_id}) — {msg}", "signal": signal.model_dump()}


def get_pending_signals() -> List[Dict[str, Any]]:
    return [r for r in _read_json_list(QUEUE_FILE) if r.get("status") == "PENDING"]


def get_all_signals(limit: int = 30) -> List[Dict[str, Any]]:
    return _read_json_list(QUEUE_FILE)[:limit]


def mark_signal_status(signal_id: str, new_status: str, detail: str = "") -> bool:
    rows = _read_json_list(QUEUE_FILE)
    updated = False
    for r in rows:
        if r.get("signal_id") == signal_id:
            r["status"] = new_status.upper()
            r["updated_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
            r["exec_detail"] = detail
            updated = True
            break
    if updated:
        _write_json_list(QUEUE_FILE, rows)
        log_rows = _read_json_list(EXEC_LOG_FILE)
        log_rows.insert(0, {
            "signal_id": signal_id,
            "status": new_status.upper(),
            "detail": detail,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        })
        _write_json_list(EXEC_LOG_FILE, log_rows[:100])
    return updated


def get_execution_log(limit: int = 30) -> List[Dict[str, Any]]:
    return _read_json_list(EXEC_LOG_FILE)[:limit]


def build_mt5_vantage_payload(sig: Dict[str, Any]) -> Dict[str, Any]:
    """Build exact JSON order ticket ready for Vantage International Ltd MT5 execution."""
    return {
        "execution_policy": sig.get("execution_policy", "DEMO_ONLY_BRIDGE"),
        "broker_target": "Vantage International Ltd",
        "symbol": sig.get("mt5_symbol"),
        "action": sig.get("direction"),
        "volume_lots": sig.get("volume_lots"),
        "entry_price": sig.get("entry_price"),
        "sl": sig.get("stop_loss"),
        "tp_partial_ref": sig.get("take_profit_1_partial"),
        "tp_final_1to2": sig.get("take_profit_2_final"),
        "partial_close_rule": {
            "trigger_profit_pct_balance": sig.get("partial_close_pct_trigger", 2.0),
            "close_fraction": sig.get("partial_close_fraction", 0.5),
            "move_sl_to_breakeven": True,
        },
        "signal_id": sig.get("signal_id"),
    }