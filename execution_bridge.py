"""
MacroPilot AI — Production Cloud-to-MT5 Execution Bridge & Signal Queue Engine.

Advanced Engineering Features:
  - Thread-safe atomic JSON persistence (RLock + temp file + fsync + replace)
  - Strict Pydantic v2 schema validation & deterministic 1:2 R:R geometry check
  - Automatic TTL expiration so stale signals are never executed blindly
  - Idempotency key & duplicate pending-order suppression per symbol/direction
  - Optional HMAC-SHA256 payload signing/verification (BRIDGE_SECRET env var)
  - Daily signal quota & institutional risk-per-trade ceiling guardrails
  - Correlated metals/FX exposure detection (XAUUSD / XAGUSD / EURUSD / GBPUSD)
  - Exact Vantage International Ltd MT5 execution payload with Halfway Partial
    Close (50% at 2.0%–3.0% profit) + Break-Even Stop-Loss rule
  - 100% backwards-compatible API for app.py and mt5_bot.py
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import os
import threading
import uuid
from datetime import datetime, timedelta, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from pydantic import BaseModel, Field, field_validator

logger = logging.getLogger("macropilot.execution_bridge")

ROOT_DIR = Path(__file__).resolve().parent
QUEUE_FILE = ROOT_DIR / "signals_queue.json"
EXEC_LOG_FILE = ROOT_DIR / "execution_log.json"

_FILE_LOCK = threading.RLock()

# Correlated exposure buckets for risk awareness
CORRELATION_GROUPS: Dict[str, str] = {
    "XAUUSD": "PRECIOUS_METALS_LONG_USD_INV",
    "XAGUSD": "PRECIOUS_METALS_LONG_USD_INV",
    "GOLD": "PRECIOUS_METALS_LONG_USD_INV",
    "EURUSD": "USD_SHORT_MAJOR",
    "GBPUSD": "USD_SHORT_MAJOR",
    "USDJPY": "USD_LONG_MAJOR",
    "USOIL": "ENERGY",
    "WTI": "ENERGY",
}


class SignalStatus(str, Enum):
    PENDING = "PENDING"
    EXECUTED = "EXECUTED"
    PARTIAL_CLOSED = "PARTIAL_CLOSED"
    CLOSED = "CLOSED"
    REJECTED = "REJECTED"
    EXPIRED = "EXPIRED"


class QueuedSignal(BaseModel):
    signal_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:10].upper())
    created_utc: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds")
    )
    expires_utc: Optional[str] = None
    ttl_minutes: int = Field(default=120, ge=5, le=1440)
    instrument: str
    mt5_symbol: str
    direction: str  # BUY or SELL
    entry_price: float = Field(gt=0)
    entry_zone: str
    stop_loss: float = Field(gt=0)
    take_profit_1_partial: float = Field(gt=0)
    take_profit_2_final: float = Field(gt=0)
    rr_ratio: float = Field(gt=0)
    volume_lots: float = Field(gt=0)
    risk_pct: float = Field(gt=0, le=5.0)
    partial_close_pct_trigger: float = Field(default=2.0, ge=0.5, le=10.0)
    partial_close_fraction: float = Field(default=0.50, ge=0.1, le=0.9)
    be_buffer_points: int = Field(default=15, ge=0, le=200)
    confluence_score: int = Field(ge=-100, le=100)
    confidence_pct: int = Field(ge=0, le=100)
    setup_type: str = "TREND_SMC"
    execution_policy: str = "DEMO_ONLY_BRIDGE"
    status: str = SignalStatus.PENDING.value
    rationale: str = ""
    data_status: str = "DELAYED"
    correlation_group: str = "GENERAL"
    correlation_warning: str = ""
    signal_hash: str = ""
    signature: str = ""

    @field_validator("direction")
    @classmethod
    def _normalize_dir(cls, v: str) -> str:
        d = v.strip().upper()
        if d not in ("BUY", "SELL"):
            raise ValueError("direction must be BUY or SELL")
        return d

    @field_validator("mt5_symbol")
    @classmethod
    def _normalize_sym(cls, v: str) -> str:
        return v.strip().upper()

    def finalize_metadata(self) -> "QueuedSignal":
        """Populate expiration timestamp, correlation bucket, idempotency hash, and HMAC signature."""
        created_dt = datetime.fromisoformat(self.created_utc.replace("Z", "+00:00"))
        if not self.expires_utc:
            self.expires_utc = (created_dt + timedelta(minutes=self.ttl_minutes)).isoformat(timespec="seconds")

        base_sym = self.mt5_symbol.split(".")[0].replace("+", "")
        self.correlation_group = CORRELATION_GROUPS.get(base_sym, "GENERAL")

        raw_key = f"{self.mt5_symbol}|{self.direction}|{round(self.entry_price, 2)}|{round(self.stop_loss, 2)}|{round(self.take_profit_2_final, 2)}"
        self.signal_hash = hashlib.sha256(raw_key.encode("utf-8")).hexdigest()[:16].upper()
        self.signature = sign_payload(self.canonical_signing_dict())
        return self

    def canonical_signing_dict(self) -> Dict[str, Any]:
        return {
            "signal_id": self.signal_id,
            "symbol": self.mt5_symbol,
            "direction": self.direction,
            "entry": self.entry_price,
            "sl": self.stop_loss,
            "tp2": self.take_profit_2_final,
            "lots": self.volume_lots,
            "policy": self.execution_policy,
        }


# ---------------------------------------------------------------------------
# Security: Optional HMAC-SHA256 Signing (for HTTP/Webhook Bridge Deployments)
# ---------------------------------------------------------------------------

def _get_bridge_secret() -> str:
    return os.getenv("BRIDGE_SECRET", "").strip()


def sign_payload(payload: Dict[str, Any]) -> str:
    secret = _get_bridge_secret()
    if not secret:
        return ""
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hmac.new(secret.encode("utf-8"), canonical, hashlib.sha256).hexdigest()


def verify_payload_signature(payload: Dict[str, Any], signature: str) -> bool:
    secret = _get_bridge_secret()
    if not secret:
        return True  # Unsigned local-file mode
    expected = sign_payload(payload)
    return hmac.compare_digest(expected, signature or "")


# ---------------------------------------------------------------------------
# Thread-Safe Atomic File I/O
# ---------------------------------------------------------------------------

def _read_json_list(path: Path) -> List[Dict[str, Any]]:
    with _FILE_LOCK:
        if not path.exists():
            return []
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return data if isinstance(data, list) else []
        except Exception as exc:
            logger.warning("Failed reading %s: %s", path.name, exc)
            return []


def _write_json_list(path: Path, rows: List[Dict[str, Any]]) -> None:
    with _FILE_LOCK:
        try:
            tmp = path.with_suffix(".tmp")
            payload = json.dumps(rows, indent=2)
            with tmp.open("w", encoding="utf-8") as fh:
                fh.write(payload)
                fh.flush()
                os.fsync(fh.fileno())
            tmp.replace(path)
        except Exception as exc:
            logger.warning("Failed writing %s: %s", path.name, exc)


def _append_audit_event(signal_id: str, status: str, detail: str = "") -> None:
    log_rows = _read_json_list(EXEC_LOG_FILE)
    log_rows.insert(
        0,
        {
            "signal_id": signal_id,
            "status": status.upper(),
            "detail": detail,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        },
    )
    _write_json_list(EXEC_LOG_FILE, log_rows[:250])


# ---------------------------------------------------------------------------
# Validation, Expiration & Guardrails
# ---------------------------------------------------------------------------

def validate_signal_for_queue(
    direction: str,
    entry_price: float,
    stop_loss: float,
    tp2_final: float,
    min_rr: float = 1.9,
    risk_pct: float = 1.0,
    max_risk_pct: float = 2.5,
) -> Tuple[bool, str]:
    """Enforce strict directional geometry, 1:2 R:R minimum, and risk ceiling."""
    d = direction.upper()
    if d not in ("BUY", "SELL"):
        return False, "Only BUY or SELL setups can be queued for execution."
    if entry_price <= 0 or stop_loss <= 0 or tp2_final <= 0:
        return False, "Entry, SL, and TP must all be positive numbers."
    if risk_pct > max_risk_pct:
        return False, f"Risk per trade ({risk_pct:.2f}%) exceeds institutional ceiling ({max_risk_pct:.2f}%)."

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


def expire_stale_signals() -> int:
    """Mark PENDING signals past expires_utc as EXPIRED so stale prices never trigger."""
    with _FILE_LOCK:
        rows = _read_json_list(QUEUE_FILE)
        if not rows:
            return 0
        now = datetime.now(timezone.utc)
        expired_count = 0
        for r in rows:
            if r.get("status") != SignalStatus.PENDING.value:
                continue
            exp_raw = r.get("expires_utc")
            if not exp_raw:
                continue
            try:
                exp_dt = datetime.fromisoformat(str(exp_raw).replace("Z", "+00:00"))
                if now > exp_dt:
                    r["status"] = SignalStatus.EXPIRED.value
                    r["updated_utc"] = now.isoformat(timespec="seconds")
                    r["exec_detail"] = "Auto-expired past TTL window"
                    expired_count += 1
                    _append_audit_event(str(r.get("signal_id")), SignalStatus.EXPIRED.value, "TTL exceeded")
            except Exception:
                continue
        if expired_count > 0:
            _write_json_list(QUEUE_FILE, rows)
        return expired_count


def _detect_correlation_warning(sig: QueuedSignal, active_rows: List[Dict[str, Any]]) -> str:
    if sig.correlation_group == "GENERAL":
        return ""
    for r in active_rows:
        if r.get("status") not in (SignalStatus.PENDING.value, SignalStatus.EXECUTED.value):
            continue
        if r.get("correlation_group") == sig.correlation_group and r.get("mt5_symbol") != sig.mt5_symbol:
            return f"Correlated exposure: active {r.get('direction')} on {r.get('mt5_symbol')} ({sig.correlation_group})."
    return ""


# ---------------------------------------------------------------------------
# Public Queue & Audit API
# ---------------------------------------------------------------------------

def enqueue_signal(
    signal: QueuedSignal,
    max_queue_size: int = 60,
    max_daily_signals: int = 8,
    min_rr: float = 1.9,
) -> Dict[str, Any]:
    """Validate, sign, check correlation & quotas, and atomically enqueue a signal."""
    expire_stale_signals()
    ok, msg = validate_signal_for_queue(
        direction=signal.direction,
        entry_price=signal.entry_price,
        stop_loss=signal.stop_loss,
        tp2_final=signal.take_profit_2_final,
        min_rr=min_rr,
        risk_pct=signal.risk_pct,
    )
    if not ok:
        return {"ok": False, "message": msg}

    signal.finalize_metadata()

    with _FILE_LOCK:
        rows = _read_json_list(QUEUE_FILE)
        today_prefix = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        today_count = sum(1 for r in rows if str(r.get("created_utc", "")).startswith(today_prefix))
        if today_count >= max_daily_signals:
            return {
                "ok": False,
                "message": f"Daily signal quota reached ({today_count}/{max_daily_signals}). Guardrail blocked queue.",
            }

        for r in rows:
            if r.get("status") == SignalStatus.PENDING.value:
                if r.get("signal_hash") == signal.signal_hash:
                    return {"ok": False, "message": f"Duplicate signal blocked (hash {signal.signal_hash})."}
                if r.get("mt5_symbol") == signal.mt5_symbol and r.get("direction") == signal.direction:
                    return {
                        "ok": False,
                        "message": f"Pending {signal.direction} signal already exists for {signal.mt5_symbol} (#{r.get('signal_id')}).",
                    }

        signal.correlation_warning = _detect_correlation_warning(signal, rows)
        dumped = signal.model_dump()
        rows.insert(0, dumped)
        _write_json_list(QUEUE_FILE, rows[:max_queue_size])
        _append_audit_event(
            signal.signal_id,
            SignalStatus.PENDING.value,
            f"Queued {signal.direction} {signal.mt5_symbol} @ {signal.entry_price} ({msg})",
        )

    return {
        "ok": True,
        "message": f"Queued {signal.direction} {signal.mt5_symbol} (#{signal.signal_id}) — {msg}"
        + (f" | ⚠️ {signal.correlation_warning}" if signal.correlation_warning else ""),
        "signal": dumped,
    }


def get_pending_signals() -> List[Dict[str, Any]]:
    expire_stale_signals()
    return [r for r in _read_json_list(QUEUE_FILE) if r.get("status") == SignalStatus.PENDING.value]


def get_all_signals(limit: int = 30) -> List[Dict[str, Any]]:
    expire_stale_signals()
    return _read_json_list(QUEUE_FILE)[:limit]


def mark_signal_status(signal_id: str, new_status: str, detail: str = "") -> bool:
    with _FILE_LOCK:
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
            _append_audit_event(signal_id, new_status, detail)
        return updated


def get_execution_log(limit: int = 40) -> List[Dict[str, Any]]:
    return _read_json_list(EXEC_LOG_FILE)[:limit]


def get_bridge_stats() -> Dict[str, Any]:
    rows = get_all_signals(limit=200)
    counts = {s.value: 0 for s in SignalStatus}
    rrs: List[float] = []
    confs: List[int] = []
    for r in rows:
        st = str(r.get("status", "")).upper()
        counts[st] = counts.get(st, 0) + 1
        if r.get("rr_ratio") is not None:
            rrs.append(float(r["rr_ratio"]))
        if r.get("confidence_pct") is not None:
            confs.append(int(r["confidence_pct"]))
    return {
        "total": len(rows),
        "counts": counts,
        "avg_rr": round(sum(rrs) / len(rrs), 2) if rrs else 0.0,
        "avg_confidence_pct": round(sum(confs) / len(confs), 1) if confs else 0.0,
        "hmac_signing_active": bool(_get_bridge_secret()),
    }


def build_mt5_vantage_payload(sig: Dict[str, Any]) -> Dict[str, Any]:
    """Build exact signed JSON order ticket ready for Vantage International Ltd MT5 execution."""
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
            "close_fraction": sig.get("partial_close_fraction", 0.50),
            "move_sl_to_breakeven": True,
            "be_buffer_points": sig.get("be_buffer_points", 15),
        },
        "correlation_group": sig.get("correlation_group", "GENERAL"),
        "correlation_warning": sig.get("correlation_warning", ""),
        "expires_utc": sig.get("expires_utc"),
        "signal_id": sig.get("signal_id"),
        "signal_hash": sig.get("signal_hash"),
        "hmac_signature": sig.get("signature", ""),
    }


# ---------------------------------------------------------------------------
# Built-in Self-Test (does not mutate production queue files)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import tempfile

    with tempfile.TemporaryDirectory() as tmpdir:
        QUEUE_FILE = Path(tmpdir) / "signals_queue.json"
        EXEC_LOG_FILE = Path(tmpdir) / "execution_log.json"

        s1 = QueuedSignal(
            instrument="XAUUSD (COMEX Proxy GC=F)",
            mt5_symbol="XAUUSD",
            direction="BUY",
            entry_price=2650.0,
            entry_zone="2648.0 – 2652.0",
            stop_loss=2635.0,
            take_profit_1_partial=2665.0,
            take_profit_2_final=2680.0,
            rr_ratio=2.0,
            volume_lots=0.06,
            risk_pct=1.0,
            partial_close_pct_trigger=2.0,
            confluence_score=48,
            confidence_pct=76,
        )
        r1 = enqueue_signal(s1)
        assert r1["ok"], r1
        # Duplicate must be blocked
        r_dup = enqueue_signal(s1.model_copy(update={"signal_id": "NEWID00001"}))
        assert not r_dup["ok"], "Duplicate should have been blocked"
        # Bad R:R must be blocked
        ok_bad, _ = validate_signal_for_queue("BUY", 2650, 2635, 2660, min_rr=1.9)
        assert not ok_bad
        stats = get_bridge_stats()
        payload = build_mt5_vantage_payload(r1["signal"])
        print("SELF_TEST_PASSED", json.dumps({"stats": stats, "payload_symbol": payload["symbol"], "partial_rule": payload["partial_close_rule"]}))
