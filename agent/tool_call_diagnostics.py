"""Last-tool-call diagnostics for a worker that dies mid-turn.

A worker killed while a tool hung used to leave the board with nothing but
``managed_worker_failed``: which tool hung, for how long, and whether the death was
a receipt timeout lived only in the worker's own memory and vanished with it — each
such death cost a full round of forensics. This module keeps a tiny, bounded,
atomically-replaced record of the turn's tool activity (plus the last receipt
timeout) under ``<HERMES_HOME>/runtime/tool-diag/``, so the worker client's failure
message, the owner's ``worker_lost`` note and the dispatcher can all name the death
class instead of guessing.

Every entry point is best-effort and never raises: diagnostics must not become a new
way for a turn to fail.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from pathlib import Path
from typing import Any, Optional

__all__ = [
    "describe_failure",
    "note_receipt_timeout",
    "note_tool_end",
    "note_tool_start",
    "record_path",
    "worker_diag_suffix",
]

_LOCK = threading.Lock()
_STATE: dict[str, Any] = {}
# Records older than this say nothing about the attempt being investigated.
_MAX_AGE_SECONDS = 12 * 3600.0
# Long enough to carry three facts on one board line, short enough to survive the
# 500-char run-error cap and the 400-char log-tail the dispatcher quotes.
_SUFFIX_CHARS = 150


def _home() -> Path:
    raw = os.environ.get("HERMES_HOME") or ""
    return Path(raw) if raw else Path.home() / ".hermes"


def _diag_dir() -> Path:
    return _home() / "runtime" / "tool-diag"


def _safe(text: str) -> str:
    keep = "".join(ch if (ch.isalnum() or ch in "-_.@:") else "_" for ch in str(text))
    if len(keep) <= 80:
        return keep
    return keep[:60] + "-" + hashlib.sha1(keep.encode("utf-8", "replace")).hexdigest()[:12]


def _keys(session_id: Optional[str]) -> list[str]:
    """Record keys for this turn: the session id and/or the kanban task, whichever is known."""
    keys: list[str] = []
    sid = session_id or os.environ.get("HERMES_SESSION_KEY") or ""
    if sid:
        keys.append(_safe(f"session-{sid}"))
    task = os.environ.get("HERMES_KANBAN_TASK") or ""
    if task:
        keys.append(_safe(f"task-{task}"))
    if not keys:
        keys.append(f"pid-{os.getpid()}")
    return keys


def record_path(key: str) -> Path:
    return _diag_dir() / f"{key}.json"


def _write(state: dict[str, Any], keys: list[str]) -> None:
    payload = json.dumps(state, ensure_ascii=True, default=str, separators=(",", ":"))
    directory = _diag_dir()
    try:
        directory.mkdir(parents=True, exist_ok=True)
    except OSError:
        return
    for key in keys:
        path = record_path(key)
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        try:
            tmp.write_text(payload, encoding="utf-8")
            os.replace(tmp, path)
        except OSError:
            try:
                tmp.unlink()
            except OSError:
                pass


def _load(session_id: Optional[str]) -> tuple[dict[str, Any], list[str]]:
    keys = _keys(session_id)
    with _LOCK:
        for key in keys:
            if _STATE.get(key):
                return dict(_STATE[key]), keys
    for key in keys:
        try:
            state = json.loads(record_path(key).read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(state, dict) and float(state.get("updated_at") or 0) >= time.time() - _MAX_AGE_SECONDS:
            return state, keys
    return {}, keys


def _store(state: dict[str, Any], keys: list[str]) -> None:
    state["updated_at"] = time.time()
    with _LOCK:
        for key in keys:
            _STATE[key] = dict(state)
    _write(state, keys)


def note_tool_start(name: str, *, session_id: Optional[str] = None) -> None:
    """A tool call began: remember which one, and when."""
    try:
        state, keys = _load(session_id)
        state.update(
            tool=str(name), status="running", started_at=time.time(), elapsed=None,
            tool_calls=int(state.get("tool_calls") or 0) + 1,
            session_id=session_id or state.get("session_id") or os.environ.get("HERMES_SESSION_KEY") or "",
            task_id=os.environ.get("HERMES_KANBAN_TASK") or state.get("task_id") or "",
            run_id=os.environ.get("HERMES_KANBAN_RUN_ID") or state.get("run_id") or "",
        )
        state.pop("receipt_timeout", None)
        state.pop("receipt_timeout_at", None)
        _store(state, keys)
    except Exception:
        return


def note_tool_end(name: str, *, status: str, duration: float, error: Optional[str] = None,
                  session_id: Optional[str] = None) -> None:
    """A tool call settled (ok / timeout / cancelled / error) after ``duration`` seconds."""
    try:
        state, keys = _load(session_id)
        state.update(tool=str(name), status=str(status), elapsed=round(float(duration), 1),
                     ended_at=time.time())
        if error:
            state["error"] = str(error)[:200]
        _store(state, keys)
    except Exception:
        return


def note_receipt_timeout(detail: str = "worker_receipt_timeout", *, session_id: Optional[str] = None) -> None:
    """The owner did not answer a persistence receipt in time — the death that used to be invisible."""
    try:
        state, keys = _load(session_id)
        state["receipt_timeout"] = str(detail)[:120]
        state["receipt_timeout_at"] = time.time()
        _store(state, keys)
    except Exception:
        return


def _describe(state: dict[str, Any], *, max_chars: int = _SUFFIX_CHARS) -> str:
    if not state:
        return ""
    now = time.time()
    tool = str(state.get("tool") or "?")
    status = str(state.get("status") or "?")
    parts = [f"last_tool={tool}", f"state={status}"]
    elapsed = state.get("elapsed")
    if status == "running":
        started = float(state.get("started_at") or 0)
        if started:
            parts.append(f"hung={max(0.0, now - started):.0f}s")
    elif isinstance(elapsed, (int, float)):
        parts.append(f"took={float(elapsed):.0f}s")
    ended = state.get("ended_at") or state.get("started_at")
    if ended:
        parts.append(f"seen={max(0.0, now - float(ended)):.0f}s_ago")
    if state.get("receipt_timeout"):
        at = float(state.get("receipt_timeout_at") or 0)
        age = f"{max(0.0, now - at):.0f}s_ago" if at else "seen"
        parts.append(f"receipt_timeout={state['receipt_timeout']}@{age}")
    calls = state.get("tool_calls")
    if calls:
        parts.append(f"tools={calls}")
    text = " ".join(parts)
    return text if len(text) <= max_chars else text[: max_chars - 1] + "…"


def describe_failure(session_id: Optional[str] = None, *, max_chars: int = _SUFFIX_CHARS) -> str:
    """One board-sized line naming the last tool call and whether a receipt timeout preceded the death."""
    try:
        state, _ = _load(session_id)
        return _describe(state, max_chars=max_chars)
    except Exception:
        return ""


def worker_diag_suffix(task_id: Optional[str], *, max_chars: int = _SUFFIX_CHARS) -> str:
    """The same line, looked up by kanban task id (for a dispatcher that never saw the session)."""
    if not task_id:
        return ""
    try:
        key = _safe(f"task-{task_id}")
        with _LOCK:
            state = _STATE.get(key)
        if not state:
            state = json.loads(record_path(key).read_text(encoding="utf-8"))
        if float(state.get("updated_at") or 0) < time.time() - _MAX_AGE_SECONDS:
            return ""
        return _describe(state, max_chars=max_chars)
    except Exception:
        return ""
