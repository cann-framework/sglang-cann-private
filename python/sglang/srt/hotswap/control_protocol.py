"""Shared `/ma/control` protocol constants, Bearer auth, and failure attribution.

Pure Python standard library only so CPU-only orchestrators, worker plugins,
and offline L1 tests can import it without torch/NPU dependencies.
"""

from __future__ import annotations

import asyncio
import hmac
from typing import Any

# Exit code contract (aligned across all hotswap engine skills).
EXIT_OK = 0
EXIT_ERROR = 1
EXIT_FX_INLINED_BYPASS = 42
EXIT_LOCK_BUSY = 43
EXIT_DIRTY_ABORT = 44
EXIT_POLICY_BLOCKED = 45
EXIT_UNVERIFIED_NOT_HIT = 46

# Standardized 5-category failure_domain attribution.
DOMAIN_ENV_PREFLIGHT = "env_preflight"
DOMAIN_INFRA_TRANSPORT = "infra_transport"
DOMAIN_PATCH_CODE = "patch_code"
DOMAIN_HOTSWAP_BOUNDARY = "hotswap_boundary"
DOMAIN_AMBIGUOUS_DEVICE_DIRTY = "ambiguous_device_dirty"

COLLECTIVE_RPC_ACTIONS = frozenset({
    "ping",
    "reset_stats",
    "freeze_stats",
    "get_stats",
    "operator_probe",
})

ORCHESTRATED_ACTIONS = frozenset({
    "hot_code",
    "update_config",
    "get_config",
    "revert",
    "commit",
})

SERVER_ACTIONS = frozenset({
    "flush_cache",
    "profile_start",
    "profile_stop",
})

MUTATING_ACTIONS = frozenset({
    "hot_code",
    "update_config",
    "revert",
    "commit",
    "reset_stats",
    "freeze_stats",
    "flush_cache",
    "profile_start",
    "profile_stop",
})

ALL_ACTIONS = COLLECTIVE_RPC_ACTIONS | ORCHESTRATED_ACTIONS | SERVER_ACTIONS

_FALLBACK_CONTROL_LOCKS: dict[int, asyncio.Lock] = {}


def get_control_lock(app_state: Any) -> asyncio.Lock:
    """Return an event-loop-bound ``asyncio.Lock`` serializing mutating ``/ma/control`` calls."""
    loop_id = id(asyncio.get_running_loop())
    if app_state is not None:
        locks = getattr(app_state, "_ma_control_locks", None)
        if not isinstance(locks, dict):
            locks = {}
            setattr(app_state, "_ma_control_locks", locks)
        lock = locks.get(loop_id)
        if lock is None:
            lock = asyncio.Lock()
            locks[loop_id] = lock
        return lock
    lock = _FALLBACK_CONTROL_LOCKS.get(loop_id)
    if lock is None:
        lock = asyncio.Lock()
        _FALLBACK_CONTROL_LOCKS[loop_id] = lock
    return lock


def verify_bearer_token(auth_header: str | None, expected_token: str) -> tuple[bool, int, str]:
    """Constant-time Bearer Token check (T-14). Fail-closed if token is empty."""
    if not expected_token:
        return False, 401, "control_token_not_configured"
    if not auth_header or not isinstance(auth_header, str):
        return False, 401, "missing_authorization_header"
    parts = auth_header.strip().split(None, 1)
    if len(parts) != 2 or parts[0].lower() != "bearer" or not parts[1]:
        return False, 401, "invalid_authorization_scheme"
    if not hmac.compare_digest(parts[1], expected_token):
        return False, 403, "invalid_bearer_token"
    return True, 200, "ok"


def with_failure_domain(
    payload: dict[str, Any],
    *,
    domain: str | None,
    detail: str | None = None,
) -> dict[str, Any]:
    """Attach standardized ``failure_domain`` / ``failure_detail`` fields when failed."""
    if domain:
        payload["failure_domain"] = domain
    if detail and not payload.get("failure_detail"):
        payload["failure_detail"] = detail
    return payload


def classify_error_domain(err: Any, *, default: str = DOMAIN_PATCH_CODE) -> str:
    """Heuristically classify an error string/exception into one of the 5 failure domains."""
    text = str(err or "").lower()
    if any(k in text for k in ("dirty", "device_dirty", "rollback_failed", "aclrt", "el0006", "e39006")):
        return DOMAIN_AMBIGUOUS_DEVICE_DIRTY
    if any(k in text for k in ("cold_restart", "boundary", "fx_inlined_bypass", "policy_blocked", "unverified_not_hit")):
        return DOMAIN_HOTSWAP_BOUNDARY
    if any(k in text for k in ("preflight", "read-only", "readonly", "inode", "not writable", "capability")):
        return DOMAIN_ENV_PREFLIGHT
    if any(
        k in text
        for k in (
            "connection refused",
            "timed out",
            "timeout",
            "ssh",
            "http 401",
            "http 403",
            "http 404",
            "http 502",
            "http 503",
            "unreachable",
            "broken pipe",
            "lock_busy",
        )
    ):
        return DOMAIN_INFRA_TRANSPORT
    return default


def _enum_name(val: Any) -> str:
    if val is None:
        return "NONE"
    return str(getattr(val, "name", val)).upper()


def evaluate_two_phase_probe(
    mode_info: dict[str, Any],
    rebound_symbols: list[str],
    touched_backbone_forward_symbols: list[str],
    rank_capture_counts: list[dict[str, int]],
    rank_verify_counts: list[dict[str, int]],
) -> dict[str, Any]:
    """Step 6 (T-03): Cross-rank two-phase 3-state execution probe (engine-agnostic).

    Combines Stage-1 ``capture_call_counts`` and Stage-2 ``verify_call_counts``
    across all TP/EP/DP ranks:
    1. ``fx_inlined_bypass``: compiled-graph mode (``VLLM_COMPILE`` / ``TORCH_COMPILE`` /
       ``npugraph_ex``) AND active backbone ``nn.Module.forward`` symbols were edited
       AND their combined hits == 0 -> high-confidence FX inline bypass, requires
       coordinated rollback + cold_restart (RC=42).
    2. ``verified_hit``: combined hits > 0 (including capture-once / static-replay ops).
    3. ``unverified_not_hit``: combined hits == 0 in Eager / Graph or non-backbone
       branch -> block verification acceptance without destructive rollback (RC=46).
    """
    per_symbol_hits: dict[str, int] = {sym: 0 for sym in rebound_symbols}
    for counts in (*rank_capture_counts, *rank_verify_counts):
        if not isinstance(counts, dict):
            continue
        for sym, val in counts.items():
            if isinstance(val, int) and val > 0:
                per_symbol_hits[sym] = per_symbol_hits.get(sym, 0) + val

    total_hits = sum(per_symbol_hits.get(sym, 0) for sym in rebound_symbols)
    if not rebound_symbols:
        total_hits = sum(per_symbol_hits.values())

    compilation_mode = _enum_name(mode_info.get("compilation_mode"))
    execution_mode = str(mode_info.get("execution_mode", "")).lower()
    is_compiled_graph = (
        bool(mode_info.get("compiled_graph_active"))
        or compilation_mode in {"VLLM_COMPILE", "TORCH_COMPILE", "NPUGRAPH_EX"}
        or execution_mode in {"npugraph_ex", "torch_compile", "compiled_graph"}
        or bool(mode_info.get("enable_npugraph_ex"))
        or bool(mode_info.get("enable_torch_compile"))
    )

    backbone_syms = [s for s in touched_backbone_forward_symbols if s]
    backbone_hits = sum(per_symbol_hits.get(s, 0) for s in backbone_syms)

    if is_compiled_graph and backbone_syms and backbone_hits == 0:
        return {
            "verdict": "fx_inlined_bypass",
            "needs_cold_restart": True,
            "blocked": True,
            "total_hits": total_hits,
            "backbone_hits": backbone_hits,
            "per_symbol_hits": per_symbol_hits,
            "reason": (
                "Compiled graph mode (torch.compile / npugraph_ex) active and touched backbone forward "
                f"symbols {backbone_syms} recorded 0 hits across capture+verify phases "
                "(high-confidence FX inline bypass, T-03)."
            ),
        }

    if total_hits > 0:
        return {
            "verdict": "verified_hit",
            "needs_cold_restart": False,
            "blocked": False,
            "total_hits": total_hits,
            "backbone_hits": backbone_hits,
            "per_symbol_hits": per_symbol_hits,
            "reason": f"Confirmed execution hit across capture+verify phases (total_hits={total_hits}).",
        }

    return {
        "verdict": "unverified_not_hit",
        "needs_cold_restart": False,
        "blocked": True,
        "total_hits": 0,
        "backbone_hits": 0,
        "per_symbol_hits": per_symbol_hits,
        "reason": (
            "Rebound symbols recorded 0 hits across capture+verify phases; "
            "add requests exercising the modified branch or inspect dead code."
        ),
    }


def build_rollback_receipt(
    *,
    probe_verdict: str | None,
    needs_cold_restart: bool,
    rank_results: list[dict[str, Any]],
    source_restored: bool = True,
    peer_restore_ok: bool = True,
) -> dict[str, Any]:
    """Build verifiable rollback receipt; NEVER emits ``server_untouched``."""
    all_ranks_ok = bool(rank_results) and all(bool(r.get("ok")) for r in rank_results)
    all_code_restored = (
        source_restored
        and peer_restore_ok
        and all_ranks_ok
        and all(bool(r.get("code_restored")) for r in rank_results)
    )
    code_rollback_status = "restored" if all_code_restored else "failed"

    graph_states = [str(r.get("graph_restored", "failed")) for r in rank_results]
    if not rank_results or any(g == "failed" for g in graph_states) or not all_ranks_ok:
        graph_restore_status = "failed"
    elif all(g == "not_touched" for g in graph_states):
        graph_restore_status = "not_touched"
    elif all(g in {"recaptured", "not_touched"} for g in graph_states):
        graph_restore_status = "recaptured"
    else:
        graph_restore_status = "failed"

    if code_rollback_status == "restored" and graph_restore_status == "not_touched":
        session_health = "clean"
    elif code_rollback_status == "restored" and graph_restore_status == "recaptured":
        session_health = "restored_with_recapture"
    else:
        session_health = "dirty"

    return {
        "ok": False if needs_cold_restart else (session_health != "dirty"),
        "needs_cold_restart": bool(needs_cold_restart or session_health == "dirty"),
        "probe_verdict": probe_verdict,
        "code_rollback_status": code_rollback_status,
        "graph_restore_status": graph_restore_status,
        "session_health": session_health,
        "dirty": session_health == "dirty",
        "rank_results": rank_results,
    }


# ---------------------------------------------------------------------------
# /ma/control v1 protocol contract constants & validators
# ---------------------------------------------------------------------------

PROTOCOL_VERSION = "1"

CONTROL_ACTIONS: frozenset[str] = ALL_ACTIONS

CANONICAL_APPLY_MODES: frozenset[str] = frozenset({
    "cold_restart",
    "hot_fast",
    "hot_graph",
    "hot_config",
    "inplace_restart",
})


class GraphCapabilityError(RuntimeError):
    """Base Fail-Closed exception raised when engine graph recapture APIs are absent."""


def validate_control_request(payload: dict[str, Any]) -> list[str]:
    """Validate an incoming ``POST /ma/control`` v1 request payload."""
    errors: list[str] = []
    if not isinstance(payload, dict):
        return ["payload must be a JSON object"]
    action = payload.get("action")
    if not isinstance(action, str) or action not in CONTROL_ACTIONS:
        errors.append(f"unsupported action {action!r}; expected one of {sorted(CONTROL_ACTIONS)}")
        return errors
    if action == "hot_code":
        mods = payload.get("modules")
        if not isinstance(mods, list) or not mods:
            errors.append("hot_code requires a non-empty 'modules' list")
        else:
            for idx, m in enumerate(mods):
                if not isinstance(m, dict):
                    errors.append(f"modules[{idx}] must be an object")
                    continue
                for req_key in ("module", "filename", "new_source"):
                    if not isinstance(m.get(req_key), str) or not m.get(req_key):
                        errors.append(f"modules[{idx}].{req_key} must be a non-empty string")
    elif action == "update_config":
        has_scope = any(
            isinstance(payload.get(k), dict) and bool(payload.get(k))
            for k in ("worker", "scheduler", "api_server", "updates")
        )
        if not has_scope:
            errors.append("update_config requires at least one non-empty config scope dict")
    return errors


def validate_control_response(action: str, resp: dict[str, Any]) -> list[str]:
    """Validate a ``POST /ma/control`` v1 response payload for ``action``."""
    errors: list[str] = []
    if not isinstance(resp, dict):
        return ["response must be a JSON object"]
    if "ok" not in resp or not isinstance(resp["ok"], bool):
        errors.append("response must include boolean 'ok'")
    if action == "ping" and resp.get("ok"):
        pv = str(resp.get("protocol_version") or PROTOCOL_VERSION)
        if pv != PROTOCOL_VERSION:
            errors.append(f"unsupported protocol_version {pv!r}")
    if action in {"hot_code", "revert"} and resp.get("ok"):
        rr = resp.get("rank_results")
        if not isinstance(rr, list) or not rr:
            errors.append(f"{action} ok response must include non-empty 'rank_results'")
        else:
            for idx, item in enumerate(rr):
                if not isinstance(item, dict) or not isinstance(item.get("ok"), bool):
                    errors.append(f"rank_results[{idx}] must be an object with boolean 'ok'")
    return errors
