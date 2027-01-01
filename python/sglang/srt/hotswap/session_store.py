"""Session storage, snapshot deduplication, receipt sanitization, and preflight guards.

Pure Python standard library only. Extracted from ``session_client.py`` so single-instance
and PD orchestrators share one cohesive persistence and auditing layer.
"""

from __future__ import annotations

import ast
from collections.abc import Callable
from contextlib import contextmanager
import difflib
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import stat
import subprocess
import sys
import tempfile
import time
from typing import Any

_CORE_PARENT_DIR = Path(__file__).resolve().parents[1]
if str(_CORE_PARENT_DIR) not in sys.path:
    sys.path.insert(0, str(_CORE_PARENT_DIR))

from sglang.srt.hotswap.engine_adapter import EngineAdapter  # noqa: E402

TIER_COLD_RESTART = "cold_restart"
COLD_EXTENSIONS = frozenset({
    ".c", ".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp", ".cu", ".cuh", ".so",
    ".yaml", ".yml", ".toml", ".json", ".ini", ".cfg", ".cmake", ".sh",
})

_ACTIVE_ADAPTER: EngineAdapter | None = None



# Exit codes defined by the implementation RFC.
EXIT_OK = 0
EXIT_ERROR = 1
EXIT_FX_INLINED_BYPASS = 42
EXIT_LOCK_CONTENTION = 43
EXIT_DIRTY_STATE = 44
EXIT_POLICY_BLOCKED = 45
EXIT_UNVERIFIED_NOT_HIT = 46

# Distributed transaction state machine states (§3.3).
STATE_IDLE = "IDLE"
STATE_APPLYING = "APPLYING"
STATE_PENDING_VERIFY = "PENDING_VERIFY"
STATE_COMMITTING = "COMMITTING"
STATE_REVERTING = "REVERTING"
STATE_DIRTY = "DIRTY"
STATE_FAILED = "FAILED"
STATE_STOPPED = "STOPPED"

DEFAULT_SESSIONS_ROOT = Path("/tmp/hotswap-sessions")
DEFAULT_RECEIPTS_SUBDIR = "hotswap-receipts"
MAX_MIRRORED_RECEIPT_BYTES = 48 * 1024
SNAPSHOT_BLOBS_SUBDIR = "_snapshot_blobs"
DEFAULT_CONTEXT_PATH = Path("/workspace/context.json")
DEFAULT_LEASE_SECONDS = 1800
DEFAULT_POLICY_MODE = "fast_iter"
DEFAULT_QUEUE_TIMEOUT = 3600
DEFAULT_RPC_TIMEOUT = 180.0
DEFAULT_RESTART_TIMEOUT = 420
DEFAULT_MAX_CONSECUTIVE_RESTARTS = 2
DEFAULT_ASCEND_CACHE_SUBDIR = "shared_ascend_cache"
BASE_MANIFEST_FILENAME = "base_manifest.json"
_INTERNAL_STATE_JSON_FILES = frozenset({
    "session.json",
    BASE_MANIFEST_FILENAME,
    "pd-base-manifest.json",
    "pd-baseline-meta.json",
})
_SENSITIVE_RECEIPT_KEYS = frozenset({
    "control_token",
    "prefill_token",
    "decode_token",
    "auth_token",
    "MA_CONTROL_TOKEN",
    "MA_P_CONTROL_TOKEN",
    "MA_D_CONTROL_TOKEN",
})
AUDIT_HISTORY_LIMIT = 20
AUDIT_MICRO_EDIT_MAX_LINES = 15
AUDIT_STREAK_WARNING_THRESHOLD = 3

_ENV_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_RESERVED_LAUNCH_ENV_KEYS = frozenset({
    "MA_INSTANCE_ID",
    "MA_CONTROL_TOKEN",
    "MA_HOTSWAP_ENABLE",
    "MA_HOTSWAP_ENGINE",
    "MA_HOTSWAP_SESSION_DIR",
    "MA_HOTSWAP_ENGINE_CORE_HOOK",
    "PYTHONPATH",
})

IGNORED_DIRS = frozenset({
    ".git",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".venv",
    "build",
    "build_cache",
    "dist",
    "node_modules",
})

TRACKED_NON_PY_FILENAMES = frozenset({
    "CMakeLists.txt",
    "Makefile",
    "pyproject.toml",
    "setup.cfg",
})
_MAX_NON_PY_HASH_BYTES = 32 * 1024 * 1024


# Standardized failure attribution domains for automated agent triage.
DOMAIN_ENV_PREFLIGHT = "env_preflight"
DOMAIN_INFRA_TRANSPORT = "infra_transport"
DOMAIN_PATCH_CODE = "patch_code"
DOMAIN_HOTSWAP_BOUNDARY = "hotswap_boundary"
DOMAIN_AMBIGUOUS_DEVICE_DIRTY = "ambiguous_device_dirty"

_DOMAIN_RECOMMENDED_ACTIONS: dict[str, str] = {
    DOMAIN_ENV_PREFLIGHT: "Fix environment/container/API gate prerequisites or fall back to native cold start.",
    DOMAIN_INFRA_TRANSPORT: "Inspect scheduler/SSH/network transport or lock contention; stop and rebuild if service exited.",
    DOMAIN_PATCH_CODE: "Fix the patch code/logic and retry hot-swap (existing session remains reusable if state==IDLE).",
    DOMAIN_HOTSWAP_BOUNDARY: "Refactor per refactor_hints/probe hint, or stop session and run a clean cold restart.",
    DOMAIN_AMBIGUOUS_DEVICE_DIRTY: "Run `hotswap stop` immediately, then run baseline-vs-patch cold start to isolate device/env vs patch bug.",
}



_RECAPTURE_STAGES = frozenset({"mrv2_recapture", "npu_graph_recapture", "graph_recapture"})
_PURE_ARCHIVABLE_MODES = frozenset({"eager", "aclgraph", "npu_graph", "cudagraph"})




def set_active_adapter(adapter: EngineAdapter) -> None:
    """Bind the active ``EngineAdapter`` for CLI and session calls."""
    global _ACTIVE_ADAPTER
    _ACTIVE_ADAPTER = adapter
    try:
        adapter.activate_rebind_hooks()
    except Exception:
        pass


def get_active_adapter_or_none() -> EngineAdapter | None:
    """Return the bound active ``EngineAdapter`` or ``None`` if unset."""
    return _ACTIVE_ADAPTER


def _default_run_cmd(argv: list[str], *, timeout: int = 120, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(argv, capture_output=True, text=True, timeout=timeout, check=check)


def get_active_adapter(adapter: EngineAdapter | None = None) -> EngineAdapter:
    """Return ``adapter`` if provided, otherwise the bound active ``EngineAdapter``."""
    resolved = adapter or _ACTIVE_ADAPTER
    if resolved is None:
        raise RuntimeError(
            "No EngineAdapter configured. Invoke through serving-hotswap/scripts/cli.py "
            "or call set_active_adapter(...)."
        )
    return resolved


def _cold_extensions(adapter: EngineAdapter | None = None) -> frozenset[str]:
    resolved = adapter or _ACTIVE_ADAPTER
    return resolved.cold_extensions if resolved is not None else COLD_EXTENSIONS


def _with_failure_domain(payload: dict[str, Any], domain: str) -> dict[str, Any]:
    out = dict(payload)
    out["failure_domain"] = domain
    out.setdefault("recommended_action", _DOMAIN_RECOMMENDED_ACTIONS.get(domain, ""))
    return out


def build_archival_attestation(
    *,
    execution_mode: str,
    enable_torch_compile: bool = False,
    session_health: str = "clean",
    stats_frozen: bool = True,
    config_only_apply: bool = False,
    workspace_drift_files: list[str] | None = None,
    code_files_sha256: dict[str, str] | None = None,
    rank_count: int = 0,
    generation_consensus: bool = True,
    require_code_files: bool = True,
) -> dict[str, Any]:
    """Build a machine-verifiable archival gate attestation for direct hotswap milestone confirmation.

    A hot-patched run is eligible for direct milestone / in-round performance archival
    (without an extra cold-start performance re-run) iff all three gates hold:
      1. Pure execution mode (Eager / ACLGraph / NPU Graph, i.e. no FX/npugraph_ex/torch.compile bypass).
      2. Clean non-DIRTY session with stats wrappers frozen (T-15) and cross-rank generation consensus.
      3. Real persisted source changes (not pure config-apply parameter sweeps) with zero workspace drift.
    """
    norm_mode = str(execution_mode or "eager").strip().lower()
    drift = list(workspace_drift_files or [])
    hashes = dict(code_files_sha256 or {})
    blocking_reasons: list[str] = []

    if enable_torch_compile or norm_mode not in _PURE_ARCHIVABLE_MODES:
        blocking_reasons.append(
            f"non_pure_execution_mode:{norm_mode}"
            + ("(enable_torch_compile=true)" if enable_torch_compile else "")
        )
    if session_health == "dirty":
        blocking_reasons.append("session_dirty")
    if not stats_frozen:
        blocking_reasons.append("stats_not_frozen")
    if not generation_consensus:
        blocking_reasons.append("generation_mismatch")
    if config_only_apply:
        blocking_reasons.append("config_only_apply_not_eligible")
    if drift:
        blocking_reasons.append(f"workspace_drift:{len(drift)}_files")
    if require_code_files and not hashes and not config_only_apply:
        blocking_reasons.append("no_persisted_code_hashes")

    return {
        "eligible": len(blocking_reasons) == 0,
        "execution_mode": norm_mode,
        "enable_torch_compile": bool(enable_torch_compile),
        "session_health": session_health,
        "stats_frozen": bool(stats_frozen),
        "config_only_apply": bool(config_only_apply),
        "workspace_drift_files": drift,
        "code_files_sha256": hashes,
        "rank_count": int(rank_count),
        "generation_consensus": bool(generation_consensus),
        "blocking_reasons": blocking_reasons,
    }


def classify_apply_failure_domain(
    rank_results: list[dict[str, Any]],
    rollback_receipt: dict[str, Any],
) -> str:
    """Attribute an ``apply`` failure to patch_code, hotswap_boundary, env_preflight, or ambiguous_device_dirty."""
    if rollback_receipt.get("dirty"):
        return DOMAIN_AMBIGUOUS_DEVICE_DIRTY

    failed_ranks = [r for r in rank_results if isinstance(r, dict) and not r.get("ok")]
    if not failed_ranks:
        return DOMAIN_AMBIGUOUS_DEVICE_DIRTY

    error_types = {str(r.get("error_type") or "") for r in failed_ranks}
    stages = {str(r.get("stage") or "") for r in failed_ranks}

    if any(et == "GraphCapabilityError" or et.endswith("CapabilityError") for et in error_types):
        return DOMAIN_ENV_PREFLIGHT
    if "ColdRestartRequiredError" in error_types:
        return DOMAIN_HOTSWAP_BOUNDARY
    if stages and stages <= {"ast_rebind"}:
        return DOMAIN_PATCH_CODE
    if (stages & _RECAPTURE_STAGES) and rollback_receipt.get("session_health") == "restored_with_recapture":
        # Control-group check passed: reverting to base_snapshot recaptured cleanly on the same device/pool.
        return DOMAIN_PATCH_CODE
    return DOMAIN_AMBIGUOUS_DEVICE_DIRTY


class HotswapClientError(RuntimeError):
    def __init__(
        self,
        message: str,
        exit_code: int = EXIT_ERROR,
        payload: dict[str, Any] | None = None,
        *,
        failure_domain: str | None = None,
    ):
        super().__init__(message)
        self.exit_code = exit_code
        base_payload = dict(payload) if payload is not None else {"ok": False, "error": message}
        if failure_domain:
            base_payload = _with_failure_domain(base_payload, failure_domain)
        self.payload = base_payload


def load_context_hotswap_defaults(context_path: Path | None = None) -> dict[str, Any]:
    """Read optional ``hotswap`` policy block propagated into ``/workspace/context.json`` (M-7)."""
    defaults = {
        "enabled": True,
        "policy_mode": DEFAULT_POLICY_MODE,
        "lease_seconds": DEFAULT_LEASE_SECONDS,
    }
    path = context_path or DEFAULT_CONTEXT_PATH
    if not path.is_file():
        return defaults
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return defaults
    cfg = data.get("hotswap")
    if not isinstance(cfg, dict):
        return defaults
    if isinstance(cfg.get("enabled"), bool):
        defaults["enabled"] = cfg["enabled"]
    if cfg.get("policy_mode") in {"fast_iter", "onboarding"}:
        defaults["policy_mode"] = cfg["policy_mode"]
    lease = cfg.get("lease_seconds")
    if isinstance(lease, int) and 60 <= lease <= 86400:
        defaults["lease_seconds"] = lease
    return defaults


def assert_worktree_writable(code_root: Path) -> None:
    """Preflight #1 (§2.1): reject read-only verification/meter_job containers."""
    if not code_root.is_dir():
        raise HotswapClientError(f"Code root does not exist: {code_root}", failure_domain=DOMAIN_ENV_PREFLIGHT)
    if not os.access(code_root, os.W_OK):
        raise HotswapClientError(
            f"Code root {code_root} is not writable (read-only verification/eval mount?); "
            "hot-patching is forbidden in read-only containers (T-14).",
            failure_domain=DOMAIN_ENV_PREFLIGHT,
        )
    probe_name = f".ma-hotswap-write-probe-{os.getpid()}-{secrets.token_hex(4)}"
    probe_path = code_root / probe_name
    try:
        probe_path.write_text("ok", encoding="utf-8")
        probe_path.unlink()
    except OSError as exc:
        raise HotswapClientError(
            f"Write probe failed under {code_root} (read-only filesystem): {exc}",
            failure_domain=DOMAIN_ENV_PREFLIGHT,
        ) from exc


def verify_module_roots_alignment(
    code_root: Path,
    rank_pings: list[dict[str, Any]],
    *,
    multi_node: bool = False,
    adapter: EngineAdapter | None = None,
) -> dict[str, Any]:
    """Preflight #2 (§2.1): verify Worker loaded engine packages match local writable tree."""
    eng = adapter or _ACTIVE_ADAPTER
    if eng is not None and eng.package_names:
        pkg_names = eng.package_names
    else:
        from sglang.srt.hotswap.registry import all_adapters

        collected_pkgs: list[str] = []
        for a in all_adapters():
            collected_pkgs.extend(a.package_names)
        pkg_names = tuple(dict.fromkeys(collected_pkgs))
    local_roots: dict[str, tuple[int, int]] = {}
    resolved_code = code_root.resolve()
    for pkg in pkg_names:
        candidates = [
            resolved_code / pkg / "python" / pkg,
            resolved_code / pkg.replace("_", "-") / "python" / pkg,
            resolved_code / "python" / pkg,
            resolved_code / pkg / pkg,
            resolved_code / pkg.replace("_", "-") / pkg,
            resolved_code / pkg,
        ]
        if resolved_code.name == pkg:
            candidates.insert(0, resolved_code)
        for cand in candidates:
            if (cand / "__init__.py").is_file():
                try:
                    st = os.stat(cand)
                    local_roots[pkg] = (st.st_dev, st.st_ino)
                    break
                except OSError:
                    continue

    checked: dict[str, Any] = {}
    mismatches: list[str] = []
    for ping in rank_pings:
        rank = ping.get("rank", 0)
        mod_roots = ping.get("module_roots") or {}
        for pkg, local_dev_ino in local_roots.items():
            worker_info = mod_roots.get(pkg)
            if not isinstance(worker_info, dict):
                continue
            worker_dev_ino = worker_info.get("package_dev_ino")
            worker_file = str(worker_info.get("file", ""))
            checked[f"rank{rank}:{pkg}"] = {
                "local_dev_ino": list(local_dev_ino),
                "worker_dev_ino": worker_dev_ino,
                "worker_file": worker_file,
            }
            if not multi_node and isinstance(worker_dev_ino, list) and len(worker_dev_ino) == 2:
                if tuple(worker_dev_ino) != local_dev_ino:
                    mismatches.append(
                        f"rank {rank} loaded {pkg} from {worker_file} "
                        f"(dev/ino={worker_dev_ino}), which does NOT match writable worktree "
                        f"{code_root} (dev/ino={list(local_dev_ino)})"
                    )
            elif "site-packages" in worker_file:
                mismatches.append(
                    f"rank {rank} loaded {pkg} from non-editable site-packages ({worker_file})"
                )

    if mismatches:
        raise HotswapClientError(
            "Worker module_roots alignment check failed: " + "; ".join(mismatches),
            payload={"ok": False, "error": "module_roots_mismatch", "mismatches": mismatches, "checked": checked},
            failure_domain=DOMAIN_ENV_PREFLIGHT,
        )
    return checked


def _resolve_default_receipts_root() -> Path | None:
    """Resolve lightweight receipt handoff dir (``< 50 KB`` per receipt, zero secrets)."""
    env_override = os.environ.get("MA_HOTSWAP_RECEIPTS_DIR", "").strip()
    if env_override:
        if env_override.lower() in {"0", "none", "off", "false", "disabled"}:
            return None
        return Path(env_override)
    rsi_out = os.environ.get("RSI_OUTPUT", "").strip()
    if rsi_out:
        return Path(rsi_out) / DEFAULT_RECEIPTS_SUBDIR
    output_root = Path("/output")
    if output_root.is_dir():
        return output_root / DEFAULT_RECEIPTS_SUBDIR
    return None


def _strip_sensitive_fields(obj: Any) -> Any:
    """Recursively strip secret tokens before mirroring receipts into ``/output``."""
    if isinstance(obj, dict):
        return {
            k: _strip_sensitive_fields(v)
            for k, v in obj.items()
            if str(k) not in _SENSITIVE_RECEIPT_KEYS
        }
    if isinstance(obj, list):
        return [_strip_sensitive_fields(v) for v in obj]
    return obj


def _truncate_str(val: str, limit: int) -> str:
    if len(val) <= limit:
        return val
    return val[: max(0, limit - 24)] + f"...[truncated {len(val)} chars]"


def _sanitize_receipt_for_handoff(
    data: dict[str, Any],
    *,
    max_bytes: int = MAX_MIRRORED_RECEIPT_BYTES,
) -> dict[str, Any]:
    """Return a secret-free copy of ``data`` strictly bounded below ``max_bytes``."""
    clean = _strip_sensitive_fields(data)
    if not isinstance(clean, dict):
        return {"ok": False, "error": "invalid_receipt_payload"}
    encoded = json.dumps(clean, indent=2, ensure_ascii=False, sort_keys=True).encode("utf-8")
    if len(encoded) <= max_bytes:
        return clean

    # Deterministically slim bulky diagnostic fields first while preserving audit/diff summary.
    compact = dict(clean)
    compact["truncated_for_handoff"] = True
    for bulky_list_key in ("rank_results", "scheduler_results", "changes", "worker_results", "probes"):
        val = compact.get(bulky_list_key)
        if isinstance(val, list):
            compact[f"{bulky_list_key}_count"] = len(val)
            compact[bulky_list_key] = val[:4]
        elif isinstance(val, dict) and len(val) > 8:
            compact[f"{bulky_list_key}_keys"] = sorted(str(k) for k in val.keys())[:32]
            compact.pop(bulky_list_key, None)
    for bulky_str_key in ("stderr", "stdout", "traceback", "error", "message", "detail", "diff"):
        val = compact.get(bulky_str_key)
        if isinstance(val, str) and len(val) > 2048:
            compact[bulky_str_key] = _truncate_str(val, 2048)

    encoded = json.dumps(compact, indent=2, ensure_ascii=False, sort_keys=True).encode("utf-8")
    if len(encoded) <= max_bytes:
        return compact

    # Hard fallback: retain essential audit/diff summary keys only so size is guaranteed < 50 KB.
    keep_keys = (
        "ok",
        "session_id",
        "op_seq",
        "state",
        "action",
        "mode",
        "route",
        "generation",
        "previous_generation",
        "changed_files",
        "created_files",
        "deleted_files",
        "rebound_symbols",
        "touched_backbone_forwards",
        "archivable_milestone_eligible",
        "workspace_drift_files",
        "dirty",
        "session_health",
        "failure_domain",
        "audit_warning",
        "elapsed_s",
        "timings",
        "receipt_path",
        "truncated_for_handoff",
    )
    minimal: dict[str, Any] = {k: compact[k] for k in keep_keys if k in compact}
    minimal["truncated_for_handoff"] = True
    if "error" in compact:
        minimal["error"] = _truncate_str(str(compact["error"]), 1024)
    for list_key in ("changed_files", "created_files", "deleted_files", "rebound_symbols"):
        if isinstance(minimal.get(list_key), list) and len(minimal[list_key]) > 64:
            minimal[f"{list_key}_total"] = len(minimal[list_key])
            minimal[list_key] = minimal[list_key][:64]
    return minimal


def _write_json_atomic(path: Path, data: dict[str, Any], *, mode: int = 0o600) -> None:
    """Atomically write JSON file with the requested POSIX permission bits."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp-", suffix=".json", dir=str(path.parent))
    try:
        os.fchmod(fd, mode)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2, ensure_ascii=False, sort_keys=True)
            fh.write("\n")
        os.replace(tmp_name, path)
        os.chmod(path, mode)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _mirror_lightweight_receipt(receipt_path: Path, data: dict[str, Any]) -> Path | None:
    """Mirror sanitized ``< 50 KB`` receipt + rolling summary into ``/output/hotswap-receipts/<session_id>/``."""
    if receipt_path.name in _INTERNAL_STATE_JSON_FILES or receipt_path.name.startswith(".tmp-"):
        return None
    receipts_root = _resolve_default_receipts_root()
    if receipts_root is None:
        return None
    try:
        resolved_receipt = receipt_path.resolve()
        resolved_root = receipts_root.resolve()
        if resolved_root == resolved_receipt or resolved_root in resolved_receipt.parents:
            return None
        raw_sid = str(data.get("session_id") or receipt_path.parent.name or "default").strip()
        safe_sid = re.sub(r"[^A-Za-z0-9_.-]+", "_", raw_sid).strip("._") or "default"
        target_dir = resolved_root / safe_sid
        target_path = target_dir / receipt_path.name
        sanitized = _sanitize_receipt_for_handoff(data)
        _write_json_atomic(target_path, sanitized, mode=0o644)

        summary_path = target_dir / "summary.json"
        summary: dict[str, Any] = {}
        if summary_path.is_file():
            try:
                loaded = json.loads(summary_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    summary = loaded
            except (OSError, ValueError):
                summary = {}
        history = list(summary.get("receipts") or [])
        changed = [str(x) for x in (sanitized.get("changed_files") or []) if isinstance(x, str)]
        entry = {
            "file": receipt_path.name,
            "ok": sanitized.get("ok"),
            "state": sanitized.get("state"),
            "generation": sanitized.get("generation"),
            "route": sanitized.get("route") or sanitized.get("mode") or sanitized.get("action"),
            "elapsed_s": sanitized.get("elapsed_s"),
            "changed_files": changed[:20],
            "failure_domain": sanitized.get("failure_domain"),
        }
        history = [item for item in history if isinstance(item, dict) and item.get("file") != receipt_path.name]
        history.append(entry)
        history = history[-30:]
        all_changed = list(dict.fromkeys([*(summary.get("changed_files") or []), *changed]))[:100]
        new_summary = {
            "session_id": safe_sid,
            "state": sanitized.get("state", summary.get("state")),
            "generation": sanitized.get("generation", summary.get("generation")),
            "last_receipt": receipt_path.name,
            "last_op_seq": sanitized.get("op_seq", summary.get("last_op_seq")),
            "receipt_count": len(history),
            "changed_files": all_changed,
            "receipts": history,
            "updated_at": round(time.time(), 3),
        }
        _write_json_atomic(summary_path, new_summary, mode=0o644)
        return target_path
    except OSError:
        return None


def _write_json_0600(path: Path, data: dict[str, Any]) -> None:
    """Atomically write JSON file with strict ``0600`` permissions (protects MA_CONTROL_TOKEN).

    For operation receipts (everything outside internal state/manifest files), also mirrors a
    sanitized ``< 50 KB`` copy into ``/output/hotswap-receipts/<session_id>/`` so runtime state
    can stay outside ``/output`` without losing RSI handoff auditability.
    """
    _write_json_atomic(path, data, mode=0o600)
    if path.name not in _INTERNAL_STATE_JSON_FILES:
        _mirror_lightweight_receipt(path, data)


def _load_session(session_dir: Path) -> dict[str, Any]:
    sfile = session_dir / "session.json"
    if not sfile.is_file():
        raise HotswapClientError(f"Session file not found: {sfile}")
    return json.loads(sfile.read_text(encoding="utf-8"))


def _save_session(session_dir: Path, session: dict[str, Any]) -> None:
    _write_json_0600(session_dir / "session.json", session)


def _next_op_seq(session: dict[str, Any]) -> int:
    """Increment and return monotonic per-session operation sequence for non-overwriting receipts."""
    seq = int(session.get("op_seq") or 0) + 1
    session["op_seq"] = seq
    return seq


def _save_base_manifest(
    session_dir: Path,
    base_manifest: dict[str, str],
    base_non_py_manifest: dict[str, str] | None = None,
) -> Path:
    """Persist large file-hash manifests outside ``session.json`` to keep session metadata slim."""
    path = session_dir / BASE_MANIFEST_FILENAME
    _write_json_0600(
        path,
        {
            "base_manifest": base_manifest,
            "base_non_py_manifest": base_non_py_manifest,
        },
    )
    return path


def _load_base_manifests(
    session_dir: Path,
    session: dict[str, Any],
) -> tuple[dict[str, str], dict[str, str] | None]:
    """Load file manifests from ``base_manifest.json`` with backward-compatible fallback to legacy inline keys."""
    path = session_dir / BASE_MANIFEST_FILENAME
    if path.is_file():
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return (
                dict(data.get("base_manifest") or {}),
                data.get("base_non_py_manifest"),
            )
    return (
        dict(session.get("base_manifest") or {}),
        session.get("base_non_py_manifest"),
    )


def _summarize_worker_timings(rank_results: list[dict[str, Any]]) -> dict[str, float]:
    """Extract max per-rank worker phase timings when reported by WorkerExtension."""
    timings: dict[str, float] = {}
    for out_key, rank_key in (
        ("max_worker_s", "elapsed_s"),
        ("max_rebind_s", "rebind_elapsed_s"),
        ("max_recapture_s", "recapture_elapsed_s"),
    ):
        vals = [
            float(r[rank_key])
            for r in rank_results
            if isinstance(r, dict) and isinstance(r.get(rank_key), (int, float))
        ]
        if vals:
            timings[out_key] = round(max(vals), 4)
    return timings


@contextmanager
def acquire_session_lock(session_dir: Path):
    """Non-blocking exclusive flock on ``session.lock`` (exits 43 on contention)."""
    session_dir.mkdir(parents=True, exist_ok=True)
    lock_path = session_dir / "session.lock"
    fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o600)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise HotswapClientError(
                f"Another hotswap operation holds lock {lock_path}; concurrent access rejected.",
                exit_code=EXIT_LOCK_CONTENTION,
                payload={"ok": False, "error": "lock_contention", "lock_path": str(lock_path)},
                failure_domain=DOMAIN_INFRA_TRANSPORT,
            ) from exc
        yield
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


def _iter_python_files(code_root: Path) -> dict[str, Path]:
    files: dict[str, Path] = {}
    for root, dirs, filenames in os.walk(code_root):
        dirs[:] = sorted(
            d for d in dirs if d not in IGNORED_DIRS and not d.startswith(".") and not d.endswith(".egg-info")
        )
        for fname in sorted(filenames):
            if not fname.endswith(".py"):
                continue
            full = Path(root) / fname
            if full.is_symlink():
                continue
            rel = full.relative_to(code_root).as_posix()
            files[rel] = full
    return files


def _iter_tracked_non_python_files(code_root: Path) -> dict[str, Path]:
    """Enumerate C++/CUDA/YAML/config/build files that force cold_restart if modified."""
    files: dict[str, Path] = {}
    for root, dirs, filenames in os.walk(code_root):
        dirs[:] = sorted(
            d for d in dirs if d not in IGNORED_DIRS and not d.startswith(".") and not d.endswith(".egg-info")
        )
        for fname in sorted(filenames):
            if fname.endswith(".py") or fname.startswith("."):
                continue
            suffix = Path(fname).suffix.lower()
            if suffix not in _cold_extensions() and fname not in TRACKED_NON_PY_FILENAMES:
                continue
            full = Path(root) / fname
            if full.is_symlink():
                continue
            rel = full.relative_to(code_root).as_posix()
            files[rel] = full
    return files


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _file_fingerprint(path: Path) -> str:
    st = path.stat()
    if st.st_size <= _MAX_NON_PY_HASH_BYTES:
        return _sha256_bytes(path.read_bytes())
    return f"stat:{st.st_size}:{st.st_mtime_ns}"


def _compute_patch_fingerprint(
    *,
    applied_hashes: dict[str, str],
    config_updates: dict[str, Any],
) -> str:
    canonical = json.dumps(
        {
            "applied_hashes": sorted(applied_hashes.items()),
            "config_updates": config_updates,
        },
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return _sha256_bytes(canonical)


def capture_non_py_manifest(code_root: Path) -> dict[str, str]:
    """Capture lightweight {rel: fingerprint} manifest for tracked non-Python files."""
    manifest: dict[str, str] = {}
    for rel, full in _iter_tracked_non_python_files(code_root).items():
        try:
            manifest[rel] = _file_fingerprint(full)
        except OSError:
            continue
    return manifest


def _capture_pending_snapshot(
    pending_dir: Path,
    ordered_modules: list[dict[str, Any]],
) -> dict[str, str]:
    """Snapshot the exact Python bytes from ``ordered_modules`` (single read, zero TOCTOU) preserving chmod bits."""
    if pending_dir.exists():
        shutil.rmtree(pending_dir)
    pending_dir.mkdir(parents=True, exist_ok=True)
    hashes: dict[str, str] = {}
    for mod in ordered_modules:
        rel = mod["rel_path"]
        data = str(mod["new_source"]).encode("utf-8")
        hashes[rel] = _sha256_bytes(data)
        dest = pending_dir / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
        file_mode = mod.get("file_mode")
        if isinstance(file_mode, int):
            try:
                os.chmod(dest, stat.S_IMODE(file_mode))
            except OSError:
                pass
        elif mod.get("filename"):
            src_path = Path(str(mod["filename"]))
            if src_path.is_file():
                try:
                    shutil.copymode(src_path, dest)
                except OSError:
                    pass
    return hashes


def _store_or_link_snapshot_blob(
    blob_store: Path | None,
    sha: str,
    data: bytes,
    *,
    is_exec: bool,
    dest: Path,
) -> None:
    """Place ``data`` at ``dest``, deduplicating via read-only hardlinked blobs when ``blob_store`` is set."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.unlink(missing_ok=True)
    if blob_store is not None:
        blob_name = f"{sha}.x" if is_exec else sha
        blob_dir = blob_store / sha[:2]
        blob_path = blob_dir / blob_name
        blob_mode = 0o555 if is_exec else 0o444
        try:
            if not blob_path.is_file():
                blob_dir.mkdir(parents=True, exist_ok=True)
                fd, tmp_name = tempfile.mkstemp(prefix=".blob-", dir=str(blob_dir))
                try:
                    with os.fdopen(fd, "wb") as fh:
                        fh.write(data)
                    os.chmod(tmp_name, blob_mode)
                    try:
                        os.link(tmp_name, blob_path)
                    except FileExistsError:
                        pass
                finally:
                    try:
                        os.unlink(tmp_name)
                    except OSError:
                        pass
            os.link(blob_path, dest)
            return
        except OSError:
            # Cross-device mount or filesystem without hardlinks: fall back to direct copy below.
            dest.unlink(missing_ok=True)
    dest.write_bytes(data)
    try:
        os.chmod(dest, 0o755 if is_exec else 0o644)
    except OSError:
        pass


def _advance_base_snapshot_from_pending(
    *,
    snapshot_dir: Path,
    pending_dir: Path,
    base_manifest: dict[str, str],
    pending_applied_hashes: dict[str, str],
) -> dict[str, str]:
    """Advance ``base_snapshot`` strictly by the files actually applied (never swallowing post-apply edits)."""
    updated = dict(base_manifest)
    blob_store = (
        snapshot_dir.parent.parent / SNAPSHOT_BLOBS_SUBDIR
        if snapshot_dir.name == "base_snapshot"
        else None
    )
    for rel, sha in pending_applied_hashes.items():
        src = pending_dir / rel
        if src.is_file():
            dest = snapshot_dir / rel
            data = src.read_bytes()
            try:
                is_exec = bool(stat.S_IMODE(src.stat().st_mode) & 0o111)
            except OSError:
                is_exec = False
            # Always unlink before writing/linking so shared read-only snapshot blobs are never mutated.
            _store_or_link_snapshot_blob(blob_store, sha, data, is_exec=is_exec, dest=dest)
            updated[rel] = sha
    if pending_dir.exists():
        shutil.rmtree(pending_dir, ignore_errors=True)
    return updated


def capture_base_snapshot(
    code_root: Path,
    snapshot_dir: Path,
    *,
    blob_store: Path | None = None,
) -> dict[str, str]:
    """Snapshot all Python files under ``code_root`` into ``snapshot_dir`` (sharing read-only hardlinked blobs across sessions)."""
    if snapshot_dir.exists():
        shutil.rmtree(snapshot_dir)
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    if blob_store is None and snapshot_dir.name == "base_snapshot":
        blob_store = snapshot_dir.parent.parent / SNAPSHOT_BLOBS_SUBDIR
    manifest: dict[str, str] = {}
    for rel, full in _iter_python_files(code_root).items():
        data = full.read_bytes()
        sha = _sha256_bytes(data)
        manifest[rel] = sha
        dest = snapshot_dir / rel
        try:
            is_exec = bool(stat.S_IMODE(full.stat().st_mode) & 0o111)
        except OSError:
            is_exec = False
        _store_or_link_snapshot_blob(blob_store, sha, data, is_exec=is_exec, dest=dest)
    return manifest


def compute_workspace_changes(
    code_root: Path,
    snapshot_dir: Path,
    base_manifest: dict[str, str],
    base_non_py_manifest: dict[str, str] | None = None,
) -> tuple[dict[str, tuple[str | None, str]], list[str]]:
    """Compare current worktree against ``base_snapshot`` (+ optional non-Python manifest)."""
    current_files = _iter_python_files(code_root)
    changes: dict[str, tuple[str | None, str]] = {}
    deleted: list[str] = []

    for rel, full in sorted(current_files.items()):
        new_bytes = full.read_bytes()
        new_sha = _sha256_bytes(new_bytes)
        if rel not in base_manifest:
            changes[rel] = (None, new_bytes.decode("utf-8"))
        elif base_manifest[rel] != new_sha:
            orig_path = snapshot_dir / rel
            orig_src = orig_path.read_text(encoding="utf-8") if orig_path.is_file() else None
            changes[rel] = (orig_src, new_bytes.decode("utf-8"))

    for rel in sorted(set(base_manifest) - set(current_files)):
        deleted.append(rel)

    if base_non_py_manifest is not None:
        current_non_py = _iter_tracked_non_python_files(code_root)
        for rel, full in sorted(current_non_py.items()):
            try:
                fp = _file_fingerprint(full)
            except OSError:
                continue
            if rel not in base_non_py_manifest:
                changes[rel] = (None, f"<non-py:{fp}>")
            elif base_non_py_manifest[rel] != fp:
                changes[rel] = (f"<non-py:{base_non_py_manifest[rel]}>", f"<non-py:{fp}>")
        for rel in sorted(set(base_non_py_manifest) - set(current_non_py)):
            deleted.append(rel)

    return changes, deleted


def _rel_path_to_module(rel_path: str, *, adapter: EngineAdapter | None = None) -> str:
    eng = adapter or _ACTIVE_ADAPTER
    if eng is not None and eng.path_to_module_name is not None:
        mapped = eng.path_to_module_name(rel_path, None)
        if mapped:
            return mapped
    norm = rel_path.replace("\\", "/").lstrip("./")
    if eng is not None and eng.path_package_prefixes:
        prefixes = eng.path_package_prefixes
    else:
        from sglang.srt.hotswap.adapter import get_adapter

        prefixes = get_adapter().path_package_prefixes
    for pkg in prefixes:
        idx = norm.find(pkg)
        if idx != -1:
            norm = norm[idx:]
            break
    if norm.endswith("/__init__.py"):
        norm = norm[: -len("/__init__.py")]
    elif norm.endswith(".py"):
        norm = norm[:-3]
    return norm.replace("/", ".")


def order_modules_new_first(
    file_changes: dict[str, tuple[str | None, str]],
    code_root: Path,
) -> list[dict[str, Any]]:
    """Order newly created ``.py`` files before modified ones with basic import-dependency sorting."""
    new_items: list[tuple[str, str, str]] = []  # (rel, mod_name, src)
    mod_items: list[tuple[str, str, str, str]] = []  # (rel, mod_name, orig_src, new_src)

    for rel, (orig_src, new_src) in sorted(file_changes.items()):
        mod_name = _rel_path_to_module(rel)
        if orig_src is None:
            new_items.append((rel, mod_name, new_src))
        else:
            mod_items.append((rel, mod_name, orig_src, new_src))

    # Topological sort among new files based on AST imports.
    new_mod_set = {m for _, m, _ in new_items}
    deps: dict[str, set[str]] = {m: set() for _, m, _ in new_items}
    by_mod = {m: (rel, src) for rel, m, src in new_items}
    for rel, mod_name, src in new_items:
        tree = ast.parse(src, filename=rel)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name in new_mod_set and alias.name != mod_name:
                        deps[mod_name].add(alias.name)
            elif isinstance(node, ast.ImportFrom) and node.module:
                if node.module in new_mod_set and node.module != mod_name:
                    deps[mod_name].add(node.module)

    ordered_new: list[str] = []
    visited: set[str] = set()

    def _visit(m: str) -> None:
        if m in visited:
            return
        visited.add(m)
        for dep in sorted(deps.get(m, ())):
            _visit(dep)
        ordered_new.append(m)

    for m in sorted(deps):
        _visit(m)

    def _file_mode_or_none(rel_path: str) -> int | None:
        try:
            return stat.S_IMODE((code_root / rel_path).stat().st_mode)
        except OSError:
            return None

    payload: list[dict[str, Any]] = []
    for m in ordered_new:
        rel, src = by_mod[m]
        payload.append({
            "module": m,
            "rel_path": rel,
            "filename": str((code_root / rel).resolve()),
            "original_source": None,
            "new_source": src,
            "file_mode": _file_mode_or_none(rel),
        })
    for rel, m, orig_src, new_src in mod_items:
        payload.append({
            "module": m,
            "rel_path": rel,
            "filename": str((code_root / rel).resolve()),
            "original_source": orig_src,
            "new_source": new_src,
            "file_mode": _file_mode_or_none(rel),
        })
    return payload


def precheck_python_syntax(sources: list[tuple[str, str]]) -> None:
    """Compile every modified Python source in-memory before touching any peer or NPU."""
    for rel, new_src in sources:
        if not rel.endswith(".py"):
            continue
        try:
            compile(new_src, rel, "exec")
        except SyntaxError as exc:
            raise HotswapClientError(
                f"SyntaxError in {rel}:{exc.lineno}: {exc.msg}",
                failure_domain=DOMAIN_PATCH_CODE,
            ) from exc


def check_readonly_roots(
    readonly_roots: list[Path | str] | None,
    changed_abs_paths: list[Path] | None = None,
    *,
    run_cmd: Callable[..., Any] | None = None,
) -> None:
    """Reject patches touching configured read-only repositories before NPU dispatch."""
    if not readonly_roots:
        return
    resolved_ro: list[Path] = []
    for item in readonly_roots:
        raw = str(item).strip()
        if not raw:
            continue
        rp = Path(raw).resolve()
        if rp not in resolved_ro:
            resolved_ro.append(rp)
    if not resolved_ro:
        return

    for changed in changed_abs_paths or []:
        c_res = Path(changed).resolve()
        for ro in resolved_ro:
            try:
                c_res.relative_to(ro)
            except ValueError:
                continue
            raise HotswapClientError(
                f"Read-only boundary violation: {c_res} is inside read-only root {ro}",
                payload={
                    "ok": False,
                    "error": "readonly_root_violation",
                    "path": str(c_res),
                    "readonly_root": str(ro),
                },
                failure_domain=DOMAIN_PATCH_CODE,
            )

    exec_fn = run_cmd or _default_run_cmd
    for ro in resolved_ro:
        if not (ro / ".git").exists():
            continue
        proc = exec_fn(["git", "-C", str(ro), "status", "--porcelain"], check=False)
        if getattr(proc, "returncode", 1) == 0 and str(getattr(proc, "stdout", "") or "").strip():
            dirty_lines = str(proc.stdout).strip().splitlines()[:10]
            raise HotswapClientError(
                f"Read-only repository {ro} has uncommitted modifications: {dirty_lines}",
                payload={
                    "ok": False,
                    "error": "readonly_root_dirty",
                    "readonly_root": str(ro),
                    "dirty_files": dirty_lines,
                },
                failure_domain=DOMAIN_PATCH_CODE,
            )


_AUDIT_WARNING_RECOMMENDATIONS: dict[str, str] = {
    "repeated_config_sweep": (
        "3+ consecutive config-only hot updates detected; avoid blind parameter sweeping "
        "and inspect Profiling Top hotspots or code-level bottlenecks."
    ),
    "possible_micro_edit_loop": (
        "3+ consecutive uncommitted single-file micro-edits (<=15 lines) detected; hot-swap "
        "count is not an objective—consider higher-leverage structural changes (including RC=45 "
        "via --auto in-place restart or cold restart)."
    ),
    "consecutive_reverts_stagnation": (
        "3+ consecutive reverts detected; pause local trial-and-error and pivot to Profiling "
        "evidence or a new architectural hypothesis."
    ),
}


def count_changed_lines(sources: list[tuple[str | None, str]]) -> int:
    """Count total added/removed non-header lines across ``(old_source, new_source)`` pairs."""
    total = 0
    for old_src, new_src in sources:
        old_lines = (old_src or "").splitlines()
        new_lines = (new_src or "").splitlines()
        for line in difflib.unified_diff(old_lines, new_lines, lineterm="", n=0):
            if line.startswith(("+++", "---", "@@")):
                continue
            if line.startswith(("+", "-")):
                total += 1
    return total


def _ensure_audit_state(session: dict[str, Any]) -> dict[str, Any]:
    state = session.get("audit_state")
    if not isinstance(state, dict):
        state = {}
        session["audit_state"] = state
    counts = state.get("counts_by_mode")
    if not isinstance(counts, dict):
        counts = {}
        state["counts_by_mode"] = counts
    for key in ("hot_fast", "hot_graph", "cold_restart_inplace", "config_apply"):
        counts.setdefault(key, 0)
    state.setdefault("commits", 0)
    state.setdefault("reverts", 0)
    state.setdefault("consecutive_config_applies", 0)
    state.setdefault("consecutive_uncommitted_micro_edits", 0)
    state.setdefault("consecutive_reverts", 0)
    if not isinstance(state.get("history"), list):
        state["history"] = []
    return state


def build_hotswap_audit_summary(session: dict[str, Any]) -> dict[str, Any]:
    """Compute deterministic anti-bias audit summary and warning flags from session state."""
    state = _ensure_audit_state(session)
    consec_cfg = int(state.get("consecutive_config_applies", 0))
    consec_micro = int(state.get("consecutive_uncommitted_micro_edits", 0))
    consec_rev = int(state.get("consecutive_reverts", 0))

    warnings: list[str] = []
    if consec_cfg >= AUDIT_STREAK_WARNING_THRESHOLD:
        warnings.append("repeated_config_sweep")
    if consec_micro >= AUDIT_STREAK_WARNING_THRESHOLD:
        warnings.append("possible_micro_edit_loop")
    if consec_rev >= AUDIT_STREAK_WARNING_THRESHOLD:
        warnings.append("consecutive_reverts_stagnation")

    recommendation = (
        " ".join(_AUDIT_WARNING_RECOMMENDATIONS[w] for w in warnings) if warnings else None
    )
    return {
        "counts_by_mode": {k: int(v) for k, v in (state.get("counts_by_mode") or {}).items()},
        "commits": int(state.get("commits", 0)),
        "reverts": int(state.get("reverts", 0)),
        "consecutive_config_applies": consec_cfg,
        "consecutive_uncommitted_micro_edits": consec_micro,
        "consecutive_reverts": consec_rev,
        "cumulative_inplace_restarts": int(session.get("cumulative_inplace_restarts", 0)),
        "audit_warning": warnings[0] if warnings else None,
        "audit_warnings": warnings,
        "recommendation": recommendation,
        "recent_events": list((state.get("history") or [])[-5:]),
    }


def record_hotswap_audit_event(
    session: dict[str, Any],
    *,
    op: str,
    execution_mode: str | None = None,
    files: list[str] | None = None,
    changed_lines: int = 0,
) -> dict[str, Any]:
    """Update persisted session audit counters and return the updated audit summary."""
    state = _ensure_audit_state(session)
    counts = state["counts_by_mode"]
    file_list = sorted({str(f) for f in (files or []) if f})
    lines_int = max(0, int(changed_lines))

    if op == "code_apply":
        mode = str(execution_mode or "hot_fast")
        counts[mode] = int(counts.get(mode, 0)) + 1
        state["consecutive_config_applies"] = 0
        if mode == "cold_restart_inplace":
            state["consecutive_uncommitted_micro_edits"] = 0
            state["consecutive_reverts"] = 0
        elif len(file_list) <= 1 and lines_int <= AUDIT_MICRO_EDIT_MAX_LINES:
            state["consecutive_uncommitted_micro_edits"] = (
                int(state.get("consecutive_uncommitted_micro_edits", 0)) + 1
            )
        else:
            state["consecutive_uncommitted_micro_edits"] = 0
    elif op == "config_apply":
        counts["config_apply"] = int(counts.get("config_apply", 0)) + 1
        state["consecutive_config_applies"] = int(state.get("consecutive_config_applies", 0)) + 1
    elif op == "commit":
        state["commits"] = int(state.get("commits", 0)) + 1
        state["consecutive_config_applies"] = 0
        state["consecutive_uncommitted_micro_edits"] = 0
        state["consecutive_reverts"] = 0
    elif op == "revert":
        state["reverts"] = int(state.get("reverts", 0)) + 1
        state["consecutive_reverts"] = int(state.get("consecutive_reverts", 0)) + 1

    history = state["history"]
    history.append({
        "ts": round(time.time(), 3),
        "op": op,
        "execution_mode": execution_mode,
        "file_count": len(file_list),
        "changed_lines": lines_int,
    })
    if len(history) > AUDIT_HISTORY_LIMIT:
        del history[:-AUDIT_HISTORY_LIMIT]

    return build_hotswap_audit_summary(session)


def _require_not_dirty(session: dict[str, Any]) -> None:
    if session.get("state") == STATE_FAILED:
        raise HotswapClientError(
            "Session tripped restart circuit breaker (STATE_FAILED); release allocation and inspect device/logs.",
            exit_code=EXIT_DIRTY_STATE,
            payload={
                "ok": False,
                "error": "session_failed_circuit_breaker",
                "state": STATE_FAILED,
                "consecutive_restart_failures": session.get("consecutive_restart_failures", 0),
            },
            failure_domain=DOMAIN_AMBIGUOUS_DEVICE_DIRTY,
        )
    if session.get("state") == STATE_DIRTY:
        raise HotswapClientError(
            "Session is locked in DIRTY state; only `hotswap stop` followed by a fresh cold restart is permitted.",
            exit_code=EXIT_DIRTY_STATE,
            payload={"ok": False, "error": "session_dirty", "state": STATE_DIRTY},
            failure_domain=DOMAIN_AMBIGUOUS_DEVICE_DIRTY,
        )


def _resolve_default_sessions_root() -> Path:
    """Resolve default runtime state dir outside ``/output`` to avoid bloating RSI handoff bundles.

    Precedence:
    1. ``MA_HOTSWAP_STATE_DIR`` (canonical runtime state dir override)
    2. ``MA_HOTSWAP_SESSIONS_ROOT`` (legacy override, kept for compatibility)
    3. ``${RSI_SCRATCH_DIR}/hotswap-sessions`` (ephemeral scratch outside ``/output``)
    4. ``/tmp/hotswap-sessions`` (default outside ``/output``)
    """
    for env_key in ("MA_HOTSWAP_STATE_DIR", "MA_HOTSWAP_SESSIONS_ROOT"):
        env_override = os.environ.get(env_key, "").strip()
        if env_override:
            return Path(env_override)
    rsi_scratch = os.environ.get("RSI_SCRATCH_DIR", "").strip()
    if rsi_scratch:
        return Path(rsi_scratch) / "hotswap-sessions"
    return DEFAULT_SESSIONS_ROOT


def resolve_active_session_id(
    sessions_root: Path,
    session_id: str | None,
    *,
    mode: str | None = None,
) -> str:
    """Return ``session_id`` if given, else auto-select the sole active session under ``sessions_root``."""
    if session_id and str(session_id).strip():
        return str(session_id).strip()
    matches: list[str] = []
    if sessions_root.is_dir():
        for entry in sorted(sessions_root.iterdir()):
            if not entry.is_dir():
                continue
            sfile = entry / "session.json"
            if not sfile.is_file():
                continue
            try:
                data = json.loads(sfile.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if not isinstance(data, dict):
                continue
            if data.get("state") == STATE_STOPPED:
                continue
            is_pd = data.get("mode") == "composite_pd"
            if mode == "pd" and not is_pd:
                continue
            if mode == "single" and is_pd:
                continue
            matches.append(str(data.get("session_id") or entry.name))
    if len(matches) == 1:
        return matches[0]
    if not matches:
        kind = "PD " if mode == "pd" else ("single-instance " if mode == "single" else "")
        raise HotswapClientError(
            f"No active {kind}hotswap session found under {sessions_root}; pass --session <id> or start one first.",
            failure_domain=DOMAIN_ENV_PREFLIGHT,
        )
    raise HotswapClientError(
        f"Multiple active hotswap sessions found under {sessions_root}: {matches}; pass --session <id> explicitly.",
        payload={"ok": False, "error": "ambiguous_active_sessions", "sessions": matches},
        failure_domain=DOMAIN_ENV_PREFLIGHT,
    )


def extract_apply_mode(receipt: dict[str, Any]) -> str:
    """Normalize a hotswap receipt into canonical ``apply_mode``."""
    if not isinstance(receipt, dict):
        return "cold_restart"
    if receipt.get("inplace_restarted") or receipt.get("auto_routed_to_restart"):
        return "inplace_restart"
    tier = str(receipt.get("tier") or receipt.get("effective_tier") or receipt.get("execution_mode") or "").strip().lower()
    if tier in {"hot_fast", "hot_graph", "cold_restart", "inplace_restart"}:
        return tier
    if tier.startswith("hot_config"):
        return "hot_config"
    action = str(receipt.get("action") or "").strip().lower()
    if action in {"config-apply", "pd-config-apply"}:
        return "hot_config"
    return "cold_restart"


def write_sanitized_receipt(receipt: dict[str, Any], out_path: Path | str) -> Path:
    """Write a stripped, ``<50 KB`` sanitized hotswap receipt JSON with canonical ``apply_mode``."""
    target = Path(out_path)
    sanitized = _sanitize_receipt_for_handoff(dict(receipt))
    if isinstance(sanitized, dict) and not sanitized.get("apply_mode"):
        sanitized["apply_mode"] = extract_apply_mode(receipt)
    _write_json_atomic(target, sanitized, mode=0o644)
    return target
