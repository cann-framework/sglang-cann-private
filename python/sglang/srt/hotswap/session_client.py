#!/usr/bin/env python3
"""Single-instance hot-swap orchestrator and unified multi-engine CLI.

Persistence/snapshot/audit live in ``sglang.srt.hotswap.session_store``, HTTP/SSH transport
in ``sglang.srt.hotswap.control_client``, and launch/scheduler bridging in
``sglang.srt.hotswap.local_launcher``. Re-exports remain available here for compatibility.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import subprocess
import sys
import time
import traceback
from typing import Any
from urllib.request import urlopen

def _bootstrap_pkg_for_standalone_cli() -> None:
    import importlib
    import types

    pkg_dir = Path(__file__).resolve().parent
    parts = "sglang.srt.hotswap".split(".")
    py_root = pkg_dir.parents[len(parts) - 1]
    if str(py_root) not in sys.path:
        sys.path.insert(0, str(py_root))
    parent_pkg = ".".join(parts[:-1])
    expected_parent_dir = str(pkg_dir.parent.resolve())
    need_stub = False
    try:
        mod = importlib.import_module(parent_pkg)
        paths = [str(Path(p).resolve()) for p in getattr(mod, "__path__", [])]
        if expected_parent_dir not in paths:
            need_stub = True
    except Exception:
        need_stub = True
    if need_stub:
        cur = py_root
        parent_obj = None
        for idx in range(len(parts) - 1):
            name = ".".join(parts[: idx + 1])
            cur = cur / parts[idx]
            existing = sys.modules.get(name)
            if existing is not None and hasattr(existing, "__path__"):
                existing_paths = list(existing.__path__)
                if str(cur) not in existing_paths:
                    existing.__path__ = [str(cur)] + existing_paths
                mod_obj = existing
            else:
                mod_obj = types.ModuleType(name)
                mod_obj.__path__ = [str(cur)]
                mod_obj.__package__ = name
                sys.modules[name] = mod_obj
            if parent_obj is not None:
                setattr(parent_obj, parts[idx], mod_obj)
            parent_obj = mod_obj


_bootstrap_pkg_for_standalone_cli()

from sglang.srt.hotswap.control_client import (  # noqa: E402, F401
    _cleanup_peer_host,
    _control_post,
    _open_control_request,
    _restore_local_workspace,
    _ssh_base_args,
    _sync_files_to_peer,
    probe_free_port,
    run_restart_hook,
)
from sglang.srt.hotswap.control_protocol import (  # noqa: E402, F401
    build_rollback_receipt,
    evaluate_two_phase_probe,
)
from sglang.srt.hotswap.engine_adapter import EngineAdapter, GraphCapabilityError, LaunchSpec  # noqa: E402, F401
from sglang.srt.hotswap.adapter import get_adapter  # noqa: E402, F401
from sglang.srt.hotswap.local_launcher import (  # noqa: E402, F401
    _best_effort_stop_on_preflight_failure,
    _default_run_cmd,
    _invoke_run_cmd,
    _parse_extra_env,
    build_restart_cache_env,
    render_launch_script,
    resolve_ascend_cache_path,
    stop_local_session,
)
from sglang.srt.hotswap.session_store import (  # noqa: E402, F401
    AUDIT_HISTORY_LIMIT,
    AUDIT_MICRO_EDIT_MAX_LINES,
    AUDIT_STREAK_WARNING_THRESHOLD,
    BASE_MANIFEST_FILENAME,
    COLD_EXTENSIONS,
    DEFAULT_ASCEND_CACHE_SUBDIR,
    DEFAULT_CONTEXT_PATH,
    DEFAULT_LEASE_SECONDS,
    DEFAULT_MAX_CONSECUTIVE_RESTARTS,
    DEFAULT_POLICY_MODE,
    DEFAULT_QUEUE_TIMEOUT,
    DEFAULT_RECEIPTS_SUBDIR,
    DEFAULT_RESTART_TIMEOUT,
    DEFAULT_RPC_TIMEOUT,
    DEFAULT_SESSIONS_ROOT,
    DOMAIN_AMBIGUOUS_DEVICE_DIRTY,
    DOMAIN_ENV_PREFLIGHT,
    DOMAIN_HOTSWAP_BOUNDARY,
    DOMAIN_INFRA_TRANSPORT,
    DOMAIN_PATCH_CODE,
    EXIT_DIRTY_STATE,
    EXIT_ERROR,
    EXIT_FX_INLINED_BYPASS,
    EXIT_LOCK_CONTENTION,
    EXIT_OK,
    EXIT_POLICY_BLOCKED,
    EXIT_UNVERIFIED_NOT_HIT,
    IGNORED_DIRS,
    MAX_MIRRORED_RECEIPT_BYTES,
    SNAPSHOT_BLOBS_SUBDIR,
    STATE_APPLYING,
    STATE_COMMITTING,
    STATE_DIRTY,
    STATE_FAILED,
    STATE_IDLE,
    STATE_PENDING_VERIFY,
    STATE_REVERTING,
    STATE_STOPPED,
    TIER_COLD_RESTART,
    TRACKED_NON_PY_FILENAMES,
    HotswapClientError,
    _advance_base_snapshot_from_pending,
    _capture_pending_snapshot,
    _cold_extensions,
    _compute_patch_fingerprint,
    _ensure_audit_state,
    _file_fingerprint,
    _iter_python_files,
    _iter_tracked_non_python_files,
    _load_base_manifests,
    _load_session,
    _mirror_lightweight_receipt,
    _next_op_seq,
    _rel_path_to_module,
    _require_not_dirty,
    _resolve_default_receipts_root,
    _resolve_default_sessions_root,
    _sanitize_receipt_for_handoff,
    _save_base_manifest,
    _save_session,
    _sha256_bytes,
    _store_or_link_snapshot_blob,
    _strip_sensitive_fields,
    _summarize_worker_timings,
    _truncate_str,
    _with_failure_domain,
    _write_json_0600,
    _write_json_atomic,
    acquire_session_lock,
    assert_worktree_writable,
    build_archival_attestation,
    build_hotswap_audit_summary,
    capture_base_snapshot,
    capture_non_py_manifest,
    check_readonly_roots,
    classify_apply_failure_domain,
    compute_workspace_changes,
    count_changed_lines,
    get_active_adapter,
    load_context_hotswap_defaults,
    order_modules_new_first,
    precheck_python_syntax,
    record_hotswap_audit_event,
    extract_apply_mode,
    resolve_active_session_id,
    write_sanitized_receipt,
    set_active_adapter,
    verify_module_roots_alignment,
)


def _finalize_ready_session(
    *,
    session_dir: Path,
    session: dict[str, Any],
    code_root: Path,
    ready_timeout: int,
    run_cmd: Callable[..., Any],
    transport: Callable[..., Any],
    stop_on_failure: bool,
    receipt_prefix: str,
    queue_wait_s: float | None = None,
    t_start: float | None = None,
    preserve_existing_snapshot: bool = False,
    accept_new_instance_id: bool = False,
) -> dict[str, Any]:
    """Wait for `/ma/control` ping readiness, run Fail-Closed preflight gates, and persist slim session."""
    overall_t0 = t_start if t_start is not None else time.monotonic()
    control_url = str(session["control_url"])
    control_token = str(session["control_token"])
    instance_id = str(session["instance_id"])
    resolved_scheduler = str(session.get("scheduler") or "local")

    t_ready_start = time.monotonic()
    deadline = t_ready_start + max(1, ready_timeout)
    last_err: str | None = None
    ping_resp: dict[str, Any] | None = None
    poll_iter = 0
    while time.monotonic() <= deadline:
        try:
            resp = _control_post(control_url, control_token, {"action": "ping"}, timeout=15.0, transport=transport)
            if resp.get("ok"):
                ping_resp = resp
                break
            last_err = str(resp)
        except Exception as exc:
            last_err = str(exc)
        poll_iter += 1
        time.sleep(0.2 if ready_timeout <= 5 else 1.0)
    ready_wait_s = round(time.monotonic() - t_ready_start, 4)

    if ping_resp is None:
        if stop_on_failure:
            _best_effort_stop_on_preflight_failure(session_dir, session, run_cmd=run_cmd)
        raise HotswapClientError(
            f"Service did not become ready on {control_url}: {last_err}",
            payload={
                "ok": False,
                "error": f"Service did not become ready on {control_url}: {last_err}",
                "session_id": session["session_id"],
                "state": session.get("state"),
                "ready_wait_s": ready_wait_s,
                "queue_wait_s": queue_wait_s,
                "elapsed_s": round(time.monotonic() - overall_t0, 4),
            },
            failure_domain=DOMAIN_ENV_PREFLIGHT,
        )

    try:
        rank_pings = ping_resp.get("rank_results") or []
        if not rank_pings:
            raise HotswapClientError("ma_ping returned empty rank_results", failure_domain=DOMAIN_ENV_PREFLIGHT)

        observed_ids = {rp.get("instance_id") for rp in rank_pings if rp.get("instance_id")}
        if accept_new_instance_id:
            if len(observed_ids) > 1:
                raise HotswapClientError(
                    f"Inconsistent rank instance_ids after in-place restart: {sorted(observed_ids)}",
                    failure_domain=DOMAIN_ENV_PREFLIGHT,
                )
            if len(observed_ids) == 1:
                instance_id = str(next(iter(observed_ids)))
                session["instance_id"] = instance_id
        for rp in rank_pings:
            if not accept_new_instance_id and rp.get("instance_id") and rp.get("instance_id") != instance_id:
                raise HotswapClientError(
                    f"instance_id mismatch (T-13): expected {instance_id}, got {rp.get('instance_id')}",
                    failure_domain=DOMAIN_ENV_PREFLIGHT,
                )
            caps = rp.get("capabilities") or {}
            if not caps.get("compatible", False):
                raise HotswapClientError(
                    "Engine API capability gate failed (Fail-Closed): "
                    + ", ".join(caps.get("missing") or ["unknown"]),
                    failure_domain=DOMAIN_ENV_PREFLIGHT,
                )

        alignment = verify_module_roots_alignment(
            code_root,
            rank_pings,
            multi_node=bool(session.get("peer_hosts")),
        )
    except Exception:
        if stop_on_failure:
            _best_effort_stop_on_preflight_failure(session_dir, session, run_cmd=run_cmd)
        raise

    snapshot_dir = session_dir / "base_snapshot"
    manifest_file = session_dir / BASE_MANIFEST_FILENAME
    has_existing_manifest = preserve_existing_snapshot and snapshot_dir.is_dir() and (
        manifest_file.is_file() or bool(session.get("base_manifest"))
    )
    if has_existing_manifest:
        manifest, non_py_manifest = _load_base_manifests(session_dir, session)
        manifest_path = _save_base_manifest(session_dir, manifest, non_py_manifest)
    else:
        manifest = capture_base_snapshot(code_root, snapshot_dir)
        non_py_manifest = capture_non_py_manifest(code_root)
        manifest_path = _save_base_manifest(session_dir, manifest, non_py_manifest)

    rank0 = rank_pings[0]
    seq = _next_op_seq(session)
    session.pop("base_manifest", None)
    session.pop("base_non_py_manifest", None)
    session.update({
        "state": STATE_IDLE,
        "execution_mode": rank0.get("execution_mode", "eager"),
        "runtime_mode_info": {
            k: rank0.get(k)
            for k in (
                "execution_mode",
                "mrv2_enabled",
                "compilation_mode",
                "cudagraph_mode",
                "enable_npugraph_ex",
                "has_breakable_wrapper",
                "has_updatable_graph",
                "runner_class",
                "graph_managers",
                "engine",
                "enable_torch_compile",
                "decode_graph_backend",
                "prefill_graph_backend",
                "disaggregation_mode",
                "tp_size",
                "dp_size",
                "ep_size",
                "pp_size",
                "has_draft_worker",
            )
        },
        "env_matrix": rank0.get("env_matrix") or {},
        "capabilities": rank0.get("capabilities") or {},
        "boot_limits": rank0.get("boot_limits") or {},
        "module_roots_alignment": alignment,
        "base_manifest_path": str(manifest_path),
        "base_manifest_count": len(manifest),
        "base_non_py_manifest_count": len(non_py_manifest or {}),
    })
    _save_session(session_dir, session)

    receipt_path = session_dir / f"{receipt_prefix}-{seq:03d}.json"
    out: dict[str, Any] = {
        "ok": True,
        "session_id": session["session_id"],
        "state": STATE_IDLE,
        "instance_id": instance_id,
        "control_url": control_url,
        "scheduler": resolved_scheduler,
        "job_name": session.get("job_name"),
        "qrun_job_id": session.get("qrun_job_id"),
        "execution_mode": session["execution_mode"],
        "boot_limits": session["boot_limits"],
        "env_matrix": session["env_matrix"],
        "capabilities": session["capabilities"],
        "extra_env": session.get("extra_env") or {},
        "op_seq": seq,
        "receipt_path": str(receipt_path),
        "ready_wait_s": ready_wait_s,
        "elapsed_s": round(time.monotonic() - overall_t0, 4),
    }
    if queue_wait_s is not None:
        out["queue_wait_s"] = round(queue_wait_s, 4)
    if session.get("effective_lease_seconds") is not None:
        out["effective_lease_seconds"] = session["effective_lease_seconds"]
    if session.get("queue_warnings"):
        out["queue_warnings"] = list(session["queue_warnings"])
    if receipt_prefix == "attach":
        out["attached"] = True
    _write_json_0600(receipt_path, out)
    return out


def cmd_serve(
    *,
    session_id: str,
    code_root: Path,
    model_path: str,
    sessions_root: Path = DEFAULT_SESSIONS_ROOT,
    port: int | None = None,
    host: str = "127.0.0.1",
    npus: int = 1,
    lease_seconds: int | None = None,
    policy_mode: str | None = None,
    peer_hosts: list[str] | None = None,
    extra_engine_args: list[str] | None = None,
    extra_env: list[str] | None = None,
    cache_isolation_sha: str | None = None,
    ascend_cache_dir: Path | None = None,
    ready_timeout: int = 300,
    restart_hook: str | None = None,
    restart_timeout: int = DEFAULT_RESTART_TIMEOUT,
    max_consecutive_restarts: int = DEFAULT_MAX_CONSECUTIVE_RESTARTS,
    readonly_roots: list[Path] | None = None,
    run_cmd: Callable[..., Any] = _default_run_cmd,
    transport: Callable[..., Any] = urlopen,
) -> dict[str, Any]:
    """Launch a local resident inference server with /ma/control enabled."""
    t_start = time.monotonic()
    eng = get_adapter()
    set_active_adapter(eng)
    eff_lease = lease_seconds if lease_seconds is not None else DEFAULT_LEASE_SECONDS
    eff_policy = policy_mode or DEFAULT_POLICY_MODE
    if eff_lease <= 0:
        raise HotswapClientError("lease_seconds must be positive", failure_domain=DOMAIN_ENV_PREFLIGHT)

    code_root = Path(code_root).expanduser().resolve()
    assert_worktree_writable(code_root)
    actual_port = probe_free_port(host=host, preferred_port=port)
    instance_id = f"ma-{session_id}-{secrets.token_hex(6)}"
    control_token = secrets.token_urlsafe(32)
    session_dir = sessions_root / session_id
    session_dir.mkdir(parents=True, exist_ok=True)
    ascend_cache = resolve_ascend_cache_path(sessions_root, ascend_cache_dir)

    launch_script = render_launch_script(
        session_dir=session_dir,
        code_root=code_root,
        model_path=model_path,
        port=actual_port,
        instance_id=instance_id,
        control_token=control_token,
        host=host,
        npus=npus,
        extra_engine_args=extra_engine_args,
        extra_env=extra_env,
        cache_isolation_sha=cache_isolation_sha,
        ascend_cache_dir=ascend_cache,
        adapter=eng,
    )
    session: dict[str, Any] = {
        "session_id": session_id,
        "engine": eng.engine_name,
        "instance_id": instance_id,
        "state": "STARTING",
        "code_root": str(code_root),
        "model_path": str(model_path),
        "host": host,
        "port": actual_port,
        "control_url": f"http://{host}:{actual_port}/ma/control",
        "health_url": f"http://{host}:{actual_port}{eng.health_path}",
        "control_token": control_token,
        "scheduler": "local",
        "npus": npus,
        "lease_seconds": eff_lease,
        "policy_mode": eff_policy,
        "peer_hosts": list(peer_hosts or []),
        "launch_script": str(launch_script),
        "ascend_cache_path": str(ascend_cache),
        "restart_hook": (restart_hook or "").strip(),
        "restart_timeout": max(1, int(restart_timeout)),
        "max_consecutive_restarts": max(1, int(max_consecutive_restarts)),
        "readonly_roots": [str(Path(p).resolve()) for p in (readonly_roots or [])],
        "consecutive_restart_failures": 0,
        "cumulative_inplace_restarts": 0,
        "op_seq": 0,
        "generation": 0,
        "created_at": time.time(),
    }
    _save_session(session_dir, session)

    if transport is urlopen:
        serve_log = session_dir / "serve.log"
        with serve_log.open("wb") as log_fp:
            proc = subprocess.Popen(
                ["bash", str(launch_script)],
                stdout=log_fp,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        session["local_pid"] = proc.pid
        session["serve_log"] = str(serve_log)
        _save_session(session_dir, session)

    return _finalize_ready_session(
        session_dir=session_dir,
        session=session,
        code_root=code_root,
        ready_timeout=ready_timeout,
        run_cmd=run_cmd,
        transport=transport,
        stop_on_failure=True,
        receipt_prefix="serve",
        queue_wait_s=None,
        t_start=t_start,
        preserve_existing_snapshot=False,
    )

def cmd_attach(
    *,
    session_id: str,
    sessions_root: Path = DEFAULT_SESSIONS_ROOT,
    control_url: str | None = None,
    control_token: str | None = None,
    code_root: Path | None = None,
    policy_mode: str | None = None,
    ready_timeout: int = 300,
    restart_hook: str | None = None,
    restart_timeout: int | None = None,
    max_consecutive_restarts: int | None = None,
    readonly_roots: list[Path] | None = None,
    ascend_cache_dir: Path | None = None,
    run_cmd: Callable[..., Any] = _default_run_cmd,
    transport: Callable[..., Any] = urlopen,
) -> tuple[int, dict[str, Any]]:
    """Attach to an existing session OR an externally launched server via --control-url."""
    t_start = time.monotonic()
    eng = get_adapter()
    set_active_adapter(eng)
    session_dir = sessions_root / session_id
    with acquire_session_lock(session_dir):
        session_file = session_dir / "session.json"
        external_attach = bool(control_url and not session_file.is_file())
        if external_attach:
            if code_root is None:
                raise HotswapClientError(
                    "External attach with --control-url requires --code-root.",
                    failure_domain=DOMAIN_ENV_PREFLIGHT,
                )
            resolved_root = Path(code_root).expanduser().resolve()
            assert_worktree_writable(resolved_root)
            tok = (control_token or os.environ.get("MA_CONTROL_TOKEN") or "").strip()
            session = {
                "session_id": session_id,
                "engine": eng.engine_name,
                "instance_id": f"ext-{session_id}",
                "state": "STARTING",
                "code_root": str(resolved_root),
                "control_url": control_url.strip(),
                "control_token": tok,
                "scheduler": "external",
                "policy_mode": policy_mode or DEFAULT_POLICY_MODE,
                "peer_hosts": [],
                "op_seq": 0,
                "generation": 0,
                "consecutive_restart_failures": 0,
                "cumulative_inplace_restarts": 0,
                "created_at": time.time(),
            }
            _save_session(session_dir, session)
            state = "STARTING"
        else:
            session = _load_session(session_dir)
            _require_not_dirty(session)
            state = session.get("state")
            if state == STATE_STOPPED:
                raise HotswapClientError(
                    f"Cannot attach to STOPPED session {session_id}; launch or attach a new session.",
                    failure_domain=DOMAIN_ENV_PREFLIGHT,
                )
            if state not in {"STARTING", STATE_IDLE}:
                raise HotswapClientError(
                    f"Cannot attach in state={state}; expected STARTING or IDLE.",
                    failure_domain=DOMAIN_HOTSWAP_BOUNDARY,
                )
            if control_url:
                session["control_url"] = control_url.strip()
            if control_token:
                session["control_token"] = control_token.strip()
            if code_root is not None:
                session["code_root"] = str(Path(code_root).expanduser().resolve())
            if policy_mode:
                session["policy_mode"] = policy_mode

        if restart_hook is not None:
            session["restart_hook"] = restart_hook.strip()
        if restart_timeout is not None:
            session["restart_timeout"] = max(1, int(restart_timeout))
        if max_consecutive_restarts is not None:
            session["max_consecutive_restarts"] = max(1, int(max_consecutive_restarts))
        if readonly_roots is not None:
            session["readonly_roots"] = [str(Path(p).resolve()) for p in readonly_roots]
        if ascend_cache_dir is not None:
            session["ascend_cache_path"] = str(resolve_ascend_cache_path(sessions_root, ascend_cache_dir))
        else:
            session.setdefault("ascend_cache_path", str(resolve_ascend_cache_path(sessions_root)))
        _save_session(session_dir, session)

        resolved_code_root = Path(session["code_root"])
        assert_worktree_writable(resolved_code_root)
        out = _finalize_ready_session(
            session_dir=session_dir,
            session=session,
            code_root=resolved_code_root,
            ready_timeout=ready_timeout,
            run_cmd=run_cmd,
            transport=transport,
            stop_on_failure=False,
            receipt_prefix="attach",
            queue_wait_s=None,
            t_start=t_start,
            preserve_existing_snapshot=(state == STATE_IDLE),
            accept_new_instance_id=external_attach,
        )
        out["attached"] = True
        return EXIT_OK, out

def cmd_classify(
    *,
    session_id: str,
    sessions_root: Path = DEFAULT_SESSIONS_ROOT,
    policy_mode: str | None = None,
    allow_cold: bool = False,
) -> tuple[int, dict[str, Any]]:
    t_start = time.monotonic()
    session_dir = sessions_root / session_id
    session = _load_session(session_dir)
    code_root = Path(session["code_root"])
    snapshot_dir = session_dir / "base_snapshot"
    base_manifest, base_non_py_manifest = _load_base_manifests(session_dir, session)
    changes, deleted = compute_workspace_changes(
        code_root,
        snapshot_dir,
        base_manifest,
        base_non_py_manifest,
    )

    eff_policy = policy_mode or session.get("policy_mode", DEFAULT_POLICY_MODE)
    eng = get_active_adapter()
    assert eng.classify_code_diff is not None
    result = eng.classify_code_diff(
        changes,
        execution_mode=session.get("execution_mode", "aclgraph"),
        policy_mode=eff_policy,
        allow_cold=allow_cold,
    )
    if deleted:
        result.tier = "cold_restart"
        result.recapture_decode_graph = False
        result.reasons.append(f"deleted files require cold_restart: {deleted}")

    payload = {
        "ok": True,
        "session_id": session_id,
        "execution_mode": session.get("execution_mode"),
        "policy_mode": eff_policy,
        "deleted_files": deleted,
        "elapsed_s": round(time.monotonic() - t_start, 4),
        **result.to_dict(),
    }
    if result.tier == "cold_restart" and eff_policy == "fast_iter" and not allow_cold:
        return EXIT_POLICY_BLOCKED, _with_failure_domain(payload, DOMAIN_HOTSWAP_BOUNDARY)
    return EXIT_OK, payload


def _load_config_updates(
    *,
    set_items: list[str] | None = None,
    config_patch_path: Path | None = None,
    updates: dict[str, Any] | None = None,
) -> dict[str, Any]:
    merged: dict[str, Any] = {}
    if config_patch_path is not None:
        try:
            raw = json.loads(config_patch_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise HotswapClientError(
                f"Failed to read --config-patch {config_patch_path}: {exc}",
                failure_domain=DOMAIN_PATCH_CODE,
            ) from exc
        if not isinstance(raw, dict):
            raise HotswapClientError(
                f"--config-patch must contain a JSON object, got {type(raw).__name__}",
                failure_domain=DOMAIN_PATCH_CODE,
            )
        merged.update(raw)
    if updates:
        merged.update(updates)
    if set_items:
        try:
            eng = get_active_adapter()
            assert eng.parse_config_assignments is not None
            merged.update(eng.parse_config_assignments(set_items))
        except ValueError as exc:
            raise HotswapClientError(str(exc), failure_domain=DOMAIN_PATCH_CODE) from exc
    return merged


def cmd_config_classify(
    *,
    session_id: str,
    sessions_root: Path = DEFAULT_SESSIONS_ROOT,
    set_items: list[str] | None = None,
    config_patch_path: Path | None = None,
    updates: dict[str, Any] | None = None,
) -> tuple[int, dict[str, Any]]:
    t_start = time.monotonic()
    session_dir = sessions_root / session_id
    session = _load_session(session_dir)
    merged = _load_config_updates(
        set_items=set_items,
        config_patch_path=config_patch_path,
        updates=updates,
    )
    eng = get_active_adapter()
    assert eng.classify_config_patch is not None
    result = eng.classify_config_patch(
        merged,
        execution_mode=session.get("execution_mode", "aclgraph"),
        boot_limits=session.get("boot_limits") or {},
    )
    payload = {
        "ok": result.tier != TIER_COLD_RESTART,
        "session_id": session_id,
        "execution_mode": session.get("execution_mode"),
        "boot_limits": session.get("boot_limits") or {},
        "requested_updates": merged,
        "elapsed_s": round(time.monotonic() - t_start, 4),
        **result.to_dict(),
    }
    if result.tier == TIER_COLD_RESTART:
        return EXIT_POLICY_BLOCKED, _with_failure_domain(payload, DOMAIN_HOTSWAP_BOUNDARY)
    return EXIT_OK, payload


def cmd_config_apply(
    *,
    session_id: str,
    sessions_root: Path = DEFAULT_SESSIONS_ROOT,
    set_items: list[str] | None = None,
    config_patch_path: Path | None = None,
    updates: dict[str, Any] | None = None,
    rpc_timeout: float = DEFAULT_RPC_TIMEOUT,
    transport: Callable[..., Any] = urlopen,
) -> tuple[int, dict[str, Any]]:
    t_start = time.monotonic()
    session_dir = sessions_root / session_id
    with acquire_session_lock(session_dir):
        session = _load_session(session_dir)
        _require_not_dirty(session)
        if session.get("state") != STATE_IDLE:
            raise HotswapClientError(
                f"Cannot config-apply in state={session.get('state')}; expected IDLE (commit or revert first)."
            )

        merged = _load_config_updates(
            set_items=set_items,
            config_patch_path=config_patch_path,
            updates=updates,
        )
        if not merged:
            return EXIT_OK, {
                "ok": True,
                "session_id": session_id,
                "no_op": True,
                "state": STATE_IDLE,
                "elapsed_s": round(time.monotonic() - t_start, 4),
            }

        eng = get_active_adapter()
        assert eng.classify_config_patch is not None
        classification = eng.classify_config_patch(
            merged,
            execution_mode=session.get("execution_mode", "aclgraph"),
            boot_limits=session.get("boot_limits") or {},
        )
        if classification.tier == TIER_COLD_RESTART:
            return EXIT_POLICY_BLOCKED, _with_failure_domain(
                {
                    "ok": False,
                    "error": "cold_restart_required",
                    "session_id": session_id,
                    "execution_mode": session.get("execution_mode"),
                    "boot_limits": session.get("boot_limits") or {},
                    "requested_updates": merged,
                    "elapsed_s": round(time.monotonic() - t_start, 4),
                    **classification.to_dict(),
                },
                DOMAIN_HOTSWAP_BOUNDARY,
            )

        session["state"] = STATE_APPLYING
        _save_session(session_dir, session)

        rpc_payload = {
            "action": "update_config",
            "worker_updates": classification.worker_updates,
            "scheduler_updates": classification.scheduler_updates,
            "api_server_updates": classification.api_server_updates,
            "recapture_decode_graph": classification.recapture_decode_graph,
            "requires_quiesce": classification.requires_quiesce,
        }

        t_rpc = time.monotonic()
        try:
            resp = _control_post(
                session["control_url"],
                session["control_token"],
                rpc_payload,
                timeout=rpc_timeout,
                transport=transport,
            )
        except Exception as rpc_err:
            rpc_s = round(time.monotonic() - t_rpc, 4)
            session["state"] = STATE_DIRTY
            _save_session(session_dir, session)
            return EXIT_DIRTY_STATE, _with_failure_domain(
                {
                    "ok": False,
                    "error": f"update_config_rpc_failed: {rpc_err}",
                    "state": STATE_DIRTY,
                    "dirty": True,
                    "rpc_s": rpc_s,
                    "elapsed_s": round(time.monotonic() - t_start, 4),
                },
                DOMAIN_INFRA_TRANSPORT,
            )
        rpc_s = round(time.monotonic() - t_rpc, 4)

        if not resp.get("ok"):
            rolled_back = bool(resp.get("rolled_back"))
            rollback_ok = bool(resp.get("rollback_ok"))
            if rolled_back and rollback_ok:
                session["state"] = STATE_IDLE
                session["pending_config_updates"] = {}
                _save_session(session_dir, session)
                return EXIT_ERROR, _with_failure_domain(
                    {
                        "ok": False,
                        "error": resp.get("error") or f"update_config failed at stage={resp.get('stage')}",
                        "stage": resp.get("stage"),
                        "rolled_back": True,
                        "rollback_ok": True,
                        "state": STATE_IDLE,
                        "dirty": False,
                        "rpc_s": rpc_s,
                        "elapsed_s": round(time.monotonic() - t_start, 4),
                        "control_response": resp,
                    },
                    DOMAIN_PATCH_CODE,
                )
            session["state"] = STATE_DIRTY
            _save_session(session_dir, session)
            return EXIT_DIRTY_STATE, _with_failure_domain(
                {
                    "ok": False,
                    "error": resp.get("error") or f"update_config failed with dirty rollback at stage={resp.get('stage')}",
                    "stage": resp.get("stage"),
                    "rolled_back": rolled_back,
                    "rollback_ok": rollback_ok,
                    "state": STATE_DIRTY,
                    "dirty": True,
                    "rpc_s": rpc_s,
                    "elapsed_s": round(time.monotonic() - t_start, 4),
                    "control_response": resp,
                },
                DOMAIN_AMBIGUOUS_DEVICE_DIRTY,
            )

        rank_results = resp.get("rank_results") or []
        gens = [r.get("generation") for r in rank_results if isinstance(r, dict)]
        if not gens or len(set(gens)) != 1 or gens[0] is None:
            session["state"] = STATE_DIRTY
            _save_session(session_dir, session)
            return EXIT_DIRTY_STATE, _with_failure_domain(
                {
                    "ok": False,
                    "error": f"inconsistent rank generations after update_config: {gens}",
                    "state": STATE_DIRTY,
                    "dirty": True,
                    "rpc_s": rpc_s,
                    "elapsed_s": round(time.monotonic() - t_start, 4),
                },
                DOMAIN_AMBIGUOUS_DEVICE_DIRTY,
            )

        new_gen = int(gens[0])
        pending_cfg = {
            "worker": classification.worker_updates,
            "scheduler": classification.scheduler_updates,
            "api_server": classification.api_server_updates,
        }
        patch_fp = _compute_patch_fingerprint(applied_hashes={}, config_updates=pending_cfg)
        seq = _next_op_seq(session)
        session.update({
            "state": STATE_PENDING_VERIFY,
            "consecutive_restart_failures": 0,
            "pending_generation": new_gen,
            "pending_changed_files": [],
            "pending_created_files": [],
            "pending_rebound_symbols": [],
            "pending_touched_backbone_forwards": [],
            "pending_capture_counts": [],
            "pending_config_updates": pending_cfg,
            "pending_applied_hashes": {},
            "pending_patch_fingerprint": patch_fp,
            "verified_generation": None,
            "verified_fingerprint": None,
            "stats_frozen_generation": None,
            "stats_frozen_probe": None,
        })
        audit_summary = record_hotswap_audit_event(
            session,
            op="config_apply",
            execution_mode="config_apply",
            files=[],
            changed_lines=0,
        )
        _save_session(session_dir, session)

        receipt_path = session_dir / f"apply-cfg-{seq:03d}-gen{new_gen}.json"
        timings = {"rpc_s": rpc_s, **_summarize_worker_timings(rank_results)}
        receipt = {
            "ok": True,
            "session_id": session_id,
            "instance_id": session["instance_id"],
            "op_seq": seq,
            "generation": new_gen,
            "state": STATE_PENDING_VERIFY,
            "tier": classification.tier,
            "execution_mode": classification.tier,
            "cumulative_inplace_restarts": int(session.get("cumulative_inplace_restarts", 0)),
            "audit_summary": audit_summary,
            "audit_warning": audit_summary["audit_warning"],
            "recapture_decode_graph": classification.recapture_decode_graph,
            "requires_quiesce": classification.requires_quiesce,
            "paused": bool(resp.get("paused", False)),
            "applied_config": pending_cfg,
            "rank_results": rank_results,
            "scheduler_results": resp.get("scheduler_results"),
            "api_server_config": resp.get("api_server_config"),
            "rpc_s": rpc_s,
            "timings": timings,
            "elapsed_s": round(time.monotonic() - t_start, 4),
            "receipt_path": str(receipt_path),
        }
        _write_json_0600(receipt_path, receipt)
        return EXIT_OK, receipt


def _normalize_config_val(key: str, val: Any) -> Any:
    if key == "compilation_config.cudagraph_mode" and val is not None:
        return str(val).strip().upper()
    if key == "compilation_config.cudagraph_capture_sizes" and isinstance(val, (list, tuple)):
        return sorted(int(x) for x in val)
    if key == "scheduler_config.policy" and val is not None:
        return str(val).strip().lower()
    return val


def _verify_config_readback(
    pending_cfg: dict[str, Any],
    get_cfg_resp: dict[str, Any],
) -> tuple[bool, list[str], dict[str, Any]]:
    """Verify every updated Worker/Scheduler/APIServer config key matches live readback."""
    mismatches: list[str] = []
    worker_expected: dict[str, Any] = dict(pending_cfg.get("worker") or {})
    sched_expected: dict[str, Any] = dict(pending_cfg.get("scheduler") or {})
    api_expected: dict[str, Any] = dict(pending_cfg.get("api_server") or {})

    rank_results = get_cfg_resp.get("rank_results") or []
    if worker_expected:
        if not rank_results:
            mismatches.append("worker get_config returned empty rank_results")
        for r in rank_results:
            rank = r.get("rank", "?")
            cfg = r.get("config") or {}
            for k, exp in worker_expected.items():
                actual = _normalize_config_val(k, cfg.get(k))
                norm_exp = _normalize_config_val(k, exp)
                if actual != norm_exp:
                    mismatches.append(f"worker rank={rank} {k}: expected {norm_exp!r}, got {actual!r}")

    sched_results = get_cfg_resp.get("scheduler_results")
    if sched_expected:
        # In engines like vLLM, Scheduler/EngineCore is separate (`scheduler_results`).
        # In engines like SGLang, each TP/EP rank hosts a Scheduler so scheduler.* keys
        # live inside `rank_results[*]["config"]`.
        effective_sched = (
            sched_results if (isinstance(sched_results, list) and sched_results) else rank_results
        )
        if not effective_sched:
            mismatches.append("scheduler get_config returned empty scheduler_results")
        else:
            for idx, core in enumerate(effective_sched):
                cfg = (core.get("config") or {}) if isinstance(core, dict) else {}
                for k, exp in sched_expected.items():
                    actual = _normalize_config_val(k, cfg.get(k))
                    norm_exp = _normalize_config_val(k, exp)
                    if actual != norm_exp:
                        mismatches.append(f"scheduler core={idx} {k}: expected {norm_exp!r}, got {actual!r}")

    api_cfg = get_cfg_resp.get("api_server_config") or {}
    for k, exp in api_expected.items():
        actual = _normalize_config_val(k, api_cfg.get(k))
        norm_exp = _normalize_config_val(k, exp)
        if actual != norm_exp:
            mismatches.append(f"api_server {k}: expected {norm_exp!r}, got {actual!r}")

    summary = {
        "ok": len(mismatches) == 0,
        "checked_worker_keys": sorted(worker_expected.keys()),
        "checked_scheduler_keys": sorted(sched_expected.keys()),
        "checked_api_server_keys": sorted(api_expected.keys()),
        "mismatches": mismatches,
        "live_worker_configs": [
            {"rank": r.get("rank"), "config": r.get("config")}
            for r in rank_results
            if isinstance(r, dict)
        ],
        "live_scheduler_configs": sched_results,
        "live_api_server_config": api_cfg,
    }
    return len(mismatches) == 0, mismatches, summary


def _execute_single_inplace_restart(
    *,
    session_dir: Path,
    session: dict[str, Any],
    code_root: Path,
    hook_cmd: str,
    reason: str,
    changed_rels: list[str],
    deleted_rels: list[str],
    invalidate_compile_cache: bool = False,
    ready_timeout: int,
    t_start: float,
    run_cmd: Callable[..., Any],
    transport: Callable[..., Any],
    run_hook: Callable[..., Any] | None = None,
) -> tuple[int, dict[str, Any]]:
    """Invoke ``--restart-hook`` to restart the resident server in-place without releasing NPU allocation."""
    max_fails = max(1, int(session.get("max_consecutive_restarts", DEFAULT_MAX_CONSECUTIVE_RESTARTS)))
    prev_fails = int(session.get("consecutive_restart_failures", 0))
    if prev_fails >= max_fails:
        session["state"] = STATE_FAILED
        _save_session(session_dir, session)
        return EXIT_DIRTY_STATE, _with_failure_domain(
            {
                "ok": False,
                "error": "restart_circuit_breaker_tripped",
                "state": STATE_FAILED,
                "consecutive_restart_failures": prev_fails,
                "max_consecutive_restarts": max_fails,
                "cumulative_inplace_restarts": int(session.get("cumulative_inplace_restarts", 0)),
            },
            DOMAIN_AMBIGUOUS_DEVICE_DIRTY,
        )

    peers: list[str] = list(session.get("peer_hosts") or [])
    if peers and (changed_rels or deleted_rels):
        for peer in peers:
            _sync_files_to_peer(
                session_dir,
                peer,
                code_root,
                changed_rels,
                source_root=code_root,
                unlink_paths=deleted_rels,
                run_cmd=run_cmd,
            )

    restart_timeout = float(session.get("restart_timeout", DEFAULT_RESTART_TIMEOUT))
    cache_env = build_restart_cache_env(
        session,
        sessions_root=session_dir.parent,
        invalidate_compile_cache=invalidate_compile_cache,
        changed_files=list(changed_rels) + list(deleted_rels),
    )
    hook_ok, hook_elapsed, hook_info = run_restart_hook(
        hook_cmd,
        timeout=restart_timeout,
        env_extra={
            "MA_HOTSWAP_SESSION_ID": str(session.get("session_id") or ""),
            "MA_HOTSWAP_RESTART_REASON": reason,
            "MA_HOTSWAP_TARGET": "single",
            "MA_HOTSWAP_CODE_ROOT": str(code_root),
            **cache_env,
        },
        run_hook=run_hook,
    )
    if not hook_ok:
        new_fails = prev_fails + 1
        tripped = new_fails >= max_fails
        session["consecutive_restart_failures"] = new_fails
        session["state"] = STATE_FAILED if tripped else STATE_DIRTY
        _save_session(session_dir, session)
        seq = _next_op_seq(session)
        _save_session(session_dir, session)
        receipt = _with_failure_domain(
            {
                "ok": False,
                "session_id": session.get("session_id"),
                "op_seq": seq,
                "execution_mode": "cold_restart_inplace",
                "restart_reason": reason,
                "state": session["state"],
                "circuit_breaker_tripped": tripped,
                "consecutive_restart_failures": new_fails,
                "max_consecutive_restarts": max_fails,
                "cumulative_inplace_restarts": int(session.get("cumulative_inplace_restarts", 0)),
                "restart_elapsed_sec": hook_elapsed,
                "hook_result": hook_info,
                "elapsed_s": round(time.monotonic() - t_start, 4),
            },
            DOMAIN_AMBIGUOUS_DEVICE_DIRTY if tripped else DOMAIN_INFRA_TRANSPORT,
        )
        _write_json_0600(session_dir / f"apply-restart-{seq:03d}.json", receipt)
        return EXIT_DIRTY_STATE, receipt

    try:
        reattach_out = _finalize_ready_session(
            session_dir=session_dir,
            session=session,
            code_root=code_root,
            ready_timeout=ready_timeout,
            run_cmd=run_cmd,
            transport=transport,
            stop_on_failure=False,
            receipt_prefix="inplace-restart",
            t_start=t_start,
            preserve_existing_snapshot=False,
            accept_new_instance_id=True,
        )
    except Exception as exc:
        new_fails = prev_fails + 1
        tripped = new_fails >= max_fails
        session["consecutive_restart_failures"] = new_fails
        session["state"] = STATE_FAILED if tripped else STATE_DIRTY
        _save_session(session_dir, session)
        return EXIT_DIRTY_STATE, _with_failure_domain(
            {
                "ok": False,
                "error": f"post_restart_ping_failed: {exc}",
                "execution_mode": "cold_restart_inplace",
                "restart_reason": reason,
                "state": session["state"],
                "circuit_breaker_tripped": tripped,
                "consecutive_restart_failures": new_fails,
                "max_consecutive_restarts": max_fails,
                "restart_elapsed_sec": hook_elapsed,
                "hook_result": hook_info,
                "elapsed_s": round(time.monotonic() - t_start, 4),
            },
            DOMAIN_AMBIGUOUS_DEVICE_DIRTY if tripped else DOMAIN_ENV_PREFLIGHT,
        )

    session["consecutive_restart_failures"] = 0
    session["cumulative_inplace_restarts"] = int(session.get("cumulative_inplace_restarts", 0)) + 1
    session["generation"] = 0
    session["pending_generation"] = None
    session["pending_changed_files"] = []
    session["pending_created_files"] = []
    session["pending_applied_hashes"] = {}
    session["pending_patch_fingerprint"] = None
    audit_summary = record_hotswap_audit_event(
        session,
        op="code_apply",
        execution_mode="cold_restart_inplace",
        files=list(changed_rels) + list(deleted_rels),
        changed_lines=0,
    )
    _save_session(session_dir, session)

    reattach_out.update({
        "execution_mode": "cold_restart_inplace",
        "restarted_in_place": True,
        "restart_reason": reason,
        "restart_elapsed_sec": hook_elapsed,
        "cumulative_inplace_restarts": session["cumulative_inplace_restarts"],
        "consecutive_restart_failures": 0,
        "ascend_cache_path": cache_env.get("MA_HOTSWAP_ASCEND_CACHE_PATH"),
        "compile_cache_root": cache_env.get("MA_HOTSWAP_COMPILE_CACHE_ROOT"),
        "compile_cache_invalidated": bool(invalidate_compile_cache),
        "audit_summary": audit_summary,
        "audit_warning": audit_summary["audit_warning"],
        "hook_result": hook_info,
    })
    if reattach_out.get("receipt_path"):
        _write_json_0600(Path(reattach_out["receipt_path"]), reattach_out)
    return EXIT_OK, reattach_out


def cmd_apply(
    *,
    session_id: str,
    sessions_root: Path = DEFAULT_SESSIONS_ROOT,
    allow_cold: bool = False,
    auto: bool | None = None,
    restart_hook: str | None = None,
    ready_timeout: int = 300,
    rpc_timeout: float = DEFAULT_RPC_TIMEOUT,
    run_cmd: Callable[..., Any] = _default_run_cmd,
    transport: Callable[..., Any] = urlopen,
    run_hook: Callable[..., Any] | None = None,
) -> tuple[int, dict[str, Any]]:
    t_start = time.monotonic()
    session_dir = sessions_root / session_id
    with acquire_session_lock(session_dir):
        session = _load_session(session_dir)
        if session.get("state") == STATE_FAILED:
            _require_not_dirty(session)
        effective_hook = (restart_hook if restart_hook is not None else str(session.get("restart_hook") or "")).strip()
        effective_auto = bool(effective_hook) if auto is None else bool(auto)
        code_root = Path(session["code_root"])
        snapshot_dir = session_dir / "base_snapshot"
        base_manifest, base_non_py_manifest = _load_base_manifests(session_dir, session)
        changes, deleted = compute_workspace_changes(
            code_root,
            snapshot_dir,
            base_manifest,
            base_non_py_manifest,
        )

        # Always enforce read-only repository & Python syntax prechecks before touching peers/NPU.
        changed_abs = [code_root / rel for rel in list(changes.keys()) + list(deleted)]
        check_readonly_roots(session.get("readonly_roots"), changed_abs, run_cmd=run_cmd)
        precheck_python_syntax([(rel, new_src) for rel, (_, new_src) in changes.items()])

        if session.get("state") == STATE_DIRTY:
            if effective_auto and effective_hook:
                return _execute_single_inplace_restart(
                    session_dir=session_dir,
                    session=session,
                    code_root=code_root,
                    hook_cmd=effective_hook,
                    reason="dirty",
                    changed_rels=sorted(changes.keys()),
                    deleted_rels=sorted(deleted),
                    invalidate_compile_cache=False,
                    ready_timeout=ready_timeout,
                    t_start=t_start,
                    run_cmd=run_cmd,
                    transport=transport,
                    run_hook=run_hook,
                )
            _require_not_dirty(session)

        if session.get("state") != STATE_IDLE:
            raise HotswapClientError(
                f"Cannot apply in state={session.get('state')}; expected IDLE (commit or revert first)."
            )

        if not changes and not deleted:
            audit_summary = build_hotswap_audit_summary(session)
            return EXIT_OK, {
                "ok": True,
                "session_id": session_id,
                "no_op": True,
                "state": STATE_IDLE,
                "execution_mode": "noop",
                "cumulative_inplace_restarts": int(session.get("cumulative_inplace_restarts", 0)),
                "audit_summary": audit_summary,
                "audit_warning": audit_summary["audit_warning"],
                "elapsed_s": round(time.monotonic() - t_start, 4),
            }

        eng = get_active_adapter()
        assert eng.classify_code_diff is not None
        classification = eng.classify_code_diff(
            changes,
            execution_mode=session.get("execution_mode", "aclgraph"),
            policy_mode=session.get("policy_mode", DEFAULT_POLICY_MODE),
            allow_cold=allow_cold,
        )
        if deleted or classification.tier == "cold_restart":
            if effective_auto and effective_hook:
                return _execute_single_inplace_restart(
                    session_dir=session_dir,
                    session=session,
                    code_root=code_root,
                    hook_cmd=effective_hook,
                    reason="cold_restart",
                    changed_rels=sorted(changes.keys()),
                    deleted_rels=sorted(deleted),
                    invalidate_compile_cache=bool(getattr(classification, "invalidate_compile_cache", False)),
                    ready_timeout=ready_timeout,
                    t_start=t_start,
                    run_cmd=run_cmd,
                    transport=transport,
                    run_hook=run_hook,
                )
            return EXIT_POLICY_BLOCKED, _with_failure_domain(
                {
                    "ok": False,
                    "error": "cold_restart_required",
                    "deleted_files": deleted,
                    "auto_requested": effective_auto,
                    "restart_hook_configured": bool(effective_hook),
                    **classification.to_dict(),
                },
                DOMAIN_HOTSWAP_BOUNDARY,
            )

        ordered_modules = order_modules_new_first(changes, code_root)
        changed_rels = [m["rel_path"] for m in ordered_modules]
        created_rels = [m["rel_path"] for m in ordered_modules if m["original_source"] is None]
        pending_dir = session_dir / "pending_snapshot"
        applied_hashes = _capture_pending_snapshot(pending_dir, ordered_modules)
        patch_fp = _compute_patch_fingerprint(applied_hashes=applied_hashes, config_updates={})

        # IDLE -> APPLYING
        session["state"] = STATE_APPLYING
        session["pending_changed_files"] = changed_rels
        session["pending_created_files"] = created_rels
        session["pending_applied_hashes"] = applied_hashes
        session["pending_patch_fingerprint"] = patch_fp
        session["verified_generation"] = None
        session["verified_fingerprint"] = None
        _save_session(session_dir, session)

        # Multi-node prepare phase (T-17): sync exact applied bytes from pending_snapshot BEFORE /ma/control.
        peers: list[str] = list(session.get("peer_hosts") or [])
        written_by_peer: list[tuple[str, list[str]]] = []
        try:
            for peer in peers:
                peer_written: list[str] = []
                written_by_peer.append((peer, peer_written))
                _sync_files_to_peer(
                    session_dir,
                    peer,
                    code_root,
                    changed_rels,
                    source_root=pending_dir,
                    written_rels=peer_written,
                    run_cmd=run_cmd,
                )
        except Exception as peer_err:
            # Peer prepare failed before touching NPU: roll back EVERY peer with >=1 landed file
            # (including the current peer if an earlier file landed before failure).
            peer_restore_ok = True
            for peer, peer_written in reversed(written_by_peer):
                if not peer_written:
                    continue
                try:
                    restore_rels = [r for r in peer_written if r not in created_rels]
                    unlink_rels = [r for r in peer_written if r in created_rels]
                    _sync_files_to_peer(
                        session_dir,
                        peer,
                        code_root,
                        restore_rels,
                        source_root=snapshot_dir,
                        unlink_paths=unlink_rels,
                        run_cmd=run_cmd,
                    )
                except Exception:
                    peer_restore_ok = False
            if pending_dir.exists():
                shutil.rmtree(pending_dir, ignore_errors=True)
            session["state"] = STATE_IDLE if peer_restore_ok else STATE_DIRTY
            session["pending_changed_files"] = []
            session["pending_created_files"] = []
            session["pending_applied_hashes"] = {}
            session["pending_patch_fingerprint"] = None
            _save_session(session_dir, session)
            code = EXIT_ERROR if peer_restore_ok else EXIT_DIRTY_STATE
            domain = DOMAIN_INFRA_TRANSPORT if peer_restore_ok else DOMAIN_AMBIGUOUS_DEVICE_DIRTY
            return code, _with_failure_domain(
                {
                    "ok": False,
                    "error": f"peer_prepare_failed: {peer_err}",
                    "peer_restore_ok": peer_restore_ok,
                    "state": session["state"],
                    "dirty": session["state"] == STATE_DIRTY,
                },
                domain,
            )

        # Broadcast hot_code across all ranks via /ma/control.
        rpc_payload = {
            "action": "hot_code",
            "modules": [
                {
                    "module": m["module"],
                    "filename": m["filename"],
                    "original_source": m["original_source"],
                    "new_source": m["new_source"],
                }
                for m in ordered_modules
            ],
            "recapture_decode_graph": classification.recapture_decode_graph,
        }

        t_rpc = time.monotonic()
        try:
            resp = _control_post(
                session["control_url"],
                session["control_token"],
                rpc_payload,
                timeout=rpc_timeout,
                transport=transport,
            )
        except Exception as rpc_err:
            rpc_s = round(time.monotonic() - t_rpc, 4)
            session["state"] = STATE_DIRTY
            _save_session(session_dir, session)
            return EXIT_DIRTY_STATE, _with_failure_domain(
                {
                    "ok": False,
                    "error": f"hot_code_rpc_failed: {rpc_err}",
                    "state": STATE_DIRTY,
                    "dirty": True,
                    "rpc_s": rpc_s,
                    "elapsed_s": round(time.monotonic() - t_start, 4),
                },
                DOMAIN_INFRA_TRANSPORT,
            )
        rpc_s = round(time.monotonic() - t_rpc, 4)

        rank_results = resp.get("rank_results") or []
        all_ok = bool(resp.get("ok")) and bool(rank_results) and all(r.get("ok") for r in rank_results)
        if not all_ok:
            # Control-plane coordinated cluster-wide rollback (single worker never self-reverts).
            needs_cold = any(
                isinstance(r, dict) and not r.get("ok") and r.get("error_type") == "ColdRestartRequiredError"
                for r in rank_results
            )
            receipt = _coordinated_revert(
                session_dir=session_dir,
                session=session,
                probe_verdict=None,
                needs_cold_restart=needs_cold,
                run_cmd=run_cmd,
                transport=transport,
                rpc_timeout=rpc_timeout,
            )
            receipt["rollback_ok"] = not receipt["dirty"]
            receipt["ok"] = False
            receipt["apply_rank_results"] = rank_results
            receipt["rpc_s"] = rpc_s
            receipt["elapsed_s"] = round(time.monotonic() - t_start, 4)
            domain = classify_apply_failure_domain(rank_results, receipt)
            receipt = _with_failure_domain(receipt, domain)
            code = EXIT_DIRTY_STATE if receipt["dirty"] else (EXIT_POLICY_BLOCKED if needs_cold else EXIT_ERROR)
            return code, receipt

        # Verify uniform generation across all ranks.
        gens = [r.get("generation") for r in rank_results]
        if len(set(gens)) != 1 or gens[0] is None:
            session["state"] = STATE_DIRTY
            _save_session(session_dir, session)
            return EXIT_DIRTY_STATE, _with_failure_domain(
                {
                    "ok": False,
                    "error": f"inconsistent rank generations after hot_code: {gens}",
                    "state": STATE_DIRTY,
                    "dirty": True,
                    "rpc_s": rpc_s,
                    "elapsed_s": round(time.monotonic() - t_start, 4),
                },
                DOMAIN_AMBIGUOUS_DEVICE_DIRTY,
            )

        new_gen = int(gens[0])
        rebound_symbols: list[str] = []
        for r in rank_results:
            for sym in r.get("rebound_symbols") or []:
                if sym not in rebound_symbols:
                    rebound_symbols.append(sym)
        capture_counts = [r.get("capture_call_counts") or {} for r in rank_results]

        seq = _next_op_seq(session)
        session.update({
            "state": STATE_PENDING_VERIFY,
            "consecutive_restart_failures": 0,
            "pending_generation": new_gen,
            "pending_rebound_symbols": rebound_symbols,
            "pending_touched_backbone_forwards": classification.touched_backbone_forward_symbols,
            "pending_capture_counts": capture_counts,
            "pending_config_updates": {},
            "verified_generation": None,
            "verified_fingerprint": None,
            "stats_frozen_generation": None,
            "stats_frozen_probe": None,
        })
        changed_lines = count_changed_lines(
            [(m["original_source"], m["new_source"]) for m in ordered_modules]
        )
        audit_summary = record_hotswap_audit_event(
            session,
            op="code_apply",
            execution_mode=classification.tier,
            files=changed_rels,
            changed_lines=changed_lines,
        )
        _save_session(session_dir, session)

        receipt_path = session_dir / f"apply-{seq:03d}-gen{new_gen}.json"
        timings = {"rpc_s": rpc_s, **_summarize_worker_timings(rank_results)}
        receipt = {
            "ok": True,
            "session_id": session_id,
            "instance_id": session["instance_id"],
            "op_seq": seq,
            "generation": new_gen,
            "state": STATE_PENDING_VERIFY,
            "tier": classification.tier,
            "execution_mode": classification.tier,
            "cumulative_inplace_restarts": int(session.get("cumulative_inplace_restarts", 0)),
            "audit_summary": audit_summary,
            "audit_warning": audit_summary["audit_warning"],
            "recapture_decode_graph": classification.recapture_decode_graph,
            "triton_jit_recompile": classification.triton_jit_recompile,
            "rebound_symbols": rebound_symbols,
            "touched_backbone_forward_symbols": classification.touched_backbone_forward_symbols,
            "capture_call_counts": capture_counts,
            "rank_results": rank_results,
            "rpc_s": rpc_s,
            "timings": timings,
            "elapsed_s": round(time.monotonic() - t_start, 4),
            "receipt_path": str(receipt_path),
        }
        _write_json_0600(receipt_path, receipt)
        return EXIT_OK, receipt


def _detect_workspace_conflicts(
    code_root: Path,
    applied_hashes: dict[str, str],
) -> list[str]:
    """Return relative paths whose current disk content drifted since ``apply``."""
    conflicts: list[str] = []
    for rel, expected_sha in sorted(applied_hashes.items()):
        target = code_root / rel
        if not target.is_file():
            conflicts.append(rel)
            continue
        try:
            cur_sha = _sha256_bytes(target.read_bytes())
        except OSError:
            conflicts.append(rel)
            continue
        if cur_sha != expected_sha:
            conflicts.append(rel)
    return conflicts


def _coordinated_revert(
    *,
    session_dir: Path,
    session: dict[str, Any],
    probe_verdict: str | None,
    needs_cold_restart: bool,
    run_cmd: Callable[..., Any],
    transport: Callable[..., Any],
    force_overwrite: bool = False,
    rpc_timeout: float = DEFAULT_RPC_TIMEOUT,
    record_audit_revert: bool = False,
) -> dict[str, Any]:
    """Perform coordinated workspace + peer + all-rank RPC revert (§3.3, §4.2.4).

    Before overwriting or deleting any file in ``code_root``, verifies that every
    target file still matches its ``pending_applied_hashes`` from ``apply``. If any
    post-apply edits are detected (and ``force_overwrite=False``), the local worktree
    is preserved untouched and the conflicting paths are reported in ``workspace_conflicts``,
    while remote peers and Worker/Scheduler/APIServer runtime state are still reverted.
    """
    t_start = time.monotonic()
    session["state"] = STATE_REVERTING
    _save_session(session_dir, session)

    code_root = Path(session["code_root"])
    snapshot_dir = session_dir / "base_snapshot"
    pending_dir = session_dir / "pending_snapshot"
    changed_rels = list(session.get("pending_changed_files") or [])
    created_rels = list(session.get("pending_created_files") or [])
    applied_hashes: dict[str, str] = dict(session.get("pending_applied_hashes") or {})

    workspace_conflicts: list[str] = []
    workspace_preserved = False
    if not force_overwrite and applied_hashes:
        workspace_conflicts = _detect_workspace_conflicts(code_root, applied_hashes)

    if workspace_conflicts:
        workspace_preserved = True
        source_restored = False
    else:
        source_restored = _restore_local_workspace(code_root, snapshot_dir, changed_rels, created_rels)

    peer_restore_ok = True
    restore_rels = [r for r in changed_rels if r not in created_rels]
    for peer in session.get("peer_hosts") or []:
        try:
            _sync_files_to_peer(
                session_dir,
                peer,
                code_root,
                restore_rels,
                source_root=snapshot_dir,
                unlink_paths=created_rels,
                run_cmd=run_cmd,
            )
        except Exception:
            peer_restore_ok = False

    t_rpc = time.monotonic()
    try:
        rpc_resp = _control_post(
            session["control_url"],
            session["control_token"],
            {"action": "revert"},
            timeout=rpc_timeout,
            transport=transport,
        )
        rank_results = rpc_resp.get("rank_results") or []
        rpc_overall_ok = bool(rpc_resp.get("ok", True))
    except Exception as exc:
        rpc_resp = {}
        rpc_overall_ok = False
        rank_results = [{"rank": -1, "ok": False, "code_restored": False, "graph_restored": "failed", "error": str(exc)}]
    rpc_s = round(time.monotonic() - t_rpc, 4)

    # When worktree was intentionally preserved due to post-apply user edits,
    # runtime rollback cleanliness is judged independently so healthy NPU state
    # does not get falsely locked DIRTY.
    receipt = build_rollback_receipt(
        probe_verdict=probe_verdict,
        needs_cold_restart=needs_cold_restart,
        rank_results=rank_results,
        source_restored=(True if workspace_preserved else source_restored),
        peer_restore_ok=peer_restore_ok,
    )
    if workspace_preserved:
        receipt["source_restored"] = False
        receipt["workspace_preserved"] = True
        receipt["workspace_conflicts"] = workspace_conflicts
    if not rpc_overall_ok:
        receipt["ok"] = False
        receipt["dirty"] = True
        receipt["session_health"] = "dirty"
        receipt["scheduler_results"] = rpc_resp.get("scheduler_results")

    seq = _next_op_seq(session)
    if receipt["dirty"]:
        session["state"] = STATE_DIRTY
    else:
        if pending_dir.exists():
            shutil.rmtree(pending_dir, ignore_errors=True)
        session["state"] = STATE_IDLE
        session["pending_generation"] = None
        session["pending_changed_files"] = []
        session["pending_created_files"] = []
        session["pending_rebound_symbols"] = []
        session["pending_touched_backbone_forwards"] = []
        session["pending_capture_counts"] = []
        session["pending_config_updates"] = {}
        session["pending_applied_hashes"] = {}
        session["pending_patch_fingerprint"] = None
        session["verified_generation"] = None
        session["verified_fingerprint"] = None
        session["stats_frozen_generation"] = None
        session["stats_frozen_probe"] = None
    session["last_session_health"] = receipt["session_health"]
    if record_audit_revert and not receipt["dirty"]:
        audit_summary = record_hotswap_audit_event(session, op="revert")
    else:
        audit_summary = build_hotswap_audit_summary(session)
    _save_session(session_dir, session)
    receipt_path = session_dir / f"revert-{seq:03d}.json"
    receipt["state"] = session["state"]
    receipt["session_id"] = session["session_id"]
    receipt["op_seq"] = seq
    receipt["audit_summary"] = audit_summary
    receipt["audit_warning"] = audit_summary["audit_warning"]
    receipt["rpc_s"] = rpc_s
    receipt["timings"] = {"rpc_s": rpc_s, **_summarize_worker_timings(rank_results)}
    receipt["elapsed_s"] = round(time.monotonic() - t_start, 4)
    receipt["receipt_path"] = str(receipt_path)
    if rpc_resp.get("scheduler_results") is not None:
        receipt["scheduler_results"] = rpc_resp.get("scheduler_results")
    _write_json_0600(receipt_path, receipt)
    return receipt


def cmd_verify(
    *,
    session_id: str,
    sessions_root: Path = DEFAULT_SESSIONS_ROOT,
    smoke_cmd: list[str] | None = None,
    post_freeze_cmd: list[str] | None = None,
    rpc_timeout: float = DEFAULT_RPC_TIMEOUT,
    run_cmd: Callable[..., Any] = _default_run_cmd,
    transport: Callable[..., Any] = urlopen,
) -> tuple[int, dict[str, Any]]:
    t_start = time.monotonic()
    session_dir = sessions_root / session_id
    with acquire_session_lock(session_dir):
        session = _load_session(session_dir)
        _require_not_dirty(session)
        if session.get("state") != STATE_PENDING_VERIFY:
            raise HotswapClientError(
                f"Cannot verify in state={session.get('state')}; expected PENDING_VERIFY."
            )

        def _clear_verified() -> None:
            session["verified_generation"] = None
            session["verified_fingerprint"] = None
            _save_session(session_dir, session)

        # Persist-clear any prior verified stamp at verify entry so exceptions or
        # timeouts during a repeated verify can never leave a stale pass mark.
        _clear_verified()

        smoke_output: dict[str, Any] | None = None
        smoke_s: float | None = None
        if smoke_cmd:
            t_smoke = time.monotonic()
            res = run_cmd(smoke_cmd, check=False)
            smoke_s = round(time.monotonic() - t_smoke, 4)
            smoke_output = {
                "returncode": getattr(res, "returncode", 0),
                "stdout": getattr(res, "stdout", ""),
                "stderr": getattr(res, "stderr", ""),
                "elapsed_s": smoke_s,
            }
            if smoke_output["returncode"] != 0:
                _clear_verified()
                return EXIT_ERROR, _with_failure_domain(
                    {
                        "ok": False,
                        "error": "smoke_validation_failed",
                        "smoke": smoke_output,
                        "smoke_s": smoke_s,
                        "elapsed_s": round(time.monotonic() - t_start, 4),
                        "state": session["state"],
                    },
                    DOMAIN_PATCH_CODE,
                )

        pending_cfg = session.get("pending_config_updates") or {}
        has_pending_cfg = any(
            bool(pending_cfg.get(scope)) for scope in ("worker", "scheduler", "api_server")
        )
        pending_rebound = session.get("pending_rebound_symbols") or []

        config_readback_summary: dict[str, Any] | None = None
        if has_pending_cfg:
            worker_keys = list((pending_cfg.get("worker") or {}).keys())
            cfg_resp = _control_post(
                session["control_url"],
                session["control_token"],
                {"action": "get_config", "worker_keys": worker_keys or None},
                timeout=rpc_timeout,
                transport=transport,
            )
            cfg_ok, mismatches, config_readback_summary = _verify_config_readback(pending_cfg, cfg_resp)
            if not cfg_ok:
                _clear_verified()
                return EXIT_UNVERIFIED_NOT_HIT, _with_failure_domain(
                    {
                        "ok": False,
                        "blocked": True,
                        "error": "config_readback_mismatch",
                        "mismatches": mismatches,
                        "config_readback": config_readback_summary,
                        "smoke_s": smoke_s,
                        "elapsed_s": round(time.monotonic() - t_start, 4),
                        "state": session["state"],
                    },
                    DOMAIN_HOTSWAP_BOUNDARY,
                )

        already_frozen = (
            session.get("pending_generation") is not None
            and session.get("stats_frozen_generation") == session.get("pending_generation")
            and isinstance(session.get("stats_frozen_probe"), dict)
        )

        if has_pending_cfg and not pending_rebound:
            probe: dict[str, Any] = {
                "verdict": "config_verified",
                "config_verified": True,
                "config_readback": config_readback_summary,
            }
        elif already_frozen:
            probe = dict(session["stats_frozen_probe"])
        else:
            stats_resp = _control_post(
                session["control_url"],
                session["control_token"],
                {"action": "get_stats"},
                timeout=rpc_timeout,
                transport=transport,
            )
            rank_stats = [
                (r.get("call_counts") or r.get("stats") or {})
                for r in (stats_resp.get("rank_results") or [])
            ]

            probe = evaluate_two_phase_probe(
                mode_info=session.get("runtime_mode_info") or {"execution_mode": session.get("execution_mode", "eager")},
                rebound_symbols=pending_rebound,
                touched_backbone_forward_symbols=session.get("pending_touched_backbone_forwards") or [],
                rank_capture_counts=session.get("pending_capture_counts") or [],
                rank_verify_counts=rank_stats,
            )

        # Case 1 (T-03): FX-inlined bypass -> coordinated cluster revert, exit 42.
        if probe["verdict"] == "fx_inlined_bypass":
            receipt = _coordinated_revert(
                session_dir=session_dir,
                session=session,
                probe_verdict="fx_inlined_bypass",
                needs_cold_restart=True,
                run_cmd=run_cmd,
                transport=transport,
                rpc_timeout=rpc_timeout,
            )
            receipt["probe"] = probe
            receipt["elapsed_s"] = round(time.monotonic() - t_start, 4)
            domain = DOMAIN_AMBIGUOUS_DEVICE_DIRTY if receipt["dirty"] else DOMAIN_HOTSWAP_BOUNDARY
            return EXIT_FX_INLINED_BYPASS, _with_failure_domain(receipt, domain)

        # Case 2: Unverified not hit -> block acceptance without destructive rollback, exit 46.
        if probe["verdict"] == "unverified_not_hit":
            _clear_verified()
            return EXIT_UNVERIFIED_NOT_HIT, _with_failure_domain(
                {
                    "ok": False,
                    "blocked": True,
                    "probe_verdict": "unverified_not_hit",
                    "probe": probe,
                    "state": session["state"],
                    "smoke_s": smoke_s,
                    "elapsed_s": round(time.monotonic() - t_start, 4),
                    "hint": "Add smoke/validation requests exercising the modified code path before retrying verify.",
                },
                DOMAIN_HOTSWAP_BOUNDARY,
            )

        # Case 3: Verified hit -> MUST call freeze_stats (T-15) before any perf measurement.
        if not already_frozen:
            freeze_resp = _control_post(
                session["control_url"],
                session["control_token"],
                {"action": "freeze_stats"},
                timeout=rpc_timeout,
                transport=transport,
            )
            if not freeze_resp.get("ok"):
                _clear_verified()
                return EXIT_ERROR, _with_failure_domain(
                    {
                        "ok": False,
                        "error": "freeze_stats_failed",
                        "freeze_resp": freeze_resp,
                        "probe": probe,
                        "elapsed_s": round(time.monotonic() - t_start, 4),
                    },
                    DOMAIN_INFRA_TRANSPORT,
                )
            session["stats_frozen_generation"] = session.get("pending_generation")
            session["stats_frozen_probe"] = probe
            _save_session(session_dir, session)

        bench_output: dict[str, Any] | None = None
        bench_s: float | None = None
        if post_freeze_cmd:
            t_bench = time.monotonic()
            res = run_cmd(post_freeze_cmd, check=False)
            bench_s = round(time.monotonic() - t_bench, 4)
            bench_output = {
                "returncode": getattr(res, "returncode", 0),
                "stdout": getattr(res, "stdout", ""),
                "stderr": getattr(res, "stderr", ""),
                "elapsed_s": bench_s,
            }
            if bench_output["returncode"] != 0:
                _clear_verified()
                return EXIT_ERROR, _with_failure_domain(
                    {
                        "ok": False,
                        "error": "post_freeze_benchmark_failed",
                        "probe": probe,
                        "benchmark": bench_output,
                        "smoke_s": smoke_s,
                        "bench_s": bench_s,
                        "elapsed_s": round(time.monotonic() - t_start, 4),
                    },
                    DOMAIN_PATCH_CODE,
                )

        seq = _next_op_seq(session)
        gen = session.get("pending_generation")
        session["verified_generation"] = gen
        session["verified_fingerprint"] = session.get("pending_patch_fingerprint")
        _save_session(session_dir, session)

        applied_hashes_v: dict[str, str] = dict(session.get("pending_applied_hashes") or {})
        code_root_v = Path(session["code_root"])
        drift_v = _detect_workspace_conflicts(code_root_v, applied_hashes_v) if applied_hashes_v else []
        mode_info_v = session.get("runtime_mode_info") or {}
        attestation_v = build_archival_attestation(
            execution_mode=str(mode_info_v.get("execution_mode") or session.get("execution_mode") or "eager"),
            enable_torch_compile=bool(mode_info_v.get("enable_torch_compile", False)),
            session_health="clean",
            stats_frozen=True,
            config_only_apply=bool(has_pending_cfg and not pending_rebound and not applied_hashes_v),
            workspace_drift_files=drift_v,
            code_files_sha256=applied_hashes_v,
            rank_count=int(session.get("rank_count") or len(session.get("pending_capture_counts") or []) or 0),
            generation_consensus=True,
        )

        receipt_path = session_dir / f"verify-{seq:03d}-gen{gen}.json"
        receipt = {
            "ok": True,
            "session_id": session_id,
            "instance_id": session["instance_id"],
            "op_seq": seq,
            "generation": gen,
            "probe_verdict": probe["verdict"],
            "probe": probe,
            "config_readback": config_readback_summary,
            "stats_frozen": True,
            "verified": True,
            "archivable_milestone_eligible": attestation_v["eligible"],
            "archival_attestation": attestation_v,
            "smoke": smoke_output,
            "benchmark": bench_output,
            "smoke_s": smoke_s,
            "bench_s": bench_s,
            "elapsed_s": round(time.monotonic() - t_start, 4),
            "receipt_path": str(receipt_path),
            "state": session["state"],
        }
        _write_json_0600(receipt_path, receipt)
        return EXIT_OK, receipt


def cmd_revert(
    *,
    session_id: str,
    sessions_root: Path = DEFAULT_SESSIONS_ROOT,
    force: bool = False,
    rpc_timeout: float = DEFAULT_RPC_TIMEOUT,
    run_cmd: Callable[..., Any] = _default_run_cmd,
    transport: Callable[..., Any] = urlopen,
) -> tuple[int, dict[str, Any]]:
    session_dir = sessions_root / session_id
    with acquire_session_lock(session_dir):
        session = _load_session(session_dir)
        _require_not_dirty(session)
        receipt = _coordinated_revert(
            session_dir=session_dir,
            session=session,
            probe_verdict=None,
            needs_cold_restart=False,
            run_cmd=run_cmd,
            transport=transport,
            force_overwrite=force,
            rpc_timeout=rpc_timeout,
            record_audit_revert=True,
        )
        if receipt["dirty"]:
            receipt = _with_failure_domain(receipt, DOMAIN_AMBIGUOUS_DEVICE_DIRTY)
        return (EXIT_DIRTY_STATE if receipt["dirty"] else EXIT_OK), receipt


def cmd_commit(
    *,
    session_id: str,
    sessions_root: Path = DEFAULT_SESSIONS_ROOT,
    rpc_timeout: float = DEFAULT_RPC_TIMEOUT,
    transport: Callable[..., Any] = urlopen,
) -> tuple[int, dict[str, Any]]:
    t_start = time.monotonic()
    session_dir = sessions_root / session_id
    with acquire_session_lock(session_dir):
        session = _load_session(session_dir)
        _require_not_dirty(session)
        if session.get("state") != STATE_PENDING_VERIFY:
            raise HotswapClientError(
                f"Cannot commit in state={session.get('state')}; expected PENDING_VERIFY."
            )

        expected_gen = session.get("pending_generation")
        expected_inst = session.get("instance_id")
        expected_fp = session.get("pending_patch_fingerprint")

        # Mandatory verification gate: refuse commit unless verify succeeded for this exact patch & generation.
        if (
            expected_gen is None
            or session.get("verified_generation") != expected_gen
            or (expected_fp is not None and session.get("verified_fingerprint") != expected_fp)
        ):
            raise HotswapClientError(
                f"Cannot commit generation={expected_gen}: `verify` has not passed for the current pending patch.",
                exit_code=EXIT_POLICY_BLOCKED,
                payload={
                    "ok": False,
                    "error": "commit_requires_verified_patch",
                    "pending_generation": expected_gen,
                    "verified_generation": session.get("verified_generation"),
                    "state": session.get("state"),
                },
                failure_domain=DOMAIN_HOTSWAP_BOUNDARY,
            )

        session["state"] = STATE_COMMITTING
        _save_session(session_dir, session)

        # Mandatory cross-rank generation & instance_id consistency check before commit (§3.3).
        t_rpc = time.monotonic()
        try:
            ping_resp = _control_post(
                session["control_url"],
                session["control_token"],
                {"action": "ping"},
                timeout=rpc_timeout,
                transport=transport,
            )
            rank_pings = ping_resp.get("rank_results") or []
            if not ping_resp.get("ok") or not rank_pings:
                raise HotswapClientError("ma_ping failed before commit")
            for rp in rank_pings:
                if rp.get("generation") != expected_gen or (
                    rp.get("instance_id") and rp.get("instance_id") != expected_inst
                ):
                    raise HotswapClientError(
                        f"Rank {rp.get('rank')} mismatch before commit: "
                        f"gen={rp.get('generation')} (expected {expected_gen}), "
                        f"instance_id={rp.get('instance_id')} (expected {expected_inst})"
                    )

            commit_resp = _control_post(
                session["control_url"],
                session["control_token"],
                {"action": "commit"},
                timeout=rpc_timeout,
                transport=transport,
            )
            if not commit_resp.get("ok"):
                raise HotswapClientError(f"ma_commit failed: {commit_resp}")
        except Exception as exc:
            rpc_s = round(time.monotonic() - t_rpc, 4)
            session["state"] = STATE_DIRTY
            _save_session(session_dir, session)
            return EXIT_DIRTY_STATE, _with_failure_domain(
                {
                    "ok": False,
                    "error": str(exc),
                    "state": STATE_DIRTY,
                    "dirty": True,
                    "rpc_s": rpc_s,
                    "elapsed_s": round(time.monotonic() - t_start, 4),
                },
                DOMAIN_AMBIGUOUS_DEVICE_DIRTY,
            )
        rpc_s = round(time.monotonic() - t_rpc, 4)

        # Advance base_snapshot strictly by the exact applied files (never swallowing post-apply edits).
        code_root = Path(session["code_root"])
        snapshot_dir = session_dir / "base_snapshot"
        pending_dir = session_dir / "pending_snapshot"
        applied_hashes: dict[str, str] = dict(session.get("pending_applied_hashes") or {})
        workspace_drift = _detect_workspace_conflicts(code_root, applied_hashes) if applied_hashes else []

        if applied_hashes:
            cur_manifest, cur_non_py = _load_base_manifests(session_dir, session)
            updated_manifest = _advance_base_snapshot_from_pending(
                snapshot_dir=snapshot_dir,
                pending_dir=pending_dir,
                base_manifest=cur_manifest,
                pending_applied_hashes=applied_hashes,
            )
            manifest_path = _save_base_manifest(session_dir, updated_manifest, cur_non_py)
            session.pop("base_manifest", None)
            session.pop("base_non_py_manifest", None)
            session["base_manifest_path"] = str(manifest_path)
            session["base_manifest_count"] = len(updated_manifest)
        elif pending_dir.exists():
            shutil.rmtree(pending_dir, ignore_errors=True)

        pending_cfg_c = session.get("pending_config_updates") or {}
        has_pending_cfg_c = any(
            bool(pending_cfg_c.get(scope)) for scope in ("worker", "scheduler", "api_server")
        )
        pending_rebound_c = session.get("pending_rebound_symbols") or []
        stats_frozen_c = session.get("stats_frozen_generation") == expected_gen
        mode_info_c = session.get("runtime_mode_info") or {}
        attestation_c = build_archival_attestation(
            execution_mode=str(mode_info_c.get("execution_mode") or session.get("execution_mode") or "eager"),
            enable_torch_compile=bool(mode_info_c.get("enable_torch_compile", False)),
            session_health="clean",
            stats_frozen=stats_frozen_c,
            config_only_apply=bool(has_pending_cfg_c and not pending_rebound_c and not applied_hashes),
            workspace_drift_files=workspace_drift,
            code_files_sha256=applied_hashes,
            rank_count=len(rank_pings),
            generation_consensus=True,
        )

        if rank_pings and isinstance(session.get("runtime_mode_info"), dict):
            if rank_pings[0].get("cudagraph_mode") is not None:
                session["runtime_mode_info"]["cudagraph_mode"] = rank_pings[0].get("cudagraph_mode")
        seq = _next_op_seq(session)
        session["generation"] = expected_gen
        session["pending_generation"] = None
        session["pending_changed_files"] = []
        session["pending_created_files"] = []
        session["pending_rebound_symbols"] = []
        session["pending_touched_backbone_forwards"] = []
        session["pending_capture_counts"] = []
        session["pending_config_updates"] = {}
        session["pending_applied_hashes"] = {}
        session["pending_patch_fingerprint"] = None
        session["verified_generation"] = None
        session["verified_fingerprint"] = None
        session["stats_frozen_generation"] = None
        session["stats_frozen_probe"] = None
        session["state"] = STATE_IDLE
        audit_summary = record_hotswap_audit_event(session, op="commit")
        _save_session(session_dir, session)

        receipt_path = session_dir / f"commit-{seq:03d}-gen{expected_gen}.json"
        receipt = {
            "ok": True,
            "session_id": session_id,
            "instance_id": expected_inst,
            "op_seq": seq,
            "generation": expected_gen,
            "workspace_drift_files": workspace_drift,
            "audit_summary": audit_summary,
            "audit_warning": audit_summary["audit_warning"],
            "archivable_milestone_eligible": attestation_c["eligible"],
            "archival_attestation": attestation_c,
            "rpc_s": rpc_s,
            "elapsed_s": round(time.monotonic() - t_start, 4),
            "receipt_path": str(receipt_path),
            "state": STATE_IDLE,
        }
        _write_json_0600(receipt_path, receipt)
        return EXIT_OK, receipt


def _run_iter_shell_step(
    cmd: list[str],
    *,
    run_cmd: Callable[..., Any],
) -> tuple[bool, dict[str, Any]]:
    t0 = time.monotonic()
    res = run_cmd(cmd, check=False)
    elapsed = round(time.monotonic() - t0, 4)
    rc = int(getattr(res, "returncode", 0))
    return rc == 0, {
        "returncode": rc,
        "stdout": getattr(res, "stdout", ""),
        "stderr": getattr(res, "stderr", ""),
        "elapsed_s": elapsed,
    }


def cmd_iter(
    *,
    session_id: str,
    sessions_root: Path = DEFAULT_SESSIONS_ROOT,
    smoke_cmd: list[str] | None = None,
    post_freeze_cmd: list[str] | None = None,
    allow_cold: bool = False,
    auto: bool | None = None,
    restart_hook: str | None = None,
    ready_timeout: int = 300,
    rpc_timeout: float = DEFAULT_RPC_TIMEOUT,
    commit_on_pass: bool = True,
    revert_on_fail: bool = True,
    run_cmd: Callable[..., Any] = _default_run_cmd,
    transport: Callable[..., Any] = urlopen,
    run_hook: Callable[..., Any] | None = None,
) -> tuple[int, dict[str, Any]]:
    """One-shot transactional hot-iteration: apply (--auto) -> verify -> commit (or revert on fail)."""
    t_start = time.monotonic()
    rc_ap, out_ap = cmd_apply(
        session_id=session_id,
        sessions_root=sessions_root,
        allow_cold=allow_cold,
        auto=auto,
        restart_hook=restart_hook,
        ready_timeout=ready_timeout,
        rpc_timeout=rpc_timeout,
        run_cmd=run_cmd,
        transport=transport,
        run_hook=run_hook,
    )
    if rc_ap != EXIT_OK:
        return rc_ap, {
            "ok": False,
            "action": "iter",
            "session_id": session_id,
            "stage": "apply",
            "committed": False,
            "reverted": False,
            "execution_mode": out_ap.get("execution_mode"),
            "audit_summary": out_ap.get("audit_summary"),
            "audit_warning": out_ap.get("audit_warning"),
            "apply": out_ap,
            "elapsed_s": round(time.monotonic() - t_start, 4),
        }

    if out_ap.get("no_op"):
        return EXIT_OK, {
            "ok": True,
            "action": "iter",
            "session_id": session_id,
            "stage": "noop",
            "no_op": True,
            "committed": False,
            "reverted": False,
            "execution_mode": "noop",
            "audit_summary": out_ap.get("audit_summary"),
            "audit_warning": out_ap.get("audit_warning"),
            "apply": out_ap,
            "elapsed_s": round(time.monotonic() - t_start, 4),
        }

    if out_ap.get("restarted_in_place"):
        smoke_out: dict[str, Any] | None = None
        bench_out: dict[str, Any] | None = None
        if smoke_cmd:
            smoke_ok, smoke_out = _run_iter_shell_step(smoke_cmd, run_cmd=run_cmd)
            if not smoke_ok:
                return EXIT_ERROR, _with_failure_domain(
                    {
                        "ok": False,
                        "action": "iter",
                        "session_id": session_id,
                        "stage": "smoke",
                        "committed": True,
                        "reverted": False,
                        "execution_mode": "cold_restart_inplace",
                        "audit_summary": out_ap.get("audit_summary"),
                        "audit_warning": out_ap.get("audit_warning"),
                        "apply": out_ap,
                        "smoke": smoke_out,
                        "elapsed_s": round(time.monotonic() - t_start, 4),
                    },
                    DOMAIN_PATCH_CODE,
                )
        if post_freeze_cmd:
            bench_ok, bench_out = _run_iter_shell_step(post_freeze_cmd, run_cmd=run_cmd)
            if not bench_ok:
                return EXIT_ERROR, _with_failure_domain(
                    {
                        "ok": False,
                        "action": "iter",
                        "session_id": session_id,
                        "stage": "benchmark",
                        "committed": True,
                        "reverted": False,
                        "execution_mode": "cold_restart_inplace",
                        "audit_summary": out_ap.get("audit_summary"),
                        "audit_warning": out_ap.get("audit_warning"),
                        "apply": out_ap,
                        "smoke": smoke_out,
                        "benchmark": bench_out,
                        "elapsed_s": round(time.monotonic() - t_start, 4),
                    },
                    DOMAIN_PATCH_CODE,
                )
        return EXIT_OK, {
            "ok": True,
            "action": "iter",
            "session_id": session_id,
            "stage": "inplace_restart",
            "committed": True,
            "reverted": False,
            "execution_mode": "cold_restart_inplace",
            "audit_summary": out_ap.get("audit_summary"),
            "audit_warning": out_ap.get("audit_warning"),
            "apply": out_ap,
            "smoke": smoke_out,
            "benchmark": bench_out,
            "elapsed_s": round(time.monotonic() - t_start, 4),
        }

    rc_ver, out_ver = cmd_verify(
        session_id=session_id,
        sessions_root=sessions_root,
        smoke_cmd=smoke_cmd,
        post_freeze_cmd=post_freeze_cmd,
        rpc_timeout=rpc_timeout,
        run_cmd=run_cmd,
        transport=transport,
    )
    if rc_ver != EXIT_OK:
        out_rev: dict[str, Any] | None = None
        reverted = False
        if revert_on_fail and out_ver.get("state") == STATE_PENDING_VERIFY:
            rc_rev, out_rev = cmd_revert(
                session_id=session_id,
                sessions_root=sessions_root,
                rpc_timeout=rpc_timeout,
                run_cmd=run_cmd,
                transport=transport,
            )
            reverted = rc_rev == EXIT_OK
        latest_audit = (out_rev or {}).get("audit_summary") or out_ap.get("audit_summary")
        latest_warn = (
            out_rev.get("audit_warning")
            if isinstance(out_rev, dict) and "audit_warning" in out_rev
            else out_ap.get("audit_warning")
        )
        return rc_ver, {
            "ok": False,
            "action": "iter",
            "session_id": session_id,
            "stage": "verify",
            "committed": False,
            "reverted": reverted,
            "execution_mode": out_ap.get("execution_mode"),
            "audit_summary": latest_audit,
            "audit_warning": latest_warn,
            "apply": out_ap,
            "verify": out_ver,
            "revert": out_rev,
            "elapsed_s": round(time.monotonic() - t_start, 4),
        }

    if not commit_on_pass:
        return EXIT_OK, {
            "ok": True,
            "action": "iter",
            "session_id": session_id,
            "stage": "verify",
            "committed": False,
            "reverted": False,
            "execution_mode": out_ap.get("execution_mode"),
            "audit_summary": out_ap.get("audit_summary"),
            "audit_warning": out_ap.get("audit_warning"),
            "apply": out_ap,
            "verify": out_ver,
            "elapsed_s": round(time.monotonic() - t_start, 4),
        }

    rc_com, out_com = cmd_commit(
        session_id=session_id,
        sessions_root=sessions_root,
        rpc_timeout=rpc_timeout,
        transport=transport,
    )
    return rc_com, {
        "ok": rc_com == EXIT_OK,
        "action": "iter",
        "session_id": session_id,
        "stage": "commit",
        "committed": rc_com == EXIT_OK,
        "reverted": False,
        "execution_mode": out_ap.get("execution_mode"),
        "audit_summary": out_com.get("audit_summary") or out_ap.get("audit_summary"),
        "audit_warning": (
            out_com.get("audit_warning")
            if "audit_warning" in out_com
            else out_ap.get("audit_warning")
        ),
        "apply": out_ap,
        "verify": out_ver,
        "commit": out_com,
        "elapsed_s": round(time.monotonic() - t_start, 4),
    }


def cmd_stop(
    *,
    session_id: str,
    sessions_root: Path = DEFAULT_SESSIONS_ROOT,
    run_cmd: Callable[..., Any] = _default_run_cmd,
) -> tuple[int, dict[str, Any]]:
    t_start = time.monotonic()
    session_dir = sessions_root / session_id
    with acquire_session_lock(session_dir):
        session = _load_session(session_dir)
        sched_receipt = stop_local_session(session)

        peer_results: list[dict[str, Any]] = []
        for peer in session.get("peer_hosts") or []:
            peer_results.append(
                _cleanup_peer_host(session_dir, peer, session["instance_id"], run_cmd=run_cmd)
            )

        seq = _next_op_seq(session)
        session["state"] = STATE_STOPPED
        session["stopped_at"] = time.time()
        _save_session(session_dir, session)

        receipt_path = session_dir / f"stop-{seq:03d}.json"
        receipt = {
            "ok": all(p["ok"] for p in peer_results),
            "session_id": session_id,
            "instance_id": session["instance_id"],
            "op_seq": seq,
            "state": STATE_STOPPED,
            "scheduler_receipt": sched_receipt,
            "peer_cleanup": peer_results,
            "elapsed_s": round(time.monotonic() - t_start, 4),
            "receipt_path": str(receipt_path),
        }
        if not receipt["ok"]:
            receipt = _with_failure_domain(receipt, DOMAIN_INFRA_TRANSPORT)
        _write_json_0600(receipt_path, receipt)
        _write_json_0600(session_dir / "stop-receipt.json", receipt)
        return (EXIT_OK if receipt["ok"] else EXIT_ERROR), receipt


def _build_parser() -> argparse.ArgumentParser:
    eng = get_adapter()
    set_active_adapter(eng)
    parser = argparse.ArgumentParser(
        prog="sglang.srt.hotswap",
        description=f"{eng.engine_name} HotSwap CLI (/ma/control v1)",
    )
    parser.add_argument("--sessions-root", type=Path, default=_resolve_default_sessions_root())
    parser.add_argument(
        "--receipt-out",
        type=Path,
        default=None,
        help="Optional path to write a sanitized (<50KB) receipt JSON with canonical apply_mode",
    )

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--sessions-root", type=Path, default=argparse.SUPPRESS)
    common.add_argument("--receipt-out", type=Path, default=argparse.SUPPRESS)

    sub = parser.add_subparsers(dest="subcommand", required=True)

    p_serve = sub.add_parser("serve", parents=[common])
    p_serve.add_argument("--session", required=True)
    p_serve.add_argument("--code-root", type=Path, default=Path.cwd())
    p_serve.add_argument("--model", required=True)
    p_serve.add_argument("--port", type=int, default=None)
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--npus", type=int, default=1)
    p_serve.add_argument("--lease-seconds", type=int, default=None)
    p_serve.add_argument("--policy-mode", choices=["fast_iter", "onboarding"], default=None)
    p_serve.add_argument("--peer-host", action="append", default=[])
    p_serve.add_argument("--cache-isolation-sha", default=None)
    p_serve.add_argument("--ascend-cache-dir", type=Path, default=None)
    p_serve.add_argument("--ready-timeout", type=int, default=300)
    p_serve.add_argument("--restart-hook", default=None)
    p_serve.add_argument("--restart-timeout", type=int, default=DEFAULT_RESTART_TIMEOUT)
    p_serve.add_argument("--max-consecutive-restarts", type=int, default=DEFAULT_MAX_CONSECUTIVE_RESTARTS)
    p_serve.add_argument("--readonly-root", dest="readonly_roots", action="append", type=Path, default=[])
    p_serve.add_argument("--extra-engine-arg", "--extra-arg", dest="extra_engine_args", action="append", default=[])
    p_serve.add_argument("--env", dest="extra_env", action="append", default=[])

    p_att = sub.add_parser("attach", parents=[common])
    p_att.add_argument("--session", default=None)
    p_att.add_argument("--control-url", default=None)
    p_att.add_argument("--control-token", default=None)
    p_att.add_argument("--code-root", type=Path, default=None)
    p_att.add_argument("--policy-mode", choices=["fast_iter", "onboarding"], default=None)
    p_att.add_argument("--ready-timeout", type=int, default=300)
    p_att.add_argument("--restart-hook", default=None)
    p_att.add_argument("--restart-timeout", type=int, default=None)
    p_att.add_argument("--max-consecutive-restarts", type=int, default=None)
    p_att.add_argument("--readonly-root", dest="readonly_roots", action="append", type=Path, default=None)
    p_att.add_argument("--ascend-cache-dir", type=Path, default=None)

    p_cls = sub.add_parser("classify", parents=[common])
    p_cls.add_argument("--session", default=None)
    p_cls.add_argument("--policy-mode", choices=["fast_iter", "onboarding"], default=None)
    p_cls.add_argument("--allow-cold", action="store_true")

    p_app = sub.add_parser("apply", parents=[common])
    p_app.add_argument("--session", default=None)
    p_app.add_argument("--allow-cold", action="store_true")
    p_app.add_argument("--auto", dest="auto", action="store_true", default=None)
    p_app.add_argument("--no-auto", dest="auto", action="store_false")
    p_app.add_argument("--restart-hook", default=None)
    p_app.add_argument("--ready-timeout", type=int, default=None)
    p_app.add_argument("--rpc-timeout", type=float, default=DEFAULT_RPC_TIMEOUT)

    p_iter = sub.add_parser("iter", parents=[common])
    p_iter.add_argument("--session", default=None)
    p_iter.add_argument("--smoke-cmd", default=None)
    p_iter.add_argument("--post-freeze-cmd", default=None)
    p_iter.add_argument("--allow-cold", action="store_true")
    p_iter.add_argument("--auto", dest="auto", action="store_true", default=None)
    p_iter.add_argument("--no-auto", dest="auto", action="store_false")
    p_iter.add_argument("--restart-hook", default=None)
    p_iter.add_argument("--ready-timeout", type=int, default=None)
    p_iter.add_argument("--rpc-timeout", type=float, default=DEFAULT_RPC_TIMEOUT)
    p_iter.add_argument("--commit-on-pass", action="store_true")
    p_iter.add_argument("--no-revert-on-fail", dest="revert_on_fail", action="store_false", default=True)

    p_cc = sub.add_parser("config-classify", parents=[common])
    p_cc.add_argument("--session", default=None)
    p_cc.add_argument("--set", dest="set_items", action="append", default=[])
    p_cc.add_argument("--config-patch", type=Path, default=None)

    p_ca = sub.add_parser("config-apply", parents=[common])
    p_ca.add_argument("--session", default=None)
    p_ca.add_argument("--set", dest="set_items", action="append", default=[])
    p_ca.add_argument("--config-patch", type=Path, default=None)
    p_ca.add_argument("--rpc-timeout", type=float, default=DEFAULT_RPC_TIMEOUT)

    p_ver = sub.add_parser("verify", parents=[common])
    p_ver.add_argument("--session", default=None)
    p_ver.add_argument("--smoke-cmd", default=None)
    p_ver.add_argument("--post-freeze-cmd", default=None)
    p_ver.add_argument("--rpc-timeout", type=float, default=DEFAULT_RPC_TIMEOUT)

    p_rev = sub.add_parser("revert", parents=[common])
    p_rev.add_argument("--session", default=None)
    p_rev.add_argument("--force", action="store_true")
    p_rev.add_argument("--rpc-timeout", type=float, default=DEFAULT_RPC_TIMEOUT)

    p_com = sub.add_parser("commit", parents=[common])
    p_com.add_argument("--session", default=None)
    p_com.add_argument("--rpc-timeout", type=float, default=DEFAULT_RPC_TIMEOUT)

    p_stop = sub.add_parser("stop", parents=[common])
    p_stop.add_argument("--session", default=None)

    p_pda = sub.add_parser("pd-attach", parents=[common])
    p_pda.add_argument("--session", required=True)
    p_pda.add_argument("--prefill-url", required=True)
    p_pda.add_argument("--prefill-token", required=True)
    p_pda.add_argument("--decode-url", required=True)
    p_pda.add_argument("--decode-token", required=True)
    p_pda.add_argument("--code-root", dest="code_roots", action="append", type=Path, required=True)
    p_pda.add_argument("--proxy-url", default="")
    p_pda.add_argument("--decode-host", default="")
    p_pda.add_argument("--ssh-cmd", default="ssh")
    p_pda.add_argument("--policy-mode", choices=["fast_iter", "onboarding"], default="fast_iter")
    p_pda.add_argument("--restart-hook", default="")
    p_pda.add_argument("--restart-timeout", type=int, default=DEFAULT_RESTART_TIMEOUT)
    p_pda.add_argument("--max-consecutive-restarts", type=int, default=DEFAULT_MAX_CONSECUTIVE_RESTARTS)
    p_pda.add_argument("--readonly-root", dest="readonly_roots", action="append", type=Path, default=[])
    p_pda.add_argument("--ascend-cache-dir", type=Path, default=None)
    p_pda.add_argument("--rpc-timeout", type=float, default=DEFAULT_RPC_TIMEOUT)

    p_pds = sub.add_parser("pd-status", parents=[common])
    p_pds.add_argument("--session", default=None)
    p_pds.add_argument("--rpc-timeout", type=float, default=DEFAULT_RPC_TIMEOUT)

    p_pdap = sub.add_parser("pd-apply", parents=[common])
    p_pdap.add_argument("--session", default=None)
    p_pdap.add_argument("--target", choices=["auto", "prefill", "decode", "both"], default="auto")
    p_pdap.add_argument("--allow-cold", action="store_true")
    p_pdap.add_argument("--auto", dest="auto", action="store_true", default=None)
    p_pdap.add_argument("--no-auto", dest="auto", action="store_false")
    p_pdap.add_argument("--restart-hook", default=None)
    p_pdap.add_argument("--ready-timeout", type=int, default=None)
    p_pdap.add_argument("--no-flush-cache", dest="flush_cache", action="store_false", default=True)
    p_pdap.add_argument("--rpc-timeout", type=float, default=DEFAULT_RPC_TIMEOUT)

    p_pdit = sub.add_parser("pd-iter", parents=[common])
    p_pdit.add_argument("--session", default=None)
    p_pdit.add_argument("--target", choices=["auto", "prefill", "decode", "both"], default="auto")
    p_pdit.add_argument("--smoke-cmd", default=None)
    p_pdit.add_argument("--bench-cmd", default=None)
    p_pdit.add_argument("--allow-cold", action="store_true")
    p_pdit.add_argument("--auto", dest="auto", action="store_true", default=None)
    p_pdit.add_argument("--no-auto", dest="auto", action="store_false")
    p_pdit.add_argument("--restart-hook", default=None)
    p_pdit.add_argument("--ready-timeout", type=int, default=None)
    p_pdit.add_argument("--no-flush-cache", dest="flush_cache", action="store_false", default=True)
    p_pdit.add_argument("--rpc-timeout", type=float, default=DEFAULT_RPC_TIMEOUT)
    p_pdit.add_argument("--commit-on-pass", action="store_true")
    p_pdit.add_argument("--no-revert-on-fail", dest="revert_on_fail", action="store_false", default=True)

    p_pdca = sub.add_parser("pd-config-apply", parents=[common])
    p_pdca.add_argument("--session", default=None)
    p_pdca.add_argument("--prefill-set", action="append", default=[])
    p_pdca.add_argument("--decode-set", action="append", default=[])
    p_pdca.add_argument("--rpc-timeout", type=float, default=DEFAULT_RPC_TIMEOUT)

    p_pdrev = sub.add_parser("pd-revert", parents=[common])
    p_pdrev.add_argument("--session", default=None)
    p_pdrev.add_argument("--target", choices=["both", "prefill", "decode"], default="both")
    p_pdrev.add_argument("--rpc-timeout", type=float, default=DEFAULT_RPC_TIMEOUT)

    p_pdcom = sub.add_parser("pd-commit", parents=[common])
    p_pdcom.add_argument("--session", default=None)
    p_pdcom.add_argument("--target", choices=["both", "prefill", "decode"], default="both")
    p_pdcom.add_argument("--rpc-timeout", type=float, default=DEFAULT_RPC_TIMEOUT)
    return parser


def main(argv: list[str] | None = None) -> int:
    eng = get_adapter()
    set_active_adapter(eng)
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        if args.subcommand == "serve":
            out = cmd_serve(
                session_id=args.session,
                code_root=args.code_root,
                model_path=args.model,
                sessions_root=args.sessions_root,
                port=args.port,
                host=args.host,
                npus=args.npus,
                lease_seconds=args.lease_seconds,
                policy_mode=args.policy_mode,
                peer_hosts=args.peer_host,
                extra_engine_args=args.extra_engine_args,
                extra_env=args.extra_env,
                cache_isolation_sha=args.cache_isolation_sha,
                ascend_cache_dir=args.ascend_cache_dir,
                ready_timeout=args.ready_timeout,
                restart_hook=args.restart_hook,
                restart_timeout=args.restart_timeout,
                max_consecutive_restarts=args.max_consecutive_restarts,
                readonly_roots=args.readonly_roots,
            )
            rc = EXIT_OK
        elif args.subcommand == "attach":
            sid = args.session if args.control_url and args.session else resolve_active_session_id(args.sessions_root, args.session, mode="single")
            rc, out = cmd_attach(
                session_id=sid,
                sessions_root=args.sessions_root,
                control_url=args.control_url,
                control_token=args.control_token,
                code_root=args.code_root,
                policy_mode=args.policy_mode,
                ready_timeout=args.ready_timeout,
                restart_hook=args.restart_hook,
                restart_timeout=args.restart_timeout,
                max_consecutive_restarts=args.max_consecutive_restarts,
                readonly_roots=args.readonly_roots,
                ascend_cache_dir=args.ascend_cache_dir,
            )
        elif args.subcommand == "classify":
            sid = resolve_active_session_id(args.sessions_root, args.session, mode="single")
            rc, out = cmd_classify(session_id=sid, sessions_root=args.sessions_root, policy_mode=args.policy_mode, allow_cold=args.allow_cold)
        elif args.subcommand == "apply":
            sid = resolve_active_session_id(args.sessions_root, args.session, mode="single")
            rc, out = cmd_apply(
                session_id=sid,
                sessions_root=args.sessions_root,
                allow_cold=args.allow_cold,
                auto=args.auto,
                restart_hook=args.restart_hook,
                ready_timeout=args.ready_timeout,
                rpc_timeout=args.rpc_timeout,
            )
        elif args.subcommand == "iter":
            sid = resolve_active_session_id(args.sessions_root, args.session, mode="single")
            rc, out = cmd_iter(
                session_id=sid,
                sessions_root=args.sessions_root,
                smoke_cmd=["bash", "-lc", args.smoke_cmd] if args.smoke_cmd else None,
                post_freeze_cmd=["bash", "-lc", args.post_freeze_cmd] if args.post_freeze_cmd else None,
                allow_cold=args.allow_cold,
                auto=args.auto,
                restart_hook=args.restart_hook,
                ready_timeout=args.ready_timeout,
                rpc_timeout=args.rpc_timeout,
                commit_on_pass=args.commit_on_pass,
                revert_on_fail=args.revert_on_fail,
            )
        elif args.subcommand == "config-classify":
            sid = resolve_active_session_id(args.sessions_root, args.session, mode="single")
            rc, out = cmd_config_classify(session_id=sid, sessions_root=args.sessions_root, set_items=args.set_items, config_patch_path=args.config_patch)
        elif args.subcommand == "config-apply":
            sid = resolve_active_session_id(args.sessions_root, args.session, mode="single")
            rc, out = cmd_config_apply(session_id=sid, sessions_root=args.sessions_root, set_items=args.set_items, config_patch_path=args.config_patch, rpc_timeout=args.rpc_timeout)
        elif args.subcommand == "verify":
            sid = resolve_active_session_id(args.sessions_root, args.session, mode="single")
            rc, out = cmd_verify(
                session_id=sid,
                sessions_root=args.sessions_root,
                smoke_cmd=["bash", "-lc", args.smoke_cmd] if args.smoke_cmd else None,
                post_freeze_cmd=["bash", "-lc", args.post_freeze_cmd] if args.post_freeze_cmd else None,
                rpc_timeout=args.rpc_timeout,
            )
        elif args.subcommand == "revert":
            sid = resolve_active_session_id(args.sessions_root, args.session, mode="single")
            rc, out = cmd_revert(session_id=sid, sessions_root=args.sessions_root, force=args.force, rpc_timeout=args.rpc_timeout)
        elif args.subcommand == "commit":
            sid = resolve_active_session_id(args.sessions_root, args.session, mode="single")
            rc, out = cmd_commit(session_id=sid, sessions_root=args.sessions_root, rpc_timeout=args.rpc_timeout)
        elif args.subcommand == "stop":
            sid = resolve_active_session_id(args.sessions_root, args.session, mode="single")
            rc, out = cmd_stop(session_id=sid, sessions_root=args.sessions_root)
        elif args.subcommand == "pd-attach":
            from sglang.srt.hotswap.pd_orchestrator import cmd_pd_attach
            rc, out = cmd_pd_attach(
                session_id=args.session, prefill_url=args.prefill_url, prefill_token=args.prefill_token,
                decode_url=args.decode_url, decode_token=args.decode_token, code_roots=args.code_roots,
                sessions_root=args.sessions_root, proxy_url=args.proxy_url, decode_host=args.decode_host,
                ssh_cmd=args.ssh_cmd, policy_mode=args.policy_mode, restart_hook=args.restart_hook,
                restart_timeout=args.restart_timeout, max_consecutive_restarts=args.max_consecutive_restarts,
                readonly_roots=args.readonly_roots, ascend_cache_dir=args.ascend_cache_dir, rpc_timeout=args.rpc_timeout,
            )
        elif args.subcommand == "pd-status":
            from sglang.srt.hotswap.pd_orchestrator import cmd_pd_status
            sid = resolve_active_session_id(args.sessions_root, args.session, mode="pd")
            rc, out = cmd_pd_status(session_id=sid, sessions_root=args.sessions_root, rpc_timeout=args.rpc_timeout)
        elif args.subcommand == "pd-apply":
            from sglang.srt.hotswap.pd_orchestrator import cmd_pd_apply
            sid = resolve_active_session_id(args.sessions_root, args.session, mode="pd")
            rc, out = cmd_pd_apply(
                session_id=sid, target=args.target, sessions_root=args.sessions_root, allow_cold=args.allow_cold,
                auto=args.auto, restart_hook=args.restart_hook, ready_timeout=args.ready_timeout,
                flush_cache=args.flush_cache, rpc_timeout=args.rpc_timeout,
            )
        elif args.subcommand == "pd-iter":
            from sglang.srt.hotswap.pd_orchestrator import cmd_pd_iter
            sid = resolve_active_session_id(args.sessions_root, args.session, mode="pd")
            rc, out = cmd_pd_iter(
                session_id=sid, target=args.target, sessions_root=args.sessions_root,
                smoke_cmd=["bash", "-lc", args.smoke_cmd] if args.smoke_cmd else None,
                bench_cmd=["bash", "-lc", args.bench_cmd] if args.bench_cmd else None,
                allow_cold=args.allow_cold, auto=args.auto, restart_hook=args.restart_hook,
                ready_timeout=args.ready_timeout, flush_cache=args.flush_cache, rpc_timeout=args.rpc_timeout,
                commit_on_pass=args.commit_on_pass, revert_on_fail=args.revert_on_fail,
            )
        elif args.subcommand == "pd-config-apply":
            from sglang.srt.hotswap.pd_orchestrator import cmd_pd_config_apply
            sid = resolve_active_session_id(args.sessions_root, args.session, mode="pd")
            rc, out = cmd_pd_config_apply(session_id=sid, prefill_set=args.prefill_set, decode_set=args.decode_set, sessions_root=args.sessions_root, rpc_timeout=args.rpc_timeout)
        elif args.subcommand == "pd-revert":
            from sglang.srt.hotswap.pd_orchestrator import cmd_pd_revert
            sid = resolve_active_session_id(args.sessions_root, args.session, mode="pd")
            rc, out = cmd_pd_revert(session_id=sid, target=args.target, sessions_root=args.sessions_root, rpc_timeout=args.rpc_timeout)
        elif args.subcommand == "pd-commit":
            from sglang.srt.hotswap.pd_orchestrator import cmd_pd_commit
            sid = resolve_active_session_id(args.sessions_root, args.session, mode="pd")
            rc, out = cmd_pd_commit(session_id=sid, target=args.target, sessions_root=args.sessions_root, rpc_timeout=args.rpc_timeout)
        else:
            raise HotswapClientError(f"Unknown subcommand: {args.subcommand}")
    except HotswapClientError as exc:
        print(json.dumps(exc.payload, indent=2, ensure_ascii=False))
        return exc.exit_code
    except Exception as exc:
        sys.stderr.write(traceback.format_exc())
        err_payload = _with_failure_domain({"ok": False, "error": f"{type(exc).__name__}: {exc}"}, DOMAIN_INFRA_TRANSPORT)
        print(json.dumps(err_payload, indent=2, ensure_ascii=False))
        return EXIT_ERROR

    receipt_out = getattr(args, "receipt_out", None)
    if receipt_out is not None and isinstance(out, dict):
        write_sanitized_receipt(out, receipt_out)
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
