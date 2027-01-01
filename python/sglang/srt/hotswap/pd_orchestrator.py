"""PD-Disaggregated (Prefill + Decode) HotSwap Orchestrator & 2PC Transaction Engine.

Manages composite Prefill/Decode ``hotswap`` sessions across:
- Single-node PD (e.g., 4P+4D on one 8-card host, P on ``:7100``, D on ``:7200``), and
- Dual-node PD (e.g., 8P on host A + 8D on ``--decode-host`` host B via custom ``--ssh-cmd``).

Key guarantees:
1. **Wrap/Attach mode (T-14 safe)**: Attaches to P and D instances launched via existing PD
   scripts with ``MA_HOTSWAP_ENABLE=1``; native cold runs never mount ``/ma/control``.
2. **Multi-repo tracking**: Tracks multiple editable ``--code-root`` directories simultaneously
   (e.g., ``vllm-cann-private`` + ``vllm-moyan-work-ref``) and diffs/syncs/reverts them atomically.
3. **Role-aware targeting**: Supports ``--target prefill|decode|both`` for code hot-swaps and
   ``--prefill-set`` / ``--decode-set`` for split-side scheduler/worker parameter hot-updates.
4. **2PC anti-split-brain rollback**: When ``--target both`` (or split config touching both sides)
   fails on either P or D (including rank count mismatch or generation divergence), automatically
   reverts the peer member and restores local + remote source files so P and D never diverge.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import time
from typing import Any, Callable

from sglang.srt.hotswap.session_client import (
    DEFAULT_MAX_CONSECUTIVE_RESTARTS,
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
    EXIT_OK,
    EXIT_POLICY_BLOCKED,
    STATE_DIRTY,
    STATE_FAILED,
    TIER_COLD_RESTART as CONFIG_TIER_COLD_RESTART,
    HotswapClientError,
    _cold_extensions,
    _control_post,
    _next_op_seq,
    _rel_path_to_module,
    _with_failure_domain,
    _write_json_0600,
    acquire_session_lock,
    assert_worktree_writable,
    build_archival_attestation,
    build_hotswap_audit_summary,
    build_restart_cache_env,
    check_readonly_roots,
    count_changed_lines,
    get_active_adapter,
    precheck_python_syntax,
    record_hotswap_audit_event,
    resolve_ascend_cache_path,
    run_restart_hook,
)

PolicyMode = str


def _path_to_module_name(path: str, code_root: Path | None = None) -> str:
    return _rel_path_to_module(path)

PD_BASE_MANIFEST_FILENAME = "pd-base-manifest.json"
PD_ROLES = ("prefill", "decode")
VALID_TARGETS = ("prefill", "decode", "both")
_SKIP_DIRS = frozenset({".git", "__pycache__", ".venv", "venv", "build", "dist", "node_modules", ".pytest_cache", ".mypy_cache"})


def _scan_workspace_hashes(root: Path) -> dict[str, str]:
    """Fast SHA-256 manifest of Python and cold-boundary files under ``root``."""
    out: dict[str, str] = {}
    root_res = root.resolve()
    stack = [root_res]
    while stack:
        cur = stack.pop()
        try:
            entries = sorted(cur.iterdir(), key=lambda p: p.name)
        except OSError:
            continue
        for item in entries:
            name = item.name
            if item.is_symlink():
                continue
            if item.is_dir():
                if name in _SKIP_DIRS or name.endswith(".egg-info"):
                    continue
                stack.append(item)
            elif item.is_file():
                suf = item.suffix.lower()
                if suf == ".py" or suf in _cold_extensions():
                    try:
                        rel = item.relative_to(root_res).as_posix()
                        out[rel] = hashlib.sha256(item.read_bytes()).hexdigest()
                    except OSError:
                        continue
    return out


def _session_dir(sessions_root: Path, session_id: str) -> Path:
    return Path(sessions_root) / session_id


def _session_lock(session_dir: Path):
    return acquire_session_lock(session_dir)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


_PORT_RANGE_RE = re.compile(r"^(https?://[^/]+):(\d+)(?:\.\.|-)(\d+)(/.*)?$")


def _normalize_control_url(url: str) -> str:
    clean = url.strip().rstrip("/")
    if not clean.endswith("/ma/control"):
        clean = clean + "/ma/control"
    return clean


def _parse_control_urls(url_spec: str | list[str]) -> list[str]:
    """Parse single URL, comma-separated URLs, repeatable list, or port-range shorthand.

    Supports e.g. ``http://176.176.3.47:7200..7207`` or ``http://176.176.3.47:7200-7207``
    for ``--data-parallel-multi-port-external-lb`` DP8 deployments.
    """
    raw_items: list[str] = []
    if isinstance(url_spec, str):
        raw_items.append(url_spec)
    else:
        raw_items.extend(str(x) for x in url_spec)

    urls: list[str] = []
    seen: set[str] = set()
    for item in raw_items:
        for part in item.split(","):
            token = part.strip()
            if not token:
                continue
            m = _PORT_RANGE_RE.match(token)
            if m:
                prefix, start_s, end_s, suffix = m.groups()
                start_p, end_p = int(start_s), int(end_s)
                if start_p > end_p or (end_p - start_p) > 64:
                    raise HotswapClientError(
                        f"Invalid control URL port range {token!r} (must have 0 <= end-start <= 64)"
                    )
                for p in range(start_p, end_p + 1):
                    norm = _normalize_control_url(f"{prefix}:{p}{suffix or ''}")
                    if norm not in seen:
                        seen.add(norm)
                        urls.append(norm)
            else:
                norm = _normalize_control_url(token)
                if norm not in seen:
                    seen.add(norm)
                    urls.append(norm)

    if not urls:
        raise HotswapClientError("At least one control URL is required")
    return urls


def _member_control_urls(member: dict[str, Any]) -> list[str]:
    raw = member.get("control_urls")
    if isinstance(raw, list) and raw:
        return [str(u) for u in raw]
    return [str(member["control_url"])]


def _load_pd_session(session_dir: Path) -> dict[str, Any]:
    sfile = session_dir / "session.json"
    if not sfile.is_file():
        raise HotswapClientError(f"PD session file not found: {sfile}", exit_code=EXIT_ERROR)
    data = json.loads(sfile.read_text(encoding="utf-8"))
    if data.get("mode") != "composite_pd":
        raise HotswapClientError(
            f"Session {session_dir.name!r} is not a composite_pd session (mode={data.get('mode')!r})",
            exit_code=EXIT_ERROR,
        )
    return data


def _save_pd_session(session_dir: Path, session: dict[str, Any]) -> None:
    _write_json_0600(session_dir / "session.json", session)


def _save_pd_manifest(session_dir: Path, manifest: dict[str, dict[str, str]]) -> None:
    """Save ``{root_key: {rel_path: sha256}}`` outside ``session.json``."""
    _write_json_0600(session_dir / PD_BASE_MANIFEST_FILENAME, manifest)


def _load_pd_manifest(session_dir: Path) -> dict[str, dict[str, str]]:
    path = session_dir / PD_BASE_MANIFEST_FILENAME
    if not path.is_file():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    return {str(rk): {str(k): str(v) for k, v in (files or {}).items()} for rk, files in raw.items()}


def _extract_member_ping_info(role: str, resp: dict[str, Any]) -> dict[str, Any]:
    if not resp.get("ok"):
        raise HotswapClientError(
            f"PD member {role!r} ping failed: {resp.get('error') or resp}",
            payload={"ok": False, "role": role, "ping_response": resp},
        )
    ranks = resp.get("rank_results") or []
    if not isinstance(ranks, list) or not ranks:
        raise HotswapClientError(
            f"PD member {role!r} ping returned empty rank_results",
            payload={"ok": False, "role": role, "ping_response": resp},
        )
    bad = [r for r in ranks if not isinstance(r, dict) or not r.get("ok")]
    if bad:
        raise HotswapClientError(
            f"PD member {role!r} has unhealthy rank(s): {bad}",
            payload={"ok": False, "role": role, "ping_response": resp},
        )
    gens = resp.get("generations") or [r.get("generation") for r in ranks if isinstance(r, dict)]
    first = ranks[0]
    exec_mode = str(first.get("execution_mode") or "").strip().lower()
    if not exec_mode:
        cg = str(first.get("cudagraph_mode") or "").strip().upper()
        exec_mode = "eager" if cg in ("", "NONE", "0", "CUDAGRAPHMODE.NONE") else "aclgraph"
    return {
        "instance_id": str(resp.get("instance_id") or first.get("instance_id") or ""),
        "rank_count": len(ranks),
        "generations": gens,
        "execution_mode": exec_mode,
        "cudagraph_mode": str(first.get("cudagraph_mode") or ""),
        "boot_limits": first.get("boot_limits") or {},
        "module_roots": first.get("module_roots") or {},
    }


def _aggregate_endpoint_responses(
    urls: list[str],
    resps: list[dict[str, Any]],
) -> dict[str, Any]:
    """Combine per-endpoint ``/ma/control`` responses for multi-port DP members."""
    if len(urls) == 1 and len(resps) == 1:
        return resps[0]

    rank_results: list[Any] = []
    generations: list[int | None] = []
    scheduler_results: list[Any] = []
    endpoint_results: list[dict[str, Any]] = []
    errors: list[str] = []
    instance_ids: list[str] = []
    all_ok = bool(resps)
    all_transport_err = bool(resps)
    all_rolled_back = bool(resps)
    all_rollback_ok = bool(resps)
    any_paused = False
    action = ""

    for ep_idx, (url, resp) in enumerate(zip(urls, resps)):
        r = resp if isinstance(resp, dict) else {"ok": False, "error": f"invalid_response:{resp!r}"}
        endpoint_results.append({"endpoint_idx": ep_idx, "url": url, **r})
        if not action and r.get("action"):
            action = str(r["action"])
        if r.get("instance_id"):
            instance_ids.append(str(r["instance_id"]))
        if r.get("paused"):
            any_paused = True

        ep_ok = bool(r.get("ok"))
        all_ok = all_ok and ep_ok
        all_transport_err = all_transport_err and bool(r.get("transport_error"))
        all_rolled_back = all_rolled_back and bool(r.get("rolled_back"))
        all_rollback_ok = all_rollback_ok and bool(r.get("rollback_ok"))
        if not ep_ok:
            errors.append(f"{url}: {r.get('error') or 'not_ok'}")

        ep_ranks = r.get("rank_results")
        if isinstance(ep_ranks, list):
            for item in ep_ranks:
                if isinstance(item, dict):
                    rank_results.append({**item, "endpoint_idx": ep_idx, "endpoint_url": url})
                else:
                    rank_results.append(item)

        ep_gens = r.get("generations")
        if isinstance(ep_gens, list) and ep_gens:
            generations.extend(ep_gens)
        elif isinstance(ep_ranks, list):
            generations.extend(
                item.get("generation") if isinstance(item, dict) else None for item in ep_ranks
            )

        ep_sched = r.get("scheduler_results")
        if isinstance(ep_sched, list):
            scheduler_results.extend(ep_sched)

    out: dict[str, Any] = {
        "ok": all_ok,
        "action": action,
        "instance_id": instance_ids[0] if instance_ids else "",
        "instance_ids": instance_ids,
        "endpoint_count": len(urls),
        "generations": generations,
        "rank_results": rank_results,
        "endpoint_results": endpoint_results,
        "paused": any_paused,
        "rolled_back": all_rolled_back,
        "rollback_ok": all_rollback_ok,
    }
    if all_transport_err:
        out["transport_error"] = True
    if scheduler_results:
        out["scheduler_results"] = scheduler_results
    if errors:
        out["error"] = "; ".join(errors)
    return out


def _parallel_member_call(
    members: dict[str, dict[str, Any]],
    roles: list[str],
    payload_by_role: dict[str, dict[str, Any]],
    *,
    timeout: float = DEFAULT_RPC_TIMEOUT,
    control_post: Callable[..., dict[str, Any]] = _control_post,
    skip_urls_by_role: dict[str, set[str]] | None = None,
) -> dict[str, dict[str, Any]]:
    """Invoke ``/ma/control`` concurrently across ALL endpoints of selected PD members.

    All endpoints (e.g. 1 Prefill + 8 multi-port DP Decode servers) are dispatched
    in a single ``ThreadPoolExecutor`` so EP=8 collective operations and ACLGraph
    recapture enter barriers simultaneously across every DP rank.
    """
    if not roles:
        return {}

    skip_map = skip_urls_by_role or {}
    tasks: list[tuple[str, int, str, str, dict[str, Any]]] = []
    urls_by_role: dict[str, list[str]] = {}
    for role in roles:
        m = members[role]
        skip_urls = skip_map.get(role) or set()
        urls = [u for u in _member_control_urls(m) if u not in skip_urls]
        urls_by_role[role] = urls
        token = str(m["control_token"])
        payload = payload_by_role[role]
        for ep_idx, url in enumerate(urls):
            tasks.append((role, ep_idx, url, token, payload))

    if not tasks:
        return {r: {"ok": True, "noop": True, "rank_results": [], "generations": []} for r in roles}

    if len(tasks) == 1:
        role, _ep_idx, url, token, payload = tasks[0]
        try:
            res = control_post(url, token, payload, timeout=timeout)
        except Exception as exc:
            res = {"ok": False, "error": f"{type(exc).__name__}: {exc}", "transport_error": True}
        return {role: res}

    def _one(task: tuple[str, int, str, str, dict[str, Any]]) -> tuple[str, int, dict[str, Any]]:
        role, ep_idx, url, token, payload = task
        try:
            res = control_post(url, token, payload, timeout=timeout)
            return role, ep_idx, res
        except Exception as exc:
            return role, ep_idx, {"ok": False, "error": f"{type(exc).__name__}: {exc}", "transport_error": True}

    raw_by_role: dict[str, dict[int, dict[str, Any]]] = {r: {} for r in roles}
    with ThreadPoolExecutor(max_workers=len(tasks)) as pool:
        futs = [pool.submit(_one, t) for t in tasks]
        for fut in futs:
            role, ep_idx, res = fut.result()
            raw_by_role[role][ep_idx] = res

    out: dict[str, dict[str, Any]] = {}
    for role in roles:
        urls = urls_by_role[role]
        ordered_resps = [raw_by_role[role][i] for i in range(len(urls))]
        out[role] = _aggregate_endpoint_responses(urls, ordered_resps)
    return out


def _sync_changes_to_decode_host(
    decode_host: str,
    ssh_cmd: str,
    changes_by_root: dict[str, list[tuple[str, bool]]],
    *,
    run_cmd: Callable[..., subprocess.CompletedProcess] | None = None,
    timeout: float = 60.0,
) -> dict[str, Any]:
    """Sync modified/deleted relative files across multiple code roots to ``decode_host``.

    ``changes_by_root`` maps ``root_abs_path -> [(rel_path, is_deleted), ...]``.
    Uses ``rsync -az -e <ssh_cmd>`` for modified/new files and ``<ssh_cmd> <decode_host> rm -f``
    for deleted files so dual-node setups using custom SSH wrappers (e.g. ``cluster-node-ssh``) work
    out of the box.
    """
    exec_fn = run_cmd or subprocess.run
    ssh_parts = shlex.split(ssh_cmd) if ssh_cmd else ["ssh", "-o", "BatchMode=yes"]
    synced: list[str] = []
    deleted: list[str] = []
    for root_str, entries in changes_by_root.items():
        if not entries:
            continue
        root_path = Path(root_str)
        to_push = [rel for rel, is_del in entries if not is_del]
        to_del = [rel for rel, is_del in entries if is_del]
        if to_push:
            rsync_cmd = [
                "rsync",
                "-az",
                "--relative",
                "-e",
                " ".join(shlex.quote(p) for p in ssh_parts),
                *[f"{root_path}/./{rel}" for rel in to_push],
                f"{decode_host}:{root_path}/",
            ]
            proc = exec_fn(rsync_cmd, capture_output=True, text=True, timeout=timeout, check=False)
            if proc.returncode != 0:
                raise HotswapClientError(
                    f"Failed syncing files to decode_host={decode_host}: {(proc.stderr or proc.stdout).strip()}",
                    payload=_with_failure_domain(
                        {
                            "ok": False,
                            "error": f"rsync_failed(rc={proc.returncode})",
                            "stderr": (proc.stderr or "")[-400:],
                            "decode_host": decode_host,
                            "root": root_str,
                        },
                        DOMAIN_INFRA_TRANSPORT,
                    ),
                )
            synced.extend(f"{root_str}:{rel}" for rel in to_push)
        if to_del:
            rm_targets = " ".join(shlex.quote(str(root_path / rel)) for rel in to_del)
            rm_cmd = [*ssh_parts, decode_host, f"rm -f -- {rm_targets}"]
            proc = exec_fn(rm_cmd, capture_output=True, text=True, timeout=timeout, check=False)
            if proc.returncode != 0:
                raise HotswapClientError(
                    f"Failed deleting files on decode_host={decode_host}: {(proc.stderr or proc.stdout).strip()}",
                    payload=_with_failure_domain(
                        {
                            "ok": False,
                            "error": f"remote_rm_failed(rc={proc.returncode})",
                            "decode_host": decode_host,
                            "root": root_str,
                        },
                        DOMAIN_INFRA_TRANSPORT,
                    ),
                )
            deleted.extend(f"{root_str}:{rel}" for rel in to_del)
    return {"synced": synced, "deleted": deleted}


def _verify_member_response(role: str, member: dict[str, Any], resp: dict[str, Any]) -> tuple[bool, str]:
    if not isinstance(resp, dict) or not resp.get("ok"):
        return False, str((resp or {}).get("error") or "member_returned_not_ok")
    ranks = resp.get("rank_results") or []
    expected_ranks = int(member.get("rank_count") or 0)
    if expected_ranks > 0 and len(ranks) != expected_ranks:
        return False, f"rank_count_mismatch(got={len(ranks)}, expected={expected_ranks})"
    if not ranks or not all(isinstance(r, dict) and r.get("ok") for r in ranks):
        return False, "one_or_more_ranks_failed"
    gens = resp.get("generations") or [r.get("generation") for r in ranks if isinstance(r, dict)]
    non_null = {g for g in gens if g is not None}
    if len(non_null) > 1:
        return False, f"divergent_generations({sorted(non_null)})"
    return True, "ok"


def _collect_multi_root_changes(
    code_roots: list[Path],
    base_manifest: dict[str, dict[str, str]],
) -> tuple[
    dict[str, tuple[str | None, str]],
    list[dict[str, Any]],
    dict[str, list[tuple[str, bool]]],
    dict[str, dict[str, bytes | None]],
]:
    """Scan all ``code_roots`` vs baseline hashes and gather diff payloads + rollback snapshots.

    Returns:
      - ``classify_map``: ``{logical_rel_path: (orig_src_or_None, new_src)}`` for ``classify_changes``
      - ``modules_payload``: list of ``{"module_name", "source", "rel_path", "code_root"}`` for worker RPC
      - ``sync_plan``: ``{root_str: [(rel_path, is_deleted), ...]}`` for optional remote sync
      - ``pre_apply_bytes``: ``{root_str: {rel_path: orig_bytes_or_None}}`` (for rollback when files are overwritten)
    """
    classify_map: dict[str, tuple[str | None, str]] = {}
    modules_payload: list[dict[str, Any]] = []
    sync_plan: dict[str, list[tuple[str, bool]]] = {}
    current_bytes_by_root: dict[str, dict[str, bytes | None]] = {}

    for root in code_roots:
        root_str = str(root.resolve())
        base_hashes = base_manifest.get(root_str) or {}
        cur_hashes = _scan_workspace_hashes(root)
        changed_rels: list[tuple[str, bool]] = []
        root_bytes: dict[str, bytes | None] = {}

        for rel, cur_sha in sorted(cur_hashes.items()):
            base_sha = base_hashes.get(rel)
            if base_sha == cur_sha:
                continue
            fpath = root / rel
            raw = fpath.read_bytes()
            root_bytes[rel] = raw
            try:
                new_src = raw.decode("utf-8")
            except UnicodeDecodeError:
                new_src = ""
            # Try reading git HEAD baseline for accurate AST diff when file pre-existed.
            orig_src: str | None = None
            if base_sha is not None:
                orig_src = _git_show_head_text(root, rel)
                if orig_src is None:
                    # Fallback sentinel ensures taxonomy treats it as modified (not brand-new).
                    orig_src = ""
            logical_key = f"{root.name}/{rel}" if len(code_roots) > 1 else rel
            classify_map[logical_key] = (orig_src, new_src)
            if rel.endswith(".py"):
                modules_payload.append(
                    {
                        "module": _path_to_module_name(rel),
                        "filename": str(fpath),
                        "original_source": orig_src,
                        "new_source": new_src,
                        "rel_path": rel,
                        "code_root": root_str,
                    }
                )
            changed_rels.append((rel, False))

        for rel in sorted(base_hashes.keys() - cur_hashes.keys()):
            orig_src = _git_show_head_text(root, rel) or ""
            logical_key = f"{root.name}/{rel}" if len(code_roots) > 1 else rel
            classify_map[logical_key] = (orig_src, "")
            root_bytes[rel] = None
            changed_rels.append((rel, True))

        if changed_rels:
            sync_plan[root_str] = changed_rels
            current_bytes_by_root[root_str] = root_bytes

    return classify_map, modules_payload, sync_plan, current_bytes_by_root


def _git_show_head_text(root: Path, rel: str) -> str | None:
    try:
        proc = subprocess.run(
            ["git", "-C", str(root), "show", f"HEAD:{rel}"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if proc.returncode == 0:
            return proc.stdout
    except Exception:
        pass
    return None


def _snapshot_baseline_files(
    session_dir: Path,
    code_roots: list[Path],
    base_manifest: dict[str, dict[str, str]],
) -> None:
    """Record git HEAD / current baseline snapshot dir for safe file rollback."""
    snap_root = session_dir / "pd-baseline-meta.json"
    git_heads: dict[str, str] = {}
    for root in code_roots:
        rstr = str(root.resolve())
        try:
            p = subprocess.run(
                ["git", "-C", rstr, "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            if p.returncode == 0:
                git_heads[rstr] = p.stdout.strip()
        except Exception:
            pass
    _write_json_0600(
        snap_root,
        {
            "captured_at": _now_iso(),
            "code_roots": [str(r.resolve()) for r in code_roots],
            "git_heads": git_heads,
            "file_counts": {k: len(v) for k, v in base_manifest.items()},
        },
    )


def _restore_files_from_git_or_snapshot(
    session_dir: Path,
    sync_plan: dict[str, list[tuple[str, bool]]],
    *,
    decode_host: str = "",
    ssh_cmd: str = "",
    run_cmd: Callable[..., subprocess.CompletedProcess] | None = None,
) -> dict[str, Any]:
    """Restore changed/added files in ``sync_plan`` back to baseline via backup snapshots or git checkout."""
    restored: list[str] = []
    removed: list[str] = []
    resync: dict[str, list[tuple[str, bool]]] = {}
    snap_dir = session_dir / "pd-pre-apply-backups"

    for root_str, entries in sync_plan.items():
        root = Path(root_str)
        root_resync: list[tuple[str, bool]] = []
        root_hash = _sha256_bytes(root_str.encode("utf-8"))[:12]
        for rel, _was_del in entries:
            target = root / rel
            bkp = snap_dir / root_hash / rel
            meta_absent = snap_dir / root_hash / (rel + ".__ABSENT__")
            if meta_absent.is_file():
                if target.exists():
                    target.unlink()
                removed.append(f"{root_str}:{rel}")
                root_resync.append((rel, True))
            elif bkp.is_file():
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(bkp.read_bytes())
                restored.append(f"{root_str}:{rel}")
                root_resync.append((rel, False))
            else:
                # Fallback to git checkout HEAD -- <rel>
                p = subprocess.run(
                    ["git", "-C", root_str, "checkout", "HEAD", "--", rel],
                    capture_output=True,
                    text=True,
                    timeout=10,
                    check=False,
                )
                if p.returncode == 0:
                    restored.append(f"{root_str}:{rel}")
                    root_resync.append((rel, False))
        if root_resync:
            resync[root_str] = root_resync

    sync_info: dict[str, Any] = {"synced": [], "deleted": []}
    if decode_host and resync:
        sync_info = _sync_changes_to_decode_host(
            decode_host, ssh_cmd, resync, run_cmd=run_cmd
        )
    return {"restored": restored, "removed": removed, "decode_resync": sync_info}


def _save_pre_apply_backups(
    session_dir: Path,
    sync_plan: dict[str, list[tuple[str, bool]]],
    base_manifest: dict[str, dict[str, str]],
) -> None:
    """Save clean baseline copies of files touched by this apply so rollback is deterministic."""
    snap_dir = session_dir / "pd-pre-apply-backups"
    for root_str, entries in sync_plan.items():
        root = Path(root_str)
        root_hash = _sha256_bytes(root_str.encode("utf-8"))[:12]
        base_files = base_manifest.get(root_str) or {}
        for rel, _is_del in entries:
            bkp = snap_dir / root_hash / rel
            meta_absent = snap_dir / root_hash / (rel + ".__ABSENT__")
            if bkp.is_file() or meta_absent.is_file():
                # Keep the original committed baseline backup across multiple uncommitted retries.
                continue
            bkp.parent.mkdir(parents=True, exist_ok=True)
            if rel not in base_files:
                meta_absent.write_text("absent_at_baseline\n", encoding="utf-8")
            else:
                orig_text = _git_show_head_text(root, rel)
                if orig_text is not None:
                    bkp.write_text(orig_text, encoding="utf-8")


def cmd_pd_attach(
    *,
    session_id: str,
    prefill_url: str | list[str],
    prefill_token: str,
    decode_url: str | list[str],
    decode_token: str,
    code_roots: list[Path],
    sessions_root: Path = DEFAULT_SESSIONS_ROOT,
    proxy_url: str = "",
    decode_host: str = "",
    ssh_cmd: str = "",
    policy_mode: PolicyMode = "fast_iter",
    restart_hook: str = "",
    restart_timeout: int = DEFAULT_RESTART_TIMEOUT,
    max_consecutive_restarts: int = DEFAULT_MAX_CONSECUTIVE_RESTARTS,
    readonly_roots: list[Path] | None = None,
    ascend_cache_dir: Path | None = None,
    rpc_timeout: float = 30.0,
    control_post: Callable[..., dict[str, Any]] = _control_post,
) -> tuple[int, dict[str, Any]]:
    """Attach to running Prefill and Decode ``/ma/control`` endpoints and initialize PD session."""
    if not code_roots:
        raise HotswapClientError("At least one --code-root is required for pd-attach")
    resolved_roots: list[Path] = []
    for cr in code_roots:
        rp = cr.resolve()
        assert_worktree_writable(rp)
        if rp not in resolved_roots:
            resolved_roots.append(rp)

    prefill_urls = _parse_control_urls(prefill_url)
    decode_urls = _parse_control_urls(decode_url)

    sdir = _session_dir(sessions_root, session_id)
    sdir.mkdir(parents=True, exist_ok=True)

    with _session_lock(sdir):
        members: dict[str, dict[str, Any]] = {
            "prefill": {
                "control_url": prefill_urls[0],
                "control_urls": prefill_urls,
                "control_token": prefill_token.strip(),
            },
            "decode": {
                "control_url": decode_urls[0],
                "control_urls": decode_urls,
                "control_token": decode_token.strip(),
            },
        }
        pings = _parallel_member_call(
            members,
            ["prefill", "decode"],
            {"prefill": {"action": "ping"}, "decode": {"action": "ping"}},
            timeout=rpc_timeout,
            control_post=control_post,
        )
        for role in PD_ROLES:
            info = _extract_member_ping_info(role, pings[role])
            members[role].update(info)

        base_manifest = {str(r): _scan_workspace_hashes(r) for r in resolved_roots}
        _save_pd_manifest(sdir, base_manifest)
        _snapshot_baseline_files(sdir, resolved_roots, base_manifest)

        resolved_ascend_cache = resolve_ascend_cache_path(sessions_root, ascend_cache_dir)
        eng = get_active_adapter()
        session: dict[str, Any] = {
            "session_id": session_id,
            "engine": eng.engine_name,
            "mode": "composite_pd",
            "state": "IDLE",
            "policy_mode": policy_mode,
            "created_at": _now_iso(),
            "code_roots": [str(r) for r in resolved_roots],
            "proxy_url": proxy_url.strip(),
            "decode_host": decode_host.strip(),
            "ssh_cmd": ssh_cmd.strip(),
            "members": members,
            "dirty_roles": [],
            "last_sync_plan": {},
            "restart_hook": restart_hook.strip(),
            "restart_timeout": max(1, int(restart_timeout)),
            "max_consecutive_restarts": max(1, int(max_consecutive_restarts)),
            "readonly_roots": [str(Path(p).resolve()) for p in (readonly_roots or [])],
            "ascend_cache_path": str(resolved_ascend_cache),
            "compile_cache_root": os.environ.get(eng.cache_root_env, "") if eng.cache_root_env else "",
            "consecutive_restart_failures": 0,
            "cumulative_inplace_restarts": 0,
            "op_seq": 0,
        }
        _save_pd_session(sdir, session)

        receipt = {
            "ok": True,
            "action": "pd-attach",
            "session_id": session_id,
            "mode": "composite_pd",
            "state": "IDLE",
            "code_roots": session["code_roots"],
            "decode_host": session["decode_host"] or None,
            "proxy_url": session["proxy_url"] or None,
            "restart_hook_configured": bool(session["restart_hook"]),
            "readonly_roots": session["readonly_roots"],
            "ascend_cache_path": session["ascend_cache_path"],
            "members": {
                r: {
                    "control_url": members[r]["control_url"],
                    "control_urls": _member_control_urls(members[r]),
                    "endpoint_count": len(_member_control_urls(members[r])),
                    "instance_id": members[r]["instance_id"],
                    "rank_count": members[r]["rank_count"],
                    "generations": members[r]["generations"],
                    "execution_mode": members[r]["execution_mode"],
                    "cudagraph_mode": members[r]["cudagraph_mode"],
                }
                for r in PD_ROLES
            },
        }
        _write_json_0600(sdir / "pd-attach-receipt.json", receipt)
        return EXIT_OK, receipt


def cmd_pd_status(
    *,
    session_id: str,
    sessions_root: Path = DEFAULT_SESSIONS_ROOT,
    rpc_timeout: float = 30.0,
    control_post: Callable[..., dict[str, Any]] = _control_post,
) -> tuple[int, dict[str, Any]]:
    sdir = _session_dir(sessions_root, session_id)
    with _session_lock(sdir):
        session = _load_pd_session(sdir)
        members = session["members"]
        pings = _parallel_member_call(
            members,
            ["prefill", "decode"],
            {"prefill": {"action": "ping"}, "decode": {"action": "ping"}},
            timeout=rpc_timeout,
            control_post=control_post,
        )
        member_status: dict[str, Any] = {}
        all_ok = True
        for role in PD_ROLES:
            ok, reason = _verify_member_response(role, members[role], pings[role])
            all_ok = all_ok and ok
            member_status[role] = {
                "ok": ok,
                "reason": reason,
                "control_url": members[role]["control_url"],
                "control_urls": _member_control_urls(members[role]),
                "endpoint_count": len(_member_control_urls(members[role])),
                "expected_ranks": members[role]["rank_count"],
                "live_ranks": len(pings[role].get("rank_results") or []),
                "generations": pings[role].get("generations") or [],
                "execution_mode": members[role].get("execution_mode"),
            }
        audit_summary = build_hotswap_audit_summary(session)
        return (EXIT_OK if all_ok else EXIT_ERROR), {
            "ok": all_ok,
            "action": "pd-status",
            "session_id": session_id,
            "state": session.get("state"),
            "dirty_roles": session.get("dirty_roles") or [],
            "members": member_status,
            "audit_summary": audit_summary,
            "audit_warning": audit_summary["audit_warning"],
        }


def _execute_pd_inplace_restart(
    *,
    sdir: Path,
    session: dict[str, Any],
    target: str,
    code_roots: list[Path],
    sync_plan: dict[str, list[tuple[str, bool]]],
    hook_cmd: str,
    reason: str,
    invalidate_compile_cache: bool = False,
    ready_timeout: int,
    rpc_timeout: float,
    control_post: Callable[..., dict[str, Any]],
    run_cmd: Callable[..., subprocess.CompletedProcess] | None = None,
    run_hook: Callable[..., Any] | None = None,
) -> tuple[int, dict[str, Any]]:
    """Invoke ``--restart-hook`` to restart PD services in-place without releasing NPU allocation."""
    t_start = time.monotonic()
    max_fails = max(1, int(session.get("max_consecutive_restarts", DEFAULT_MAX_CONSECUTIVE_RESTARTS)))
    prev_fails = int(session.get("consecutive_restart_failures", 0))
    if prev_fails >= max_fails:
        session["state"] = STATE_FAILED
        _save_pd_session(sdir, session)
        return EXIT_DIRTY_STATE, _with_failure_domain(
            {
                "ok": False,
                "action": "pd-apply",
                "target": target,
                "session_id": session.get("session_id"),
                "error": "restart_circuit_breaker_tripped",
                "state": STATE_FAILED,
                "consecutive_restart_failures": prev_fails,
                "max_consecutive_restarts": max_fails,
                "cumulative_inplace_restarts": int(session.get("cumulative_inplace_restarts", 0)),
            },
            DOMAIN_AMBIGUOUS_DEVICE_DIRTY,
        )

    decode_host = str(session.get("decode_host") or "")
    ssh_cmd = str(session.get("ssh_cmd") or "")
    sync_info: dict[str, Any] = {"synced": [], "deleted": []}
    if decode_host and sync_plan:
        sync_info = _sync_changes_to_decode_host(decode_host, ssh_cmd, sync_plan, run_cmd=run_cmd)

    restart_timeout = float(session.get("restart_timeout", DEFAULT_RESTART_TIMEOUT))
    restarted_files_all = [rel for entries in sync_plan.values() for rel, _ in entries]
    cache_env = build_restart_cache_env(
        session,
        sessions_root=sdir.parent,
        invalidate_compile_cache=invalidate_compile_cache,
        changed_files=restarted_files_all,
    )
    hook_ok, hook_elapsed, hook_info = run_restart_hook(
        hook_cmd,
        timeout=restart_timeout,
        env_extra={
            "MA_HOTSWAP_SESSION_ID": str(session.get("session_id") or ""),
            "MA_HOTSWAP_RESTART_REASON": reason,
            "MA_HOTSWAP_TARGET": target,
            "MA_HOTSWAP_DECODE_HOST": decode_host,
            "MA_HOTSWAP_CODE_ROOTS": ":".join(str(r) for r in code_roots),
            **cache_env,
        },
        run_hook=run_hook,
    )
    seq = _next_op_seq(session)
    if not hook_ok:
        new_fails = prev_fails + 1
        tripped = new_fails >= max_fails
        session["consecutive_restart_failures"] = new_fails
        session["state"] = STATE_FAILED if tripped else "DEGRADED"
        _save_pd_session(sdir, session)
        receipt = _with_failure_domain(
            {
                "ok": False,
                "action": "pd-apply",
                "target": target,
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
                "sync": sync_info,
                "elapsed_ms": round((time.monotonic() - t_start) * 1000.0, 2),
            },
            DOMAIN_AMBIGUOUS_DEVICE_DIRTY if tripped else DOMAIN_INFRA_TRANSPORT,
        )
        _write_json_0600(sdir / f"pd-apply-{seq:04d}-receipt.json", receipt)
        return EXIT_DIRTY_STATE, receipt

    members = session["members"]
    deadline = time.monotonic() + max(1, int(ready_timeout))
    last_ping_err: str | None = None
    refreshed: dict[str, dict[str, Any]] | None = None
    while time.monotonic() <= deadline:
        pings = _parallel_member_call(
            members,
            ["prefill", "decode"],
            {"prefill": {"action": "ping"}, "decode": {"action": "ping"}},
            timeout=min(15.0, rpc_timeout),
            control_post=control_post,
        )
        try:
            cand: dict[str, dict[str, Any]] = {}
            for role in PD_ROLES:
                cand[role] = _extract_member_ping_info(role, pings[role])
            refreshed = cand
            break
        except Exception as exc:
            last_ping_err = str(exc)
        time.sleep(0.1 if ready_timeout <= 5 else 1.0)

    if refreshed is None:
        new_fails = prev_fails + 1
        tripped = new_fails >= max_fails
        session["consecutive_restart_failures"] = new_fails
        session["state"] = STATE_FAILED if tripped else "DEGRADED"
        _save_pd_session(sdir, session)
        receipt = _with_failure_domain(
            {
                "ok": False,
                "action": "pd-apply",
                "target": target,
                "session_id": session.get("session_id"),
                "op_seq": seq,
                "error": f"post_restart_ping_failed: {last_ping_err}",
                "execution_mode": "cold_restart_inplace",
                "restart_reason": reason,
                "state": session["state"],
                "circuit_breaker_tripped": tripped,
                "consecutive_restart_failures": new_fails,
                "max_consecutive_restarts": max_fails,
                "restart_elapsed_sec": hook_elapsed,
                "hook_result": hook_info,
                "sync": sync_info,
                "elapsed_ms": round((time.monotonic() - t_start) * 1000.0, 2),
            },
            DOMAIN_AMBIGUOUS_DEVICE_DIRTY if tripped else DOMAIN_ENV_PREFLIGHT,
        )
        _write_json_0600(sdir / f"pd-apply-{seq:04d}-receipt.json", receipt)
        return EXIT_DIRTY_STATE, receipt

    for role in PD_ROLES:
        members[role].update(refreshed[role])
    new_manifest = {str(r.resolve()): _scan_workspace_hashes(r) for r in code_roots}
    _save_pd_manifest(sdir, new_manifest)
    _snapshot_baseline_files(sdir, code_roots, new_manifest)

    session["dirty_roles"] = []
    session["code_applied_roles"] = []
    session["last_sync_plan"] = {}
    session["state"] = "IDLE"
    session["consecutive_restart_failures"] = 0
    session["cumulative_inplace_restarts"] = int(session.get("cumulative_inplace_restarts", 0)) + 1
    restarted_files = [
        rel
        for entries in sync_plan.values()
        for rel, _ in entries
    ]
    audit_summary = record_hotswap_audit_event(
        session,
        op="code_apply",
        execution_mode="cold_restart_inplace",
        files=restarted_files,
        changed_lines=0,
    )
    _save_pd_session(sdir, session)

    receipt = {
        "ok": True,
        "action": "pd-apply",
        "target": target,
        "session_id": session.get("session_id"),
        "op_seq": seq,
        "state": "IDLE",
        "execution_mode": "cold_restart_inplace",
        "restarted_in_place": True,
        "restart_reason": reason,
        "restart_elapsed_sec": hook_elapsed,
        "cumulative_inplace_restarts": session["cumulative_inplace_restarts"],
        "consecutive_restart_failures": 0,
        "ascend_cache_path": cache_env.get("MA_HOTSWAP_ASCEND_CACHE_PATH"),
        "compile_cache_root": cache_env.get("MA_HOTSWAP_COMPILE_CACHE_ROOT"),
        "compile_cache_invalidated": bool(invalidate_compile_cache),
        "hook_result": hook_info,
        "sync": sync_info,
        "elapsed_ms": round((time.monotonic() - t_start) * 1000.0, 2),
        "audit_summary": audit_summary,
        "audit_warning": audit_summary["audit_warning"],
        "members": {
            r: {
                "instance_id": members[r]["instance_id"],
                "rank_count": members[r]["rank_count"],
                "generations": members[r]["generations"],
                "execution_mode": members[r]["execution_mode"],
            }
            for r in PD_ROLES
        },
    }
    _write_json_0600(sdir / f"pd-apply-{seq:04d}-receipt.json", receipt)
    return EXIT_OK, receipt


def cmd_pd_apply(
    *,
    session_id: str,
    target: str = "both",
    sessions_root: Path = DEFAULT_SESSIONS_ROOT,
    allow_cold: bool = False,
    auto: bool | None = None,
    restart_hook: str | None = None,
    ready_timeout: int = 300,
    flush_cache: bool = True,
    rpc_timeout: float = DEFAULT_RPC_TIMEOUT,
    control_post: Callable[..., dict[str, Any]] = _control_post,
    run_cmd: Callable[..., subprocess.CompletedProcess] | None = None,
    run_hook: Callable[..., Any] | None = None,
) -> tuple[int, dict[str, Any]]:
    """Hot-apply multi-repo workspace edits to Prefill, Decode, or Both with 2PC rollback."""
    if target not in VALID_TARGETS:
        raise HotswapClientError(f"Invalid --target {target!r}; expected one of {VALID_TARGETS}")
    roles = ["prefill", "decode"] if target == "both" else [target]

    sdir = _session_dir(sessions_root, session_id)
    with _session_lock(sdir):
        session = _load_pd_session(sdir)
        if session.get("state") == STATE_FAILED:
            return EXIT_DIRTY_STATE, _with_failure_domain(
                {
                    "ok": False,
                    "action": "pd-apply",
                    "target": target,
                    "session_id": session_id,
                    "error": "session_failed_circuit_breaker",
                    "state": STATE_FAILED,
                    "consecutive_restart_failures": int(session.get("consecutive_restart_failures", 0)),
                },
                DOMAIN_AMBIGUOUS_DEVICE_DIRTY,
            )

        effective_hook = (restart_hook if restart_hook is not None else str(session.get("restart_hook") or "")).strip()
        effective_auto = bool(effective_hook) if auto is None else bool(auto)
        members = session["members"]
        code_roots = [Path(p) for p in session["code_roots"]]
        base_manifest = _load_pd_manifest(sdir)
        policy_mode: PolicyMode = session.get("policy_mode") or "fast_iter"

        classify_map, modules_payload, sync_plan, _ = _collect_multi_root_changes(code_roots, base_manifest)

        # Always enforce read-only repository & Python syntax prechecks before syncing or touching NPU.
        changed_abs = [
            Path(root_str) / rel
            for root_str, entries in sync_plan.items()
            for rel, _ in entries
        ]
        check_readonly_roots(session.get("readonly_roots"), changed_abs, run_cmd=run_cmd)
        precheck_python_syntax([(m["rel_path"], m["new_source"]) for m in modules_payload])

        if session.get("state") in ("DEGRADED", STATE_DIRTY):
            if effective_auto and effective_hook:
                return _execute_pd_inplace_restart(
                    sdir=sdir,
                    session=session,
                    target=target,
                    code_roots=code_roots,
                    sync_plan=sync_plan,
                    hook_cmd=effective_hook,
                    reason="dirty",
                    invalidate_compile_cache=False,
                    ready_timeout=ready_timeout,
                    rpc_timeout=rpc_timeout,
                    control_post=control_post,
                    run_cmd=run_cmd,
                    run_hook=run_hook,
                )
            return EXIT_DIRTY_STATE, _with_failure_domain(
                {
                    "ok": False,
                    "action": "pd-apply",
                    "target": target,
                    "session_id": session_id,
                    "error": "session_degraded_or_dirty",
                    "state": session.get("state"),
                    "auto_requested": effective_auto,
                    "restart_hook_configured": bool(effective_hook),
                },
                DOMAIN_AMBIGUOUS_DEVICE_DIRTY,
            )

        if not classify_map:
            return EXIT_OK, {
                "ok": True,
                "action": "pd-apply",
                "target": target,
                "session_id": session_id,
                "noop": True,
                "execution_mode": "noop",
                "cumulative_inplace_restarts": int(session.get("cumulative_inplace_restarts", 0)),
                "message": "No workspace changes detected across tracked code roots.",
            }

        # Step 1: Role-aware static classification with PD cold-restart guardrails.
        cls_by_role: dict[str, dict[str, Any]] = {}
        cold_reasons: list[str] = []
        for role in roles:
            exec_mode = str(members[role].get("execution_mode") or "aclgraph")
            eng = get_active_adapter()
            assert eng.classify_code_diff is not None
            cls_res = eng.classify_code_diff(
                classify_map,
                execution_mode=exec_mode,
                policy_mode=policy_mode,
                allow_cold=allow_cold,
                pd_mode=True,
            )
            cls_by_role[role] = cls_res.to_dict()
            if cls_res.tier == "cold_restart":
                cold_reasons.extend(f"[{role}] {r}" for r in cls_res.reasons)

        if cold_reasons and not allow_cold:
            invalidate_cache = any(bool(cls_by_role[r].get("invalidate_compile_cache")) for r in roles)
            if effective_auto and effective_hook:
                return _execute_pd_inplace_restart(
                    sdir=sdir,
                    session=session,
                    target=target,
                    code_roots=code_roots,
                    sync_plan=sync_plan,
                    hook_cmd=effective_hook,
                    reason="cold_restart",
                    invalidate_compile_cache=invalidate_cache,
                    ready_timeout=ready_timeout,
                    rpc_timeout=rpc_timeout,
                    control_post=control_post,
                    run_cmd=run_cmd,
                    run_hook=run_hook,
                )
            seq = _next_op_seq(session)
            _save_pd_session(sdir, session)
            receipt = _with_failure_domain(
                {
                    "ok": False,
                    "action": "pd-apply",
                    "target": target,
                    "session_id": session_id,
                    "op_seq": seq,
                    "tier": "cold_restart",
                    "auto_requested": effective_auto,
                    "restart_hook_configured": bool(effective_hook),
                    "reasons": cold_reasons,
                    "classification_by_role": cls_by_role,
                },
                DOMAIN_HOTSWAP_BOUNDARY,
            )
            _write_json_0600(sdir / f"pd-apply-{seq:04d}-receipt.json", receipt)
            return EXIT_POLICY_BLOCKED, receipt

        if not modules_payload:
            return EXIT_ERROR, _with_failure_domain(
                {
                    "ok": False,
                    "action": "pd-apply",
                    "target": target,
                    "error": "no_python_modules_to_hot_apply",
                    "classification_by_role": cls_by_role,
                },
                DOMAIN_HOTSWAP_BOUNDARY,
            )

        # Save baseline backups before syncing/applying so rollback is deterministic.
        _save_pre_apply_backups(sdir, sync_plan, base_manifest)

        # Step 2: Dual-node file sync (only when --decode-host is set and decode is targeted).
        decode_host = str(session.get("decode_host") or "")
        ssh_cmd = str(session.get("ssh_cmd") or "")
        sync_info: dict[str, Any] = {"synced": [], "deleted": []}
        if decode_host and "decode" in roles:
            sync_info = _sync_changes_to_decode_host(
                decode_host, ssh_cmd, sync_plan, run_cmd=run_cmd
            )

        # Step 3: Optional pre-apply cache flush on targeted members.
        flush_results: dict[str, Any] = {}
        if flush_cache:
            flush_results = _parallel_member_call(
                members,
                roles,
                {r: {"action": "flush_cache"} for r in roles},
                timeout=min(30.0, rpc_timeout),
                control_post=control_post,
            )

        # Step 4: Dispatch hot_code concurrently across targeted members.
        t0 = time.monotonic()
        payloads: dict[str, dict[str, Any]] = {}
        for role in roles:
            payloads[role] = {
                "action": "hot_code",
                "modules": [
                    {
                        "module": m["module"],
                        "filename": m["filename"],
                        "original_source": m["original_source"],
                        "new_source": m["new_source"],
                    }
                    for m in modules_payload
                ],
                "recapture_decode_graph": bool(cls_by_role[role]["recapture_decode_graph"]),
            }
        rpc_results = _parallel_member_call(
            members, roles, payloads, timeout=rpc_timeout, control_post=control_post
        )
        elapsed_ms = round((time.monotonic() - t0) * 1000.0, 2)

        verdicts: dict[str, tuple[bool, str]] = {
            r: _verify_member_response(r, members[r], rpc_results[r]) for r in roles
        }
        all_ok = all(ok for ok, _ in verdicts.values())
        seq = _next_op_seq(session)

        if all_ok:
            for role in roles:
                members[role]["generations"] = rpc_results[role].get("generations") or []
            dirty = sorted(set(session.get("dirty_roles") or []) | set(roles))
            session["dirty_roles"] = dirty
            session["code_applied_roles"] = sorted(set(session.get("code_applied_roles") or []) | set(roles))
            session["state"] = "PATCHED"
            session["consecutive_restart_failures"] = 0
            # Merge sync plan so later revert restores all uncommitted files.
            merged_plan: dict[str, list[tuple[str, bool]]] = {
                k: [(a, bool(b)) for a, b in v]
                for k, v in (session.get("last_sync_plan") or {}).items()
            }
            for rk, entries in sync_plan.items():
                cur_map = dict(merged_plan.get(rk) or [])
                for rel, is_del in entries:
                    cur_map[rel] = is_del
                merged_plan[rk] = sorted(cur_map.items())
            session["last_sync_plan"] = merged_plan
            eff_exec_mode = (
                "hot_graph"
                if any(bool(payloads[r]["recapture_decode_graph"]) for r in roles)
                else "hot_fast"
            )
            changed_lines = count_changed_lines(
                [(m["original_source"], m["new_source"]) for m in modules_payload]
            )
            audit_summary = record_hotswap_audit_event(
                session,
                op="code_apply",
                execution_mode=eff_exec_mode,
                files=[m["rel_path"] for m in modules_payload],
                changed_lines=changed_lines,
            )
            _save_pd_session(sdir, session)

            receipt = {
                "ok": True,
                "action": "pd-apply",
                "target": target,
                "session_id": session_id,
                "op_seq": seq,
                "execution_mode": eff_exec_mode,
                "cumulative_inplace_restarts": int(session.get("cumulative_inplace_restarts", 0)),
                "elapsed_ms": elapsed_ms,
                "audit_summary": audit_summary,
                "audit_warning": audit_summary["audit_warning"],
                "modules": [m["module"] for m in modules_payload],
                "sync": sync_info,
                "flush_cache": {r: bool(flush_results.get(r, {}).get("ok")) for r in roles} if flush_cache else {},
                "classification_by_role": cls_by_role,
                "member_results": {
                    r: {
                        "ok": True,
                        "rank_count": len(rpc_results[r].get("rank_results") or []),
                        "generations": rpc_results[r].get("generations") or [],
                        "recapture_decode_graph": payloads[r]["recapture_decode_graph"],
                    }
                    for r in roles
                },
            }
            _write_json_0600(sdir / f"pd-apply-{seq:04d}-receipt.json", receipt)
            return EXIT_OK, receipt

        # Step 5: 2PC atomic rollback — revert ANY member/endpoint that succeeded (or failed without
        # self-rollback) AND restore workspace/remote files to prevent P-new/D-old split-brain!
        already_rb = {
            r
            for r in roles
            if bool(rpc_results[r].get("rolled_back")) and bool(rpc_results[r].get("rollback_ok"))
        }
        skip_urls_by_role: dict[str, set[str]] = {}
        revert_roles: list[str] = []
        for r in roles:
            if r in already_rb or rpc_results[r].get("transport_error"):
                continue
            ep_res = rpc_results[r].get("endpoint_results")
            if isinstance(ep_res, list) and ep_res:
                skips = {
                    str(item["url"])
                    for item in ep_res
                    if item.get("transport_error")
                    or (bool(item.get("rolled_back")) and bool(item.get("rollback_ok")))
                }
                if len(skips) < len(_member_control_urls(members[r])):
                    if skips:
                        skip_urls_by_role[r] = skips
                    revert_roles.append(r)
            else:
                revert_roles.append(r)
        rb_rpc = _parallel_member_call(
            members,
            revert_roles,
            {r: {"action": "revert"} for r in revert_roles},
            timeout=rpc_timeout,
            control_post=control_post,
            skip_urls_by_role=skip_urls_by_role,
        )
        file_rb = _restore_files_from_git_or_snapshot(
            sdir,
            sync_plan,
            decode_host=decode_host if "decode" in roles else "",
            ssh_cmd=ssh_cmd,
            run_cmd=run_cmd,
        )
        rb_ok_by_role: dict[str, bool] = {}
        for r in roles:
            if r in already_rb:
                rb_ok_by_role[r] = True
                members[r]["generations"] = rpc_results[r].get("generations") or []
            elif r in rb_rpc:
                if r in skip_urls_by_role:
                    # Partial multi-endpoint revert: verify all reverted endpoints succeeded and
                    # no transport_error prevented any live endpoint from rolling back.
                    ep_res = rpc_results[r].get("endpoint_results") or []
                    had_transport = any(bool(item.get("transport_error")) for item in ep_res)
                    ok_r = bool(rb_rpc[r].get("ok")) and not had_transport
                else:
                    ok_r = _verify_member_response(r, members[r], rb_rpc[r])[0]
                rb_ok_by_role[r] = ok_r
                if ok_r:
                    members[r]["generations"] = rb_rpc[r].get("generations") or []
            else:
                rb_ok_by_role[r] = False
        all_rb_ok = bool(roles) and all(rb_ok_by_role.values())
        session["state"] = "IDLE" if (all_rb_ok and not (session.get("dirty_roles") or [])) else "DEGRADED"
        _save_pd_session(sdir, session)

        receipt = _with_failure_domain(
            {
                "ok": False,
                "action": "pd-apply",
                "target": target,
                "session_id": session_id,
                "op_seq": seq,
                "elapsed_ms": elapsed_ms,
                "split_brain_prevented": all_rb_ok,
                "verdicts": {r: {"ok": ok, "reason": msg} for r, (ok, msg) in verdicts.items()},
                "member_results": rpc_results,
                "rollback": {
                    "ok": all_rb_ok,
                    "reverted_roles": rb_ok_by_role,
                    "files": file_rb,
                },
            },
            DOMAIN_PATCH_CODE,
        )
        _write_json_0600(sdir / f"pd-apply-{seq:04d}-receipt.json", receipt)
        return EXIT_ERROR, receipt


def cmd_pd_config_apply(
    *,
    session_id: str,
    prefill_set: list[str] | None = None,
    decode_set: list[str] | None = None,
    sessions_root: Path = DEFAULT_SESSIONS_ROOT,
    rpc_timeout: float = DEFAULT_RPC_TIMEOUT,
    control_post: Callable[..., dict[str, Any]] = _control_post,
) -> tuple[int, dict[str, Any]]:
    """Apply split-side runtime/scheduler parameter hot-updates to P and/or D with 2PC rollback."""
    raw_by_role: dict[str, dict[str, Any]] = {}
    if prefill_set:
        eng = get_active_adapter()
        assert eng.parse_config_assignments is not None
        raw_by_role["prefill"] = eng.parse_config_assignments(prefill_set)
    if decode_set:
        eng = get_active_adapter()
        assert eng.parse_config_assignments is not None
        raw_by_role["decode"] = eng.parse_config_assignments(decode_set)
    if not raw_by_role:
        raise HotswapClientError("Provide at least one --prefill-set or --decode-set assignment")

    sdir = _session_dir(sessions_root, session_id)
    with _session_lock(sdir):
        session = _load_pd_session(sdir)
        members = session["members"]
        roles = [r for r in PD_ROLES if r in raw_by_role]

        cls_by_role: dict[str, dict[str, Any]] = {}
        payloads: dict[str, dict[str, Any]] = {}
        for role in roles:
            boot_limits = members[role].get("boot_limits") or {}
            exec_mode = str(members[role].get("execution_mode") or "aclgraph")
            eng = get_active_adapter()
            assert eng.classify_config_patch is not None
            cls_res = eng.classify_config_patch(
                raw_by_role[role], execution_mode=exec_mode, boot_limits=boot_limits
            )
            cls_by_role[role] = cls_res.to_dict()
            if cls_res.tier == CONFIG_TIER_COLD_RESTART:
                return EXIT_POLICY_BLOCKED, _with_failure_domain(
                    {
                        "ok": False,
                        "action": "pd-config-apply",
                        "role": role,
                        "tier": "cold_restart",
                        "classification_by_role": cls_by_role,
                    },
                    DOMAIN_HOTSWAP_BOUNDARY,
                )
            payloads[role] = {
                "action": "update_config",
                "worker_updates": cls_res.worker_updates,
                "scheduler_updates": cls_res.scheduler_updates,
                "api_server_updates": cls_res.api_server_updates,
                "recapture_decode_graph": bool(cls_res.recapture_decode_graph),
                "requires_quiesce": bool(cls_res.requires_quiesce),
            }

        rpc_results = _parallel_member_call(
            members, roles, payloads, timeout=rpc_timeout, control_post=control_post
        )
        verdicts = {r: _verify_member_response(r, members[r], rpc_results[r]) for r in roles}
        all_ok = all(ok for ok, _ in verdicts.values())
        seq = _next_op_seq(session)

        if all_ok:
            for r in roles:
                members[r]["generations"] = rpc_results[r].get("generations") or []
            session["dirty_roles"] = sorted(set(session.get("dirty_roles") or []) | set(roles))
            session["config_applied_roles"] = sorted(set(session.get("config_applied_roles") or []) | set(roles))
            session["state"] = "PATCHED"
            audit_summary = record_hotswap_audit_event(
                session,
                op="config_apply",
                execution_mode="config_apply",
                files=[],
                changed_lines=0,
            )
            _save_pd_session(sdir, session)
            receipt = {
                "ok": True,
                "action": "pd-config-apply",
                "session_id": session_id,
                "op_seq": seq,
                "roles": roles,
                "classification_by_role": cls_by_role,
                "audit_summary": audit_summary,
                "audit_warning": audit_summary["audit_warning"],
                "member_results": {
                    r: {
                        "ok": True,
                        "rank_count": len(rpc_results[r].get("rank_results") or []),
                        "generations": rpc_results[r].get("generations") or [],
                        "scheduler_results": rpc_results[r].get("scheduler_results"),
                    }
                    for r in roles
                },
            }
            _write_json_0600(sdir / f"pd-config-{seq:04d}-receipt.json", receipt)
            return EXIT_OK, receipt

        # Rollback any role or multi-port endpoint that succeeded
        skip_urls_by_role: dict[str, set[str]] = {}
        to_revert: list[str] = []
        for r in roles:
            if verdicts[r][0]:
                to_revert.append(r)
                continue
            ep_res = rpc_results[r].get("endpoint_results")
            if isinstance(ep_res, list) and any(bool(item.get("ok")) for item in ep_res):
                skips = {str(item["url"]) for item in ep_res if not bool(item.get("ok"))}
                if skips:
                    skip_urls_by_role[r] = skips
                to_revert.append(r)
        rb_rpc = _parallel_member_call(
            members,
            to_revert,
            {r: {"action": "revert"} for r in to_revert},
            timeout=rpc_timeout,
            control_post=control_post,
            skip_urls_by_role=skip_urls_by_role,
        )
        _save_pd_session(sdir, session)
        return EXIT_ERROR, _with_failure_domain(
            {
                "ok": False,
                "action": "pd-config-apply",
                "session_id": session_id,
                "op_seq": seq,
                "verdicts": {r: {"ok": ok, "reason": msg} for r, (ok, msg) in verdicts.items()},
                "member_results": rpc_results,
                "rollback": rb_rpc,
            },
            DOMAIN_PATCH_CODE,
        )


def cmd_pd_revert(
    *,
    session_id: str,
    target: str = "both",
    sessions_root: Path = DEFAULT_SESSIONS_ROOT,
    rpc_timeout: float = DEFAULT_RPC_TIMEOUT,
    control_post: Callable[..., dict[str, Any]] = _control_post,
    run_cmd: Callable[..., subprocess.CompletedProcess] | None = None,
) -> tuple[int, dict[str, Any]]:
    """Revert uncommitted hot patches on P/D members and restore tracked workspace files."""
    if target not in VALID_TARGETS:
        raise HotswapClientError(f"Invalid --target {target!r}; expected one of {VALID_TARGETS}")
    sdir = _session_dir(sessions_root, session_id)
    with _session_lock(sdir):
        session = _load_pd_session(sdir)
        members = session["members"]
        roles = ["prefill", "decode"] if target == "both" else [target]
        rpc_results = _parallel_member_call(
            members,
            roles,
            {r: {"action": "revert"} for r in roles},
            timeout=rpc_timeout,
            control_post=control_post,
        )
        verdicts = {r: _verify_member_response(r, members[r], rpc_results[r]) for r in roles}
        all_ok = all(ok for ok, _ in verdicts.values())

        last_plan = {
            k: [(a, bool(b)) for a, b in v]
            for k, v in (session.get("last_sync_plan") or {}).items()
        }
        file_rb = _restore_files_from_git_or_snapshot(
            sdir,
            last_plan,
            decode_host=str(session.get("decode_host") or "") if "decode" in roles else "",
            ssh_cmd=str(session.get("ssh_cmd") or ""),
            run_cmd=run_cmd,
        )
        for r in roles:
            if verdicts[r][0]:
                members[r]["generations"] = rpc_results[r].get("generations") or []
        remaining_dirty = [r for r in (session.get("dirty_roles") or []) if r not in roles]
        session["dirty_roles"] = remaining_dirty
        if not remaining_dirty and all_ok:
            session["state"] = "IDLE"
            session["last_sync_plan"] = {}
        seq = _next_op_seq(session)
        audit_summary = record_hotswap_audit_event(session, op="revert") if all_ok else build_hotswap_audit_summary(session)
        _save_pd_session(sdir, session)

        receipt = {
            "ok": all_ok,
            "action": "pd-revert",
            "target": target,
            "session_id": session_id,
            "op_seq": seq,
            "verdicts": {r: {"ok": ok, "reason": msg} for r, (ok, msg) in verdicts.items()},
            "files": file_rb,
            "audit_summary": audit_summary,
            "audit_warning": audit_summary["audit_warning"],
            "members": {
                r: {"generations": rpc_results[r].get("generations") or []}
                for r in roles
            },
        }
        _write_json_0600(sdir / f"pd-revert-{seq:04d}-receipt.json", receipt)
        return (EXIT_OK if all_ok else EXIT_ERROR), receipt


def cmd_pd_commit(
    *,
    session_id: str,
    target: str = "both",
    sessions_root: Path = DEFAULT_SESSIONS_ROOT,
    rpc_timeout: float = DEFAULT_RPC_TIMEOUT,
    control_post: Callable[..., dict[str, Any]] = _control_post,
) -> tuple[int, dict[str, Any]]:
    """Commit active patches across P/D members and advance the multi-root baseline manifest."""
    if target not in VALID_TARGETS:
        raise HotswapClientError(f"Invalid --target {target!r}; expected one of {VALID_TARGETS}")
    sdir = _session_dir(sessions_root, session_id)
    with _session_lock(sdir):
        session = _load_pd_session(sdir)
        members = session["members"]
        roles = ["prefill", "decode"] if target == "both" else [target]
        rpc_results = _parallel_member_call(
            members,
            roles,
            {r: {"action": "commit"} for r in roles},
            timeout=rpc_timeout,
            control_post=control_post,
        )
        verdicts = {r: _verify_member_response(r, members[r], rpc_results[r]) for r in roles}
        all_ok = all(ok for ok, _ in verdicts.values())
        seq = _next_op_seq(session)

        code_applied_before = set(session.get("code_applied_roles") or [])
        config_applied_before = set(session.get("config_applied_roles") or [])
        last_sync_before = dict(session.get("last_sync_plan") or {})
        committed_file_hashes: dict[str, str] = {}

        if all_ok:
            code_roots = [Path(p) for p in session["code_roots"]]
            new_manifest = {str(r): _scan_workspace_hashes(r) for r in code_roots}
            for rk, entries in last_sync_before.items():
                root_hashes = new_manifest.get(rk) or {}
                for rel, is_del in entries:
                    if not is_del and rel in root_hashes:
                        committed_file_hashes[f"{rk}:{rel}"] = root_hashes[rel]
            _save_pd_manifest(sdir, new_manifest)
            # Clear stale pre-apply backups now that baseline has moved forward.
            snap_dir = sdir / "pd-pre-apply-backups"
            if snap_dir.is_dir():
                for item in sorted(snap_dir.rglob("*"), reverse=True):
                    if item.is_file():
                        item.unlink()
                    elif item.is_dir():
                        try:
                            item.rmdir()
                        except OSError:
                            pass
            for r in roles:
                members[r]["generations"] = rpc_results[r].get("generations") or []
            session["dirty_roles"] = [r for r in (session.get("dirty_roles") or []) if r not in roles]
            session["code_applied_roles"] = [r for r in sorted(code_applied_before) if r not in roles]
            session["config_applied_roles"] = [r for r in sorted(config_applied_before) if r not in roles]
            session["last_sync_plan"] = {}
            session["state"] = "IDLE"
            audit_summary = record_hotswap_audit_event(session, op="commit")
            _save_pd_session(sdir, session)
        else:
            audit_summary = build_hotswap_audit_summary(session)

        role_modes = {r: str(members[r].get("execution_mode") or "eager").lower() for r in roles}
        any_compiled_graph = any(
            bool((members[r].get("mode_info") or {}).get("compiled_graph_active", False))
            or bool((members[r].get("mode_info") or {}).get("enable_torch_compile", False))
            or bool((members[r].get("mode_info") or {}).get("enable_npugraph_ex", False))
            or role_modes[r] in {"npugraph_ex", "torch_compile", "compiled_graph"}
            for r in roles
        )
        effective_mode = "compiled_graph" if any_compiled_graph else (
            "npu_graph" if any(m in {"npu_graph", "aclgraph", "cudagraph"} for m in role_modes.values()) else "eager"
        )
        has_code_role = bool(code_applied_before & set(roles))
        has_config_role = bool(config_applied_before & set(roles))
        total_ranks = sum(int(members[r].get("rank_count") or len(members[r].get("generations") or []) or 0) for r in roles)
        attestation = build_archival_attestation(
            execution_mode=effective_mode,
            enable_torch_compile=any_compiled_graph,
            session_health="clean" if all_ok else "dirty",
            stats_frozen=all_ok,
            config_only_apply=bool(has_config_role and not has_code_role),
            workspace_drift_files=[],
            code_files_sha256=committed_file_hashes,
            rank_count=total_ranks,
            generation_consensus=all_ok,
        )
        attestation["member_execution_modes"] = role_modes

        receipt = {
            "ok": all_ok,
            "action": "pd-commit",
            "target": target,
            "session_id": session_id,
            "op_seq": seq,
            "archivable_milestone_eligible": attestation["eligible"],
            "archival_attestation": attestation,
            "verdicts": {r: {"ok": ok, "reason": msg} for r, (ok, msg) in verdicts.items()},
            "audit_summary": audit_summary,
            "audit_warning": audit_summary["audit_warning"],
            "members": {
                r: {"generations": rpc_results[r].get("generations") or []}
                for r in roles
            },
        }
        _write_json_0600(sdir / f"pd-commit-{seq:04d}-receipt.json", receipt)
        return (EXIT_OK if all_ok else EXIT_ERROR), receipt


def _run_pd_shell_step(
    cmd: list[str],
    *,
    run_cmd: Callable[..., subprocess.CompletedProcess] | None = None,
) -> tuple[bool, dict[str, Any]]:
    runner = run_cmd or (lambda c, **kw: subprocess.run(c, capture_output=True, text=True, check=False))
    t0 = time.monotonic()
    res = runner(cmd, check=False)
    elapsed = round(time.monotonic() - t0, 4)
    rc = int(getattr(res, "returncode", 0))
    return rc == 0, {
        "returncode": rc,
        "stdout": getattr(res, "stdout", ""),
        "stderr": getattr(res, "stderr", ""),
        "elapsed_s": elapsed,
    }


def cmd_pd_iter(
    *,
    session_id: str,
    target: str = "both",
    sessions_root: Path = DEFAULT_SESSIONS_ROOT,
    smoke_cmd: list[str] | None = None,
    bench_cmd: list[str] | None = None,
    allow_cold: bool = False,
    auto: bool | None = None,
    restart_hook: str | None = None,
    ready_timeout: int = 300,
    flush_cache: bool = True,
    rpc_timeout: float = DEFAULT_RPC_TIMEOUT,
    commit_on_pass: bool = True,
    revert_on_fail: bool = True,
    control_post: Callable[..., dict[str, Any]] = _control_post,
    run_cmd: Callable[..., subprocess.CompletedProcess] | None = None,
    run_hook: Callable[..., Any] | None = None,
) -> tuple[int, dict[str, Any]]:
    """One-shot transactional PD iteration: pd-apply (--auto) -> smoke/bench -> pd-commit (or auto pd-revert)."""
    t_start = time.monotonic()
    rc_ap, out_ap = cmd_pd_apply(
        session_id=session_id,
        target=target,
        sessions_root=sessions_root,
        allow_cold=allow_cold,
        auto=auto,
        restart_hook=restart_hook,
        ready_timeout=ready_timeout,
        flush_cache=flush_cache,
        rpc_timeout=rpc_timeout,
        control_post=control_post,
        run_cmd=run_cmd,
        run_hook=run_hook,
    )
    if rc_ap != EXIT_OK:
        return rc_ap, {
            "ok": False,
            "action": "pd-iter",
            "target": target,
            "session_id": session_id,
            "stage": "apply",
            "committed": False,
            "reverted": False,
            "execution_mode": out_ap.get("execution_mode"),
            "audit_summary": out_ap.get("audit_summary"),
            "audit_warning": out_ap.get("audit_warning"),
            "apply": out_ap,
            "elapsed_ms": round((time.monotonic() - t_start) * 1000.0, 2),
        }

    if out_ap.get("noop"):
        return EXIT_OK, {
            "ok": True,
            "action": "pd-iter",
            "target": target,
            "session_id": session_id,
            "stage": "noop",
            "noop": True,
            "committed": False,
            "reverted": False,
            "execution_mode": "noop",
            "audit_summary": out_ap.get("audit_summary"),
            "audit_warning": out_ap.get("audit_warning"),
            "apply": out_ap,
            "elapsed_ms": round((time.monotonic() - t_start) * 1000.0, 2),
        }

    restarted = bool(out_ap.get("restarted_in_place"))
    smoke_out: dict[str, Any] | None = None
    bench_out: dict[str, Any] | None = None

    def _fail_and_maybe_revert(stage: str) -> tuple[int, dict[str, Any]]:
        out_rev: dict[str, Any] | None = None
        reverted = False
        if revert_on_fail and not restarted:
            rc_rev, out_rev = cmd_pd_revert(
                session_id=session_id,
                target=target,
                sessions_root=sessions_root,
                rpc_timeout=rpc_timeout,
                control_post=control_post,
                run_cmd=run_cmd,
            )
            reverted = rc_rev == EXIT_OK
        latest_audit = (out_rev or {}).get("audit_summary") or out_ap.get("audit_summary")
        latest_warn = (
            out_rev.get("audit_warning")
            if isinstance(out_rev, dict) and "audit_warning" in out_rev
            else out_ap.get("audit_warning")
        )
        return EXIT_ERROR, _with_failure_domain(
            {
                "ok": False,
                "action": "pd-iter",
                "target": target,
                "session_id": session_id,
                "stage": stage,
                "committed": restarted,
                "reverted": reverted,
                "execution_mode": out_ap.get("execution_mode"),
                "audit_summary": latest_audit,
                "audit_warning": latest_warn,
                "apply": out_ap,
                "smoke": smoke_out,
                "benchmark": bench_out,
                "revert": out_rev,
                "elapsed_ms": round((time.monotonic() - t_start) * 1000.0, 2),
            },
            DOMAIN_PATCH_CODE,
        )

    if smoke_cmd:
        smoke_ok, smoke_out = _run_pd_shell_step(smoke_cmd, run_cmd=run_cmd)
        if not smoke_ok:
            return _fail_and_maybe_revert("smoke")

    if bench_cmd:
        bench_ok, bench_out = _run_pd_shell_step(bench_cmd, run_cmd=run_cmd)
        if not bench_ok:
            return _fail_and_maybe_revert("benchmark")

    if restarted:
        return EXIT_OK, {
            "ok": True,
            "action": "pd-iter",
            "target": target,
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
            "elapsed_ms": round((time.monotonic() - t_start) * 1000.0, 2),
        }

    if not commit_on_pass:
        return EXIT_OK, {
            "ok": True,
            "action": "pd-iter",
            "target": target,
            "session_id": session_id,
            "stage": "verified",
            "committed": False,
            "reverted": False,
            "execution_mode": out_ap.get("execution_mode"),
            "audit_summary": out_ap.get("audit_summary"),
            "audit_warning": out_ap.get("audit_warning"),
            "apply": out_ap,
            "smoke": smoke_out,
            "benchmark": bench_out,
            "elapsed_ms": round((time.monotonic() - t_start) * 1000.0, 2),
        }

    rc_cm, out_cm = cmd_pd_commit(
        session_id=session_id,
        target=target,
        sessions_root=sessions_root,
        rpc_timeout=rpc_timeout,
        control_post=control_post,
    )
    return rc_cm, {
        "ok": rc_cm == EXIT_OK,
        "action": "pd-iter",
        "target": target,
        "session_id": session_id,
        "stage": "commit",
        "committed": rc_cm == EXIT_OK,
        "reverted": False,
        "execution_mode": out_ap.get("execution_mode"),
        "audit_summary": out_cm.get("audit_summary") or out_ap.get("audit_summary"),
        "audit_warning": (
            out_cm.get("audit_warning")
            if "audit_warning" in out_cm
            else out_ap.get("audit_warning")
        ),
        "apply": out_ap,
        "smoke": smoke_out,
        "benchmark": bench_out,
        "commit": out_cm,
        "elapsed_ms": round((time.monotonic() - t_start) * 1000.0, 2),
    }
