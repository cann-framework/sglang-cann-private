"""Zero-intrusion SGLang Scheduler / Worker control extension and RPC bridge.

Architecture (strictly T-14 gated by ``MA_HOTSWAP_ENABLE=1``):
1. Uses SGLang's native ``RpcReqInput`` / ``RpcReqOutput`` control-plane channel
   with reserved method name ``"__ma_control__"`` so:
   - ``TokenizerManager.rpc_communicator`` fans out to every DP rank;
   - ``DataParallelController`` dispatches to every active DP worker;
   - ``SchedulerRequestReceiver`` broadcasts across every TP/EP/CP/PP rank;
   - ``Scheduler._process_input_request`` preserves PP verdict aggregation.
2. Hooks ``sglang.srt.managers.scheduler.Scheduler.handle_rpc_request`` via a
   lightweight ``sys.meta_path`` import hook (installed by ``sitecustomize.py``
   only when ``MA_HOTSWAP_ENABLE=1``). Any non-``__ma_control__`` RPC delegates
   directly to the original ``handle_rpc_request``.
3. Inside every Scheduler rank (which owns ``tp_worker.model_runner`` AND
   ``draft_worker`` in the same process):
   - Executes AST hot-code rebinding via ``sglang.srt.hotswap.ast_rebind`` (including
     ``BaseFusedOp._forward_method`` + ``_compiled_native`` rebinding and
     ``sglang.kernels`` singleton scanning);
   - Executes 6-step NPU Graph safe cleanup + recapture via
     ``sglang_hotswap.npu_graph`` when ``recapture_decode_graph=True``;
   - Executes Phase 1+2 hot config updates (``SchedulerInternalStateController``,
     ``Scheduler`` dynamic knobs + ``runtime_context.override()``, ``envs.*``,
     ``set_fused_op_backend()``, and NPU graph reconfiguration) with exact
     rollback snapshots;
   - Aggregates per-rank results across TP/EP/CP ranks via SGLang's native
     ``control_request_all_gather_object`` and returns JSON-encoded
     ``RpcReqOutput`` per DP rank.
"""

from __future__ import annotations

import importlib
import importlib.abc
import importlib.machinery
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
from typing import Any

from sglang.srt.hotswap.ast_rebind import (
    advance_pending_generation,
    apply_hot_code_batch,
    commit_active_patches,
    commit_generation,
    freeze_stats,
    get_generation,
    get_stats,
    has_pending_uncommitted,
    register_module_prefixes,
    reset_stats,
    revert_active_patches,
    revert_generation_to_committed,
)
from sglang.srt.hotswap.adapter import register_sglang_rebind_hooks
from sglang.srt.hotswap.extensions.dspark import (
    read_env_bool as _read_env_bool,
    read_env_float as _read_env_float,
    read_live_simulate_acc_len as _read_live_simulate_acc_len,
    set_sglang_env as _set_sglang_env,
    sync_simulate_acc_len_runtime as _sync_simulate_acc_len_runtime,
)
from sglang.srt.hotswap.npu_graph import (
    check_sglang_graph_capabilities,
    clear_and_recapture_sglang_graphs,
    detect_execution_mode,
    reconfigure_sglang_decode_graphs,
    uses_captured_graphs,
)

MA_HOTSWAP_ENABLE_ENV = "MA_HOTSWAP_ENABLE"
MA_RPC_METHOD = "__ma_control__"
_SCHEDULER_MODULE = "sglang.srt.managers.scheduler"
_PATCHED_FLAG = "_ma_sglang_scheduler_hook_installed"

register_sglang_rebind_hooks()


def _scheduler_rank(scheduler: Any) -> int:
    for attr in ("tp_rank", "rank", "global_rank", "local_rank"):
        val = getattr(scheduler, attr, None)
        if isinstance(val, int):
            return val
    tp_worker = getattr(scheduler, "tp_worker", None)
    if tp_worker is not None:
        for attr in ("tp_rank", "rank", "gpu_id"):
            val = getattr(tp_worker, attr, None)
            if isinstance(val, int):
                return val
    try:
        from sglang.srt.runtime_context import get_parallel

        par = get_parallel()
        for attr in ("tp_rank", "rank", "global_rank"):
            val = getattr(par, attr, None)
            if isinstance(val, int):
                return val
        tp_group = getattr(par, "tp_group", None)
        if tp_group is not None:
            for attr in ("rank_in_group", "rank"):
                val = getattr(tp_group, attr, None)
                if isinstance(val, int):
                    return val
    except Exception:
        pass
    try:
        import torch.distributed as dist

        if dist.is_available() and dist.is_initialized():
            return int(dist.get_rank())
    except Exception:
        pass
    return 0


def _scheduler_dp_rank(scheduler: Any) -> int:
    for attr in ("dp_rank", "attn_dp_rank"):
        val = getattr(scheduler, attr, None)
        if isinstance(val, int):
            return val
    try:
        from sglang.srt.runtime_context import get_parallel

        par = get_parallel()
        for attr in ("dp_rank", "attn_dp_rank"):
            val = getattr(par, attr, None)
            if isinstance(val, int):
                return val
    except Exception:
        pass
    return 0


def _model_roots(scheduler: Any) -> list[Any]:
    roots: list[Any] = []
    tp_worker = getattr(scheduler, "tp_worker", None)
    if tp_worker is not None:
        mr = getattr(tp_worker, "model_runner", None)
        if mr is not None:
            for attr in ("model", "draft_model", "speculator"):
                obj = getattr(mr, attr, None)
                if obj is not None:
                    roots.append(obj)
        mr_list = getattr(tp_worker, "model_runner_list", None)
        if isinstance(mr_list, (list, tuple)):
            for item in mr_list:
                m = getattr(item, "model", None)
                if m is not None:
                    roots.append(m)
    draft_worker = getattr(scheduler, "draft_worker", None)
    if draft_worker is not None:
        dmr = getattr(draft_worker, "model_runner", None)
        if dmr is not None and getattr(dmr, "model", None) is not None:
            roots.append(dmr.model)
        if getattr(draft_worker, "draft_model", None) is not None:
            roots.append(draft_worker.draft_model)
    # Also include loaded sglang.kernels module singletons (BaseFusedOp instances).
    for mod_name, mod in list(sys.modules.items()):
        if mod is not None and (mod_name == "sglang.kernels" or mod_name.startswith("sglang.kernels.")):
            for val in getattr(mod, "__dict__", {}).values():
                if hasattr(val, "_forward_method"):
                    roots.append(val)
    return roots


def _safe_git_sha(path_str: str | None) -> str | None:
    if not path_str:
        return None
    try:
        p = Path(path_str).resolve()
    except OSError:
        return None
    for parent in (p, *p.parents):
        if (parent / ".git").exists():
            try:
                return subprocess.check_output(
                    ["git", "-C", str(parent), "rev-parse", "--short=12", "HEAD"],
                    text=True,
                    stderr=subprocess.DEVNULL,
                    timeout=5,
                ).strip()
            except Exception:
                return None
    return None


def _collect_module_roots() -> dict[str, dict[str, Any]]:
    """Report real loaded package paths & (st_dev, st_ino) for Preflight alignment."""
    roots: dict[str, dict[str, Any]] = {}
    for pkg in ("sglang", "sgl_kernel_npu"):
        mod = sys.modules.get(pkg)
        if mod is None:
            continue
        mod_file = getattr(mod, "__file__", None)
        if not mod_file:
            continue
        try:
            resolved = Path(mod_file).resolve()
            pkg_dir = resolved.parent
            repo_dir = pkg_dir.parent
            st = os.stat(pkg_dir)
            roots[pkg] = {
                "file": str(resolved),
                "package_dir": str(pkg_dir),
                "repo_dir": str(repo_dir),
                "package_dev_ino": [st.st_dev, st.st_ino],
                "git_sha": _safe_git_sha(str(pkg_dir)),
            }
        except OSError:
            roots[pkg] = {"file": str(mod_file)}
    return roots


def _read_boot_limits(scheduler: Any) -> dict[str, Any]:
    server_args = getattr(scheduler, "server_args", None)
    max_running = getattr(scheduler, "max_running_requests", None)
    if max_running is None and server_args is not None:
        max_running = getattr(server_args, "max_running_requests", None)
    max_prefill = getattr(scheduler, "max_prefill_tokens", None)
    if max_prefill is None and server_args is not None:
        max_prefill = getattr(server_args, "max_prefill_tokens", None)
    chunked_prefill = getattr(scheduler, "chunked_prefill_size", None)
    if chunked_prefill is None and server_args is not None:
        chunked_prefill = getattr(server_args, "chunked_prefill_size", None)
    max_bs = getattr(server_args, "cuda_graph_max_bs", None) if server_args is not None else None
    return {
        "max_running_requests": int(max_running) if isinstance(max_running, int) else None,
        "max_prefill_tokens": int(max_prefill) if isinstance(max_prefill, int) else None,
        "chunked_prefill_size": int(chunked_prefill) if isinstance(chunked_prefill, int) else None,
        "max_cuda_graph_bs": int(max_bs) if isinstance(max_bs, int) else None,
    }


def _read_live_disable_cuda_graph(scheduler: Any, server_args: Any) -> bool:
    try:
        from sglang.srt.runtime_context import get_exec

        exec_graph = getattr(get_exec(), "graph", None)
        if exec_graph is not None:
            if bool(getattr(exec_graph, "disable_cuda_graph", False)):
                return True
            cg_cfg = getattr(exec_graph, "cuda_graph_config", None)
            dec_cfg = getattr(cg_cfg, "decode", None) if cg_cfg is not None else None
            backend = getattr(dec_cfg, "backend", None) if dec_cfg is not None else None
            if backend is not None and str(backend).lower().endswith("disabled"):
                return True
            if dec_cfg is not None:
                return False
    except Exception:
        pass
    return bool(getattr(server_args, "disable_cuda_graph", False) if server_args else False)


def _read_live_decode_bs(scheduler: Any, server_args: Any) -> list[int]:
    try:
        from sglang.srt.runtime_context import get_exec

        exec_graph = getattr(get_exec(), "graph", None)
        cg_cfg = getattr(exec_graph, "cuda_graph_config", None) if exec_graph is not None else None
        dec_cfg = getattr(cg_cfg, "decode", None) if cg_cfg is not None else None
        bs = getattr(dec_cfg, "bs", None) if dec_cfg is not None else None
        if bs:
            return list(bs)
    except Exception:
        pass
    if server_args is None:
        return []
    return list(
        getattr(server_args, "cuda_graph_bs", None)
        or getattr(server_args, "cuda_graph_bs_decode", None)
        or []
    )


def _read_config_snapshot(scheduler: Any) -> dict[str, Any]:
    server_args = getattr(scheduler, "server_args", None)
    snap: dict[str, Any] = {
        "scheduler.max_running_requests_cap": getattr(
            scheduler,
            "max_running_requests_cap",
            getattr(scheduler, "max_running_requests", None),
        ),
        "scheduler.chunked_prefill_size": getattr(
            scheduler,
            "chunked_prefill_size",
            getattr(server_args, "chunked_prefill_size", None) if server_args else None,
        ),
        "scheduler.max_prefill_tokens": getattr(
            scheduler,
            "max_prefill_tokens",
            getattr(server_args, "max_prefill_tokens", None) if server_args else None,
        ),
        "scheduler.schedule_conservativeness": getattr(
            scheduler,
            "schedule_conservativeness",
            getattr(server_args, "schedule_conservativeness", None) if server_args else None,
        ),
        "scheduler.prefill_round_robin_balance": getattr(
            server_args, "prefill_round_robin_balance", None
        )
        if server_args
        else None,
        "scheduler.pp_max_micro_batch_size": getattr(
            scheduler, "pp_max_micro_batch_size", None
        ),
        "worker.disable_cuda_graph": _read_live_disable_cuda_graph(scheduler, server_args),
        "worker.cuda_graph_bs_decode": _read_live_decode_bs(scheduler, server_args),
        "env.SGLANG_NPU_USE_MULTI_STREAM": os.environ.get("SGLANG_NPU_USE_MULTI_STREAM"),
        "env.SGLANG_ENABLE_SHARED_EXPERT_OVERLAP": os.environ.get("SGLANG_ENABLE_SHARED_EXPERT_OVERLAP"),
        "env.SGLANG_SIMULATE_ACC_LEN": _read_live_simulate_acc_len(scheduler),
        "env.SGLANG_SIMULATE_ROUND_ROBIN_EXPERTS": _read_env_bool("SGLANG_SIMULATE_ROUND_ROBIN_EXPERTS", False),
    }
    return snap


def _apply_config_values(
    scheduler: Any,
    updates: dict[str, Any],
    *,
    _graph_imports: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Apply validated SGLang hot config updates to Scheduler, runtime_context, envs, and NPU graphs."""
    internal_state_dict: dict[str, Any] = {}
    context_overrides: dict[str, Any] = {}
    need_graph_reconfig = False
    new_disable_cg: bool | None = None
    new_decode_bs: list[int] | None = None
    need_recapture = False
    need_flush_cache = False

    for key, val in updates.items():
        if key == "scheduler.max_running_requests_cap":
            internal_state_dict["max_running_requests_cap"] = val
            if hasattr(scheduler, "max_running_requests_cap"):
                scheduler.max_running_requests_cap = val
            elif hasattr(scheduler, "max_running_requests") and val is not None:
                scheduler.max_running_requests = int(val)
        elif key == "scheduler.pp_max_micro_batch_size":
            internal_state_dict["pp_max_micro_batch_size"] = val
        elif key == "scheduler.speculative_accept_threshold_single":
            internal_state_dict["speculative_accept_threshold_single"] = val
        elif key == "scheduler.speculative_accept_threshold_acc":
            internal_state_dict["speculative_accept_threshold_acc"] = val
        elif key == "scheduler.dspark_force_budget_frac":
            internal_state_dict["dspark_force_budget_frac"] = val
        elif key == "scheduler.chunked_prefill_size":
            ival = int(val)
            if hasattr(scheduler, "chunked_prefill_size"):
                scheduler.chunked_prefill_size = ival
            context_overrides["chunked_prefill_size"] = ival
        elif key == "scheduler.max_prefill_tokens":
            ival = int(val)
            if hasattr(scheduler, "max_prefill_tokens"):
                scheduler.max_prefill_tokens = ival
            context_overrides["max_prefill_tokens"] = ival
        elif key == "scheduler.schedule_conservativeness":
            fval = float(val)
            if hasattr(scheduler, "schedule_conservativeness"):
                scheduler.schedule_conservativeness = fval
            context_overrides["schedule_conservativeness"] = fval
        elif key == "scheduler.prefill_round_robin_balance":
            bval = bool(val)
            if hasattr(scheduler, "prefill_round_robin_balance"):
                scheduler.prefill_round_robin_balance = bval
            context_overrides["prefill_round_robin_balance"] = bval
        elif key == "worker.disable_cuda_graph":
            need_graph_reconfig = True
            new_disable_cg = bool(val)
        elif key == "worker.cuda_graph_bs_decode":
            need_graph_reconfig = True
            new_decode_bs = list(val)
        elif key == "worker.fused_op_backend":
            try:
                from sglang.kernels import fused_op as fused_op_mod

                backend_enum = getattr(fused_op_mod, "KernelBackend", None)
                setter = getattr(fused_op_mod, "set_fused_op_backend", None)
                if callable(setter):
                    target = (
                        None
                        if str(val).lower() == "auto"
                        else (getattr(backend_enum, str(val).upper(), val) if backend_enum else val)
                    )
                    setter(target)
            except ImportError:
                pass
            if uses_captured_graphs(scheduler):
                need_recapture = True
        elif key == "env.SGLANG_SIMULATE_ACC_LEN":
            _sync_simulate_acc_len_runtime(scheduler, val)
            need_flush_cache = True
            if uses_captured_graphs(scheduler):
                need_recapture = True
        elif key == "env.SGLANG_SIMULATE_ROUND_ROBIN_EXPERTS":
            bval = bool(val)
            if bval and _read_env_bool("SGLANG_SIMULATE_UNIFORM_EXPERTS", False):
                raise ValueError(
                    "SGLANG_SIMULATE_UNIFORM_EXPERTS and SGLANG_SIMULATE_ROUND_ROBIN_EXPERTS "
                    "are mutually exclusive."
                )
            _set_sglang_env("SGLANG_SIMULATE_ROUND_ROBIN_EXPERTS", bval)
            need_flush_cache = True
            if uses_captured_graphs(scheduler):
                need_recapture = True
        elif key.startswith("env."):
            env_name = key[len("env.") :]
            _set_sglang_env(env_name, val)
            if uses_captured_graphs(scheduler):
                need_recapture = True
        elif key.startswith("api_server."):
            # Handled at TokenizerManager / HTTP layer as well; safe no-op on Scheduler.
            pass
        else:
            raise ValueError(f"Unsupported SGLang hot-config key: {key}")

    # Apply native SchedulerInternalStateController updates when present.
    if internal_state_dict:
        ctrl = getattr(scheduler, "internal_state", None)
        if ctrl is not None and callable(getattr(ctrl, "set_internal_state", None)):
            try:
                from sglang.srt.managers.io_struct import SetInternalStateReq

                ctrl.set_internal_state(SetInternalStateReq(server_args=internal_state_dict))
            except Exception:
                for ik, iv in internal_state_dict.items():
                    if hasattr(scheduler, ik):
                        setattr(scheduler, ik, iv)
        else:
            for ik, iv in internal_state_dict.items():
                if hasattr(scheduler, ik):
                    setattr(scheduler, ik, iv)

    # Propagate to SGLang runtime_context if loaded.
    if context_overrides:
        try:
            from sglang.srt.runtime_context import get_context

            ctx = get_context()
            if ctx is not None and callable(getattr(ctx, "override", None)):
                ctx.override("ma_hotswap", **context_overrides)
        except Exception:
            pass

    graph_res: dict[str, Any] = {"graph_restored": "not_touched", "recaptured": False}
    if need_graph_reconfig:
        graph_res = reconfigure_sglang_decode_graphs(
            scheduler,
            disable_cuda_graph=new_disable_cg,
            decode_bs=new_decode_bs,
            _imports=_graph_imports,
        )
    elif need_recapture:
        graph_res = clear_and_recapture_sglang_graphs(scheduler, _imports=_graph_imports)

    cache_flushed = False
    if need_flush_cache:
        flush_fn = getattr(scheduler, "flush_cache", None)
        if callable(flush_fn):
            try:
                flushed = flush_fn()
                cache_flushed = True if flushed is None else bool(flushed)
            except Exception:
                cache_flushed = False

    return {
        "config": _read_config_snapshot(scheduler),
        "graph": graph_res,
        "cache_flushed": cache_flushed,
    }


def _ensure_config_state(scheduler: Any) -> dict[str, Any]:
    state = getattr(scheduler, "_ma_config_state", None)
    if not isinstance(state, dict):
        state = {
            "before_snapshot": None,
            "generation": 0,
            "committed_generation": 0,
            "graph_touched": False,
        }
        setattr(scheduler, "_ma_config_state", state)
    return state


def execute_rank_action(
    scheduler: Any,
    action: str,
    payload: dict[str, Any] | None = None,
    *,
    _graph_imports: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute one ``/ma/control`` action on a single SGLang Scheduler rank."""
    data = payload or {}
    rank = _scheduler_rank(scheduler)
    dp_rank = _scheduler_dp_rank(scheduler)
    instance_id = os.environ.get("MA_INSTANCE_ID", "")
    t0 = time.monotonic()

    try:
        if action == "ping":
            mode_info = detect_execution_mode(scheduler)
            caps = check_sglang_graph_capabilities(scheduler, _imports=_graph_imports)
            return {
                "ok": True,
                "rank": rank,
                "dp_rank": dp_rank,
                "pid": os.getpid(),
                "instance_id": instance_id,
                "generation": get_generation(),
                "has_pending_uncommitted": has_pending_uncommitted(),
                "capabilities": caps,
                "boot_limits": _read_boot_limits(scheduler),
                "module_roots": _collect_module_roots(),
                "env_matrix": {
                    "SOC_VERSION": os.environ.get("SOC_VERSION"),
                    "ASCEND_TOOLKIT_HOME": os.environ.get("ASCEND_TOOLKIT_HOME"),
                    "HCCL_OP_EXPANSION_MODE": os.environ.get("HCCL_OP_EXPANSION_MODE"),
                    "PYTHONNOUSERSITE": os.environ.get("PYTHONNOUSERSITE"),
                },
                **mode_info,
                "elapsed_s": round(time.monotonic() - t0, 4),
            }

        if action == "reset_stats":
            reset_stats()
            return {"ok": True, "rank": rank, "dp_rank": dp_rank, "generation": get_generation()}

        if action == "freeze_stats":
            frozen = freeze_stats()
            stats_map = frozen if isinstance(frozen, dict) else get_stats()
            return {
                "ok": True,
                "rank": rank,
                "dp_rank": dp_rank,
                "generation": get_generation(),
                "unwrapped_count": frozen.get("unwrapped_count", 0) if isinstance(frozen, dict) else int(frozen or 0),
                "call_counts": stats_map,
                "stats": stats_map,
            }

        if action == "get_stats":
            stats_map = get_stats()
            return {
                "ok": True,
                "rank": rank,
                "dp_rank": dp_rank,
                "generation": get_generation(),
                "call_counts": stats_map,
                "stats": stats_map,
            }

        if action == "operator_probe":
            probe_mod = data.get("module_name")
            probe_sym = data.get("symbol")
            found = False
            if isinstance(probe_mod, str) and probe_mod in sys.modules:
                mod_obj = sys.modules[probe_mod]
                found = hasattr(mod_obj, str(probe_sym)) if probe_sym else True
            return {
                "ok": True,
                "rank": rank,
                "dp_rank": dp_rank,
                "module_loaded": isinstance(probe_mod, str) and probe_mod in sys.modules,
                "symbol_present": found,
                "generation": get_generation(),
            }

        if action == "hot_code":
            raw_modules = data.get("modules") or []
            modules_payload = [
                {
                    "module": m.get("module") or m.get("module_name"),
                    "new_source": m["new_source"],
                    "original_source": m.get("original_source", m.get("orig_source")),
                    "filename": m.get("filename") or m.get("file_path"),
                }
                for m in raw_modules
            ]
            recapture = bool(data.get("recapture_decode_graph", False))
            roots = _model_roots(scheduler)
            try:
                batch_res = apply_hot_code_batch(modules_payload, model_roots=roots)
            except Exception as exc:
                return {
                    "ok": False,
                    "rank": rank,
                    "dp_rank": dp_rank,
                    "stage": "ast_rebind",
                    "error_type": type(exc).__name__,
                    "error": f"{type(exc).__name__}: {exc}",
                    "generation": get_generation(),
                    "code_restored": True,
                    "graph_restored": "not_touched",
                }

            capture_counts: dict[str, int] = {}
            graph_info: dict[str, Any] = {"recaptured": False, "graph_restored": "not_touched"}
            if recapture and uses_captured_graphs(scheduler):
                try:
                    graph_info = clear_and_recapture_sglang_graphs(scheduler, _imports=_graph_imports)
                    capture_counts = graph_info.get("capture_call_counts") or {}
                    setattr(scheduler, "_ma_last_hot_code_touched_graph", True)
                except Exception as exc:
                    # Automatic in-rank rollback if graph recapture fails!
                    code_rev = revert_active_patches()
                    graph_restored = "failed"
                    try:
                        rb_g = clear_and_recapture_sglang_graphs(scheduler, _imports=_graph_imports)
                        if rb_g.get("ok"):
                            graph_restored = "recaptured"
                    except Exception:
                        graph_restored = "failed"
                    revert_generation_to_committed()
                    return {
                        "ok": False,
                        "rank": rank,
                        "dp_rank": dp_rank,
                        "stage": "npu_graph_recapture",
                        "error_type": type(exc).__name__,
                        "error": f"NPU graph recapture failed: {type(exc).__name__}: {exc}",
                        "traceback": traceback.format_exc(),
                        "generation": get_generation(),
                        "code_restored": bool(code_rev.get("ok", True)) if isinstance(code_rev, dict) else True,
                        "graph_restored": graph_restored,
                    }
            else:
                setattr(scheduler, "_ma_last_hot_code_touched_graph", False)

            gen = int(batch_res.get("generation", get_generation()))
            return {
                "ok": True,
                "rank": rank,
                "dp_rank": dp_rank,
                "instance_id": instance_id,
                "generation": gen,
                "rebound_symbols": batch_res.get("rebound_symbols") or [],
                "custom_op_rebinds": batch_res.get("custom_op_rebinds", 0),
                "recaptured": bool(graph_info.get("recaptured")),
                "capture_call_counts": capture_counts,
                "graph_info": graph_info,
                "elapsed_s": round(time.monotonic() - t0, 4),
            }

        if action == "get_config":
            cfg_state = _ensure_config_state(scheduler)
            return {
                "ok": True,
                "rank": rank,
                "dp_rank": dp_rank,
                "generation": get_generation(),
                "config_generation": cfg_state["generation"],
                "config": _read_config_snapshot(scheduler),
            }

        if action == "update_config":
            updates: dict[str, Any] = {}
            for bucket in ("updates", "worker_updates", "scheduler_updates", "api_server_updates"):
                part = data.get(bucket)
                if isinstance(part, dict):
                    updates.update(part)
            cfg_state = _ensure_config_state(scheduler)
            created_snapshot = cfg_state["before_snapshot"] is None
            if created_snapshot:
                cfg_state["before_snapshot"] = _read_config_snapshot(scheduler)
            try:
                res = _apply_config_values(scheduler, updates, _graph_imports=_graph_imports)
                if res["graph"].get("recaptured"):
                    cfg_state["graph_touched"] = True
                cfg_state["generation"] += 1
                gen = advance_pending_generation()
                return {
                    "ok": True,
                    "rank": rank,
                    "dp_rank": dp_rank,
                    "instance_id": instance_id,
                    "generation": gen,
                    "config_generation": cfg_state["generation"],
                    "config": res["config"],
                    "recaptured": bool(res["graph"].get("recaptured")),
                    "cache_flushed": bool(res.get("cache_flushed", False)),
                    "elapsed_s": round(time.monotonic() - t0, 4),
                }
            except Exception as exc:
                # Roll back only keys whose runtime value actually diverged from before_snapshot.
                rb_ok = False
                graph_restored = "not_touched"
                before = cfg_state.get("before_snapshot")
                if isinstance(before, dict):
                    try:
                        cur = _read_config_snapshot(scheduler)
                        rb_updates = {k: before[k] for k in updates if k in before and cur.get(k) != before[k]}
                        if rb_updates:
                            rb_res = _apply_config_values(scheduler, rb_updates, _graph_imports=_graph_imports)
                            graph_restored = rb_res["graph"].get("graph_restored", "not_touched")
                        rb_ok = True
                        if created_snapshot:
                            cfg_state["before_snapshot"] = None
                    except Exception:
                        rb_ok = False
                        graph_restored = "failed"
                return {
                    "ok": False,
                    "rank": rank,
                    "dp_rank": dp_rank,
                    "error": f"update_config failed: {type(exc).__name__}: {exc}",
                    "generation": get_generation(),
                    "code_restored": rb_ok,
                    "graph_restored": graph_restored,
                }

        if action == "revert":
            code_restored = True
            graph_restored = "not_touched"
            need_graph_restore = bool(getattr(scheduler, "_ma_last_hot_code_touched_graph", False))
            if has_pending_uncommitted():
                rev = revert_active_patches()
                code_restored = bool(rev.get("ok", True)) if isinstance(rev, dict) else True

            cfg_state = _ensure_config_state(scheduler)
            if isinstance(cfg_state.get("before_snapshot"), dict):
                before = cfg_state["before_snapshot"]
                cur = _read_config_snapshot(scheduler)
                diff_back = {k: before[k] for k in before if cur.get(k) != before[k]}
                if diff_back:
                    rb_res = _apply_config_values(scheduler, diff_back, _graph_imports=_graph_imports)
                    graph_restored = rb_res["graph"].get("graph_restored", graph_restored)
                cfg_state["before_snapshot"] = None
                cfg_state["generation"] = cfg_state["committed_generation"]
                if cfg_state.get("graph_touched"):
                    need_graph_restore = True
                cfg_state["graph_touched"] = False

            if need_graph_restore and uses_captured_graphs(scheduler) and graph_restored != "recaptured":
                try:
                    rb_g = clear_and_recapture_sglang_graphs(scheduler, _imports=_graph_imports)
                    graph_restored = "recaptured" if rb_g.get("ok") else "failed"
                except Exception:
                    graph_restored = "failed"

            setattr(scheduler, "_ma_last_hot_code_touched_graph", False)
            gen = revert_generation_to_committed()
            return {
                "ok": code_restored and graph_restored != "failed",
                "rank": rank,
                "dp_rank": dp_rank,
                "instance_id": instance_id,
                "generation": gen,
                "code_restored": code_restored,
                "graph_restored": graph_restored,
                "elapsed_s": round(time.monotonic() - t0, 4),
            }

        if action == "commit":
            commit_active_patches()
            gen = commit_generation()
            cfg_state = _ensure_config_state(scheduler)
            cfg_state["before_snapshot"] = None
            cfg_state["committed_generation"] = cfg_state["generation"]
            cfg_state["graph_touched"] = False
            setattr(scheduler, "_ma_last_hot_code_touched_graph", False)
            return {
                "ok": True,
                "rank": rank,
                "dp_rank": dp_rank,
                "instance_id": instance_id,
                "generation": gen,
                "elapsed_s": round(time.monotonic() - t0, 4),
            }

        return {
            "ok": False,
            "rank": rank,
            "dp_rank": dp_rank,
            "error": f"Unknown SGLang rank action: {action!r}",
            "generation": get_generation(),
        }
    except Exception as exc:
        return {
            "ok": False,
            "rank": rank,
            "dp_rank": dp_rank,
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
            "generation": get_generation(),
            "code_restored": False,
            "graph_restored": "failed",
        }


def _gather_rank_results(scheduler: Any, local_result: dict[str, Any]) -> list[dict[str, Any]]:
    """Aggregate rank results across all TP/EP/CP ranks in this DP group."""
    try:
        from sglang.srt.managers.scheduler import control_request_all_gather_object

        gathered = control_request_all_gather_object(local_result)
        if isinstance(gathered, list) and gathered:
            return gathered
    except Exception:
        pass
    try:
        from sglang.srt.runtime_context import get_parallel

        tp_group = get_parallel().tp_group
        if tp_group is not None and getattr(tp_group, "world_size", 1) > 1:
            import torch.distributed as dist

            out = [None] * tp_group.world_size
            dist.all_gather_object(out, local_result, group=tp_group.cpu_group)
            return [x for x in out if isinstance(x, dict)]
    except Exception:
        pass
    return [local_result]


def _patch_scheduler_module(mod: Any) -> None:
    if getattr(mod, _PATCHED_FLAG, False):
        return
    sched_cls = getattr(mod, "Scheduler", None)
    if sched_cls is None:
        return
    orig_handle = getattr(sched_cls, "handle_rpc_request", None)
    if not callable(orig_handle):
        return

    def _ma_handle_rpc_request(self: Any, recv_req: Any) -> Any:
        if getattr(recv_req, "method", None) != MA_RPC_METHOD:
            return orig_handle(self, recv_req)

        params = getattr(recv_req, "parameters", None) or {}
        action = str(params.get("action", ""))
        payload_raw = params.get("payload_json") or "{}"
        try:
            payload = json.loads(payload_raw) if isinstance(payload_raw, str) else dict(payload_raw)
        except Exception:
            payload = {}

        local_res = execute_rank_action(self, action, payload)
        gathered = _gather_rank_results(self, local_res)
        all_ok = all(bool(r.get("ok")) for r in gathered)
        envelope = {
            "dp_rank": _scheduler_dp_rank(self),
            "rank_results": gathered,
        }
        from sglang.srt.managers.io_struct import RpcReqOutput

        out = RpcReqOutput(success=all_ok, message=json.dumps(envelope, ensure_ascii=False))
        # On SGLang v1.0.0, Scheduler diverts RpcReqOutput to `ipc_channels.recv_from_rpc`
        # instead of `send_control_output`; always send via `send_control_output` when that
        # legacy socket attribute exists so TokenizerManager's FanOutCommunicator receives it.
        ipc_ch = getattr(self, "ipc_channels", None)
        if ipc_ch is not None and hasattr(ipc_ch, "recv_from_rpc"):
            send_ctrl = getattr(self, "send_control_output", None)
            if callable(send_ctrl):
                send_ctrl(out, recv_req)
                return None
        return out

    setattr(sched_cls, "handle_rpc_request", _ma_handle_rpc_request)
    setattr(mod, _PATCHED_FLAG, True)


class _SchedulerHookFinder(importlib.abc.MetaPathFinder):
    """Non-intrusive import hook patching ``Scheduler.handle_rpc_request`` when loaded."""

    _ma_hook_name = "sglang_scheduler_hook"

    def __init__(self) -> None:
        self._in_find = False

    def find_spec(self, fullname: str, path: Any, target: Any = None) -> Any:
        if fullname != _SCHEDULER_MODULE or self._in_find:
            return None
        self._in_find = True
        try:
            for finder in list(sys.meta_path):
                if finder is self or getattr(finder, "_ma_hook_name", None):
                    continue
                find_spec = getattr(finder, "find_spec", None)
                if not callable(find_spec):
                    continue
                spec = find_spec(fullname, path, target)
                if spec is not None and spec.loader is not None:
                    orig_loader = spec.loader
                    if not getattr(orig_loader, "_ma_wrapped", False):
                        orig_exec = orig_loader.exec_module

                        def _wrapped_exec(module: Any, _orig=orig_exec) -> None:
                            _orig(module)
                            _patch_scheduler_module(module)

                        orig_loader.exec_module = _wrapped_exec  # type: ignore[method-assign]
                        orig_loader._ma_wrapped = True  # type: ignore[attr-defined]
                    return spec
            return None
        finally:
            self._in_find = False


def install_scheduler_hook(*, force: bool = False) -> bool:
    """Install SGLang Scheduler RPC hook (strictly gated by ``MA_HOTSWAP_ENABLE=1``)."""
    if not force and os.environ.get(MA_HOTSWAP_ENABLE_ENV, "").strip() != "1":
        return False
    existing = sys.modules.get(_SCHEDULER_MODULE)
    if existing is not None:
        _patch_scheduler_module(existing)
    if not any(getattr(f, "_ma_hook_name", None) == _SchedulerHookFinder._ma_hook_name for f in sys.meta_path):
        sys.meta_path.insert(0, _SchedulerHookFinder())
    return True


def _ensure_rpc_communicator(tokenizer_manager: Any) -> Any:
    """Return ``tokenizer_manager.rpc_communicator``, lazily wiring it on SGLang 1.0 releases."""
    comm = getattr(tokenizer_manager, "rpc_communicator", None)
    if comm is not None:
        return comm
    from sglang.srt.managers.communicator import FanOutCommunicator
    from sglang.srt.managers.io_struct import RpcReqOutput
    from sglang.srt.utils.common import TypeBasedDispatcher

    try:
        from sglang.srt.runtime_context import get_parallel

        fan_out = int(get_parallel().num_dp_ranks)
    except Exception:
        sargs = getattr(tokenizer_manager, "server_args", None)
        fan_out = int(getattr(sargs, "dp_size", 1) or 1)
    comm = FanOutCommunicator(tokenizer_manager._dispatch_to_scheduler, fan_out, "queueing")
    setattr(tokenizer_manager, "rpc_communicator", comm)
    by_type = getattr(tokenizer_manager, "_control_communicator_by_type", None)
    if isinstance(by_type, dict):
        by_type[RpcReqOutput] = comm
    tokenizer_manager._result_dispatcher += TypeBasedDispatcher([(RpcReqOutput, comm.handle_recv)])
    return comm


async def dispatch_control_via_tokenizer(
    tokenizer_manager: Any,
    action: str,
    payload: dict[str, Any] | None = None,
    *,
    pause_for_mutation: bool = False,
) -> dict[str, Any]:
    """Dispatch a ``/ma/control`` action from HTTP layer to all DP x TP/EP/PP ranks."""
    from sglang.srt.managers.io_struct import RpcReqInput

    paused = False
    try:
        if pause_for_mutation:
            pause_fn = getattr(tokenizer_manager, "pause_generation", None)
            if callable(pause_fn):
                try:
                    from sglang.srt.managers.io_struct import PauseGenerationReqInput

                    await pause_fn(PauseGenerationReqInput(mode="in_place"))
                    paused = True
                except Exception:
                    paused = False

        if hasattr(tokenizer_manager, "auto_create_handle_loop"):
            tokenizer_manager.auto_create_handle_loop()

        rpc_req = RpcReqInput(
            method=MA_RPC_METHOD,
            parameters={
                "action": action,
                "payload_json": json.dumps(payload or {}, ensure_ascii=False),
            },
        )
        comm = _ensure_rpc_communicator(tokenizer_manager)
        raw_results = await comm(rpc_req)

        rank_results: list[dict[str, Any]] = []
        parse_errors: list[str] = []
        for item in raw_results or []:
            msg = getattr(item, "message", "")
            try:
                env = json.loads(msg) if msg else {}
                rr = env.get("rank_results")
                if isinstance(rr, list):
                    rank_results.extend(rr)
                else:
                    parse_errors.append(f"Unexpected RPC envelope: {msg[:200]}")
            except Exception as exc:
                parse_errors.append(f"Failed to decode rank RPC reply ({exc}): {msg[:200]}")

        all_ok = bool(rank_results) and not parse_errors and all(bool(r.get("ok")) for r in rank_results)
        gens = [r.get("generation") for r in rank_results if isinstance(r, dict)]
        out: dict[str, Any] = {
            "ok": all_ok,
            "action": action,
            "instance_id": os.environ.get("MA_INSTANCE_ID", ""),
            "rank_count": len(rank_results),
            "generations": gens,
            "rank_results": rank_results,
        }
        if parse_errors:
            out["error"] = "; ".join(parse_errors)
        elif not all_ok:
            errs = [str(r.get("error")) for r in rank_results if not r.get("ok") and r.get("error")]
            out["error"] = "; ".join(dict.fromkeys(errs)) or f"{action} failed on one or more ranks"
        return out
    finally:
        if paused:
            cont_fn = getattr(tokenizer_manager, "continue_generation", None)
            if callable(cont_fn):
                try:
                    from sglang.srt.managers.io_struct import ContinueGenerationReqInput

                    await cont_fn(ContinueGenerationReqInput())
                except Exception:
                    pass
