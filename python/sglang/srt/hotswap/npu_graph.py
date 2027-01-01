"""SGLang Ascend NPU Graph 6-step safe release/recapture engine and Fail-Closed gate.

Handles all SGLang NPU graph execution surfaces:
1. Decode NPU Graph (``NPUCudaGraphBackend`` — backend-private ``_pool`` +
   ``_update_executor`` + ``_rebind_fence``; released via ``release_decode_cuda_graph``
   and recaptured via ``ModelRunner.init_decode_cuda_graph`` / ``recapture_decode_cuda_graph``).
2. Prefill Breakable NPU Graph (``BreakableNPUGraphBackend`` — uses the global
   graph memory pool; mainline ``init_prefill_cuda_graph()`` does NOT call
   ``prefill_runner.backend.cleanup()``, so we explicitly clean it up and reset
   the global graph memory pool before recapturing).
3. Speculative Draft Worker graph runners (``scheduler.draft_worker.cuda_graph_runner``
   and optional draft-extend graph runner).
4. ``--enable-torch-compile`` (``npugraph_ex``) in-process Dynamo cache invalidation
   via ``torch._dynamo.reset()`` before recapture (T-04 in-process variant).
5. ``freeze_gc`` safety: unfreezes GC between ``cleanup()`` and recapture so
   ``NPUGraph`` / backend reference cycles are actually freed before re-allocating
   device graph pools (preventing NPUCachingAllocator ``use_count > 0`` / OOM).
6. Never uses ``release_memory_occupation`` / ``TorchMemorySaverAdapter`` (which
   only unmaps physical VMM pages and raises NotImplementedError on NPU BCG).
"""

from __future__ import annotations

import gc
import time
from typing import Any

from sglang.srt.hotswap.ast_rebind import snapshot_and_reset_stats
from sglang.srt.hotswap.engine_adapter import GraphCapabilityError


class SGLangGraphCapabilityError(GraphCapabilityError):
    """Raised when required SGLang NPU graph recapture APIs are absent (Fail-Closed)."""


def _load_sglang_graph_imports(overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """Lazily import SGLang / torch / torch_npu helpers; supports DI for L1 tests."""
    if overrides is not None:
        return dict(overrides)

    loaded: dict[str, Any] = {}
    try:
        from sglang.srt.model_executor.model_runner_components.cuda_graph_setup import (
            release_decode_cuda_graph,
        )

        loaded["release_decode_cuda_graph"] = release_decode_cuda_graph
    except Exception:
        loaded["release_decode_cuda_graph"] = None

    try:
        from sglang.srt.model_executor.runner_utils.pool import (
            set_global_graph_memory_pool,
        )

        loaded["set_global_graph_memory_pool"] = set_global_graph_memory_pool
    except Exception:
        loaded["set_global_graph_memory_pool"] = None

    try:
        import torch  # type: ignore

        loaded["torch"] = torch
    except Exception:
        loaded["torch"] = None

    try:
        import torch_npu  # type: ignore

        loaded["torch_npu"] = torch_npu
    except Exception:
        loaded["torch_npu"] = None

    return loaded


def _get_model_runner(scheduler: Any) -> Any:
    tp_worker = getattr(scheduler, "tp_worker", None)
    if tp_worker is None:
        return None
    return getattr(tp_worker, "model_runner", None)


def _is_graph_runner_active(runner_obj: Any) -> bool:
    if runner_obj is None:
        return False
    cls_name = type(runner_obj).__name__.lower()
    if "eager" in cls_name:
        return False
    backend = getattr(runner_obj, "backend", None)
    if backend is not None:
        return True
    if hasattr(runner_obj, "graphs") or hasattr(runner_obj, "_graphs"):
        return True
    return "graph" in cls_name


def uses_captured_graphs(scheduler: Any) -> bool:
    """True when decode, prefill, or draft NPU/CUDA graphs are active."""
    mr = _get_model_runner(scheduler)
    if mr is None:
        return False
    if _is_graph_runner_active(getattr(mr, "decode_cuda_graph_runner", None)):
        return True
    if _is_graph_runner_active(getattr(mr, "prefill_cuda_graph_runner", None)):
        return True
    draft_worker = getattr(scheduler, "draft_worker", None)
    if draft_worker is not None:
        for attr in ("cuda_graph_runner", "draft_extend_cuda_graph_runner", "decode_cuda_graph_runner"):
            if _is_graph_runner_active(getattr(draft_worker, attr, None)):
                return True
    return False


def detect_execution_mode(scheduler: Any) -> dict[str, Any]:
    """Introspect live SGLang execution mode (eager / npu_graph / npugraph_ex)."""
    server_args = getattr(scheduler, "server_args", None)
    mr = _get_model_runner(scheduler)
    decode_runner = getattr(mr, "decode_cuda_graph_runner", None) if mr is not None else None
    prefill_runner = getattr(mr, "prefill_cuda_graph_runner", None) if mr is not None else None
    draft_worker = getattr(scheduler, "draft_worker", None)

    decode_active = _is_graph_runner_active(decode_runner)
    prefill_active = _is_graph_runner_active(prefill_runner)
    enable_torch_compile = bool(getattr(server_args, "enable_torch_compile", False))

    if enable_torch_compile and (decode_active or prefill_active):
        execution_mode = "npugraph_ex"
        compilation_mode = "TORCH_COMPILE"
    elif decode_active or prefill_active:
        execution_mode = "npu_graph"
        compilation_mode = "NONE"
    else:
        execution_mode = "eager"
        compilation_mode = "NONE"

    decode_backend_cls = (
        type(getattr(decode_runner, "backend", None)).__name__
        if decode_active and getattr(decode_runner, "backend", None) is not None
        else None
    )
    prefill_backend_cls = (
        type(getattr(prefill_runner, "backend", None)).__name__
        if prefill_active and getattr(prefill_runner, "backend", None) is not None
        else None
    )

    graph_managers: list[str] = []
    if decode_active:
        graph_managers.append(f"decode:{type(decode_runner).__name__}({decode_backend_cls})")
    if prefill_active:
        graph_managers.append(f"prefill:{type(prefill_runner).__name__}({prefill_backend_cls})")
    if draft_worker is not None:
        for attr in ("cuda_graph_runner", "draft_extend_cuda_graph_runner"):
            dr = getattr(draft_worker, attr, None)
            if _is_graph_runner_active(dr):
                graph_managers.append(f"draft.{attr}:{type(dr).__name__}")

    return {
        "engine": "sglang",
        "execution_mode": execution_mode,
        "compilation_mode": compilation_mode,
        "enable_torch_compile": enable_torch_compile,
        "enable_npugraph_ex": enable_torch_compile,
        "compiled_graph_active": enable_torch_compile,
        "decode_graph_active": decode_active,
        "prefill_graph_active": prefill_active,
        "decode_graph_backend": decode_backend_cls,
        "prefill_graph_backend": prefill_backend_cls,
        "has_breakable_wrapper": bool(prefill_backend_cls and "breakable" in prefill_backend_cls.lower()),
        "has_draft_worker": draft_worker is not None,
        "runner_class": type(mr).__name__ if mr is not None else None,
        "graph_managers": graph_managers,
        "disaggregation_mode": str(getattr(server_args, "disaggregation_mode", "null") or "null"),
        "tp_size": int(getattr(server_args, "tp_size", 1) or 1),
        "dp_size": int(getattr(server_args, "dp_size", 1) or 1),
        "ep_size": int(getattr(server_args, "ep_size", 1) or 1),
        "pp_size": int(getattr(server_args, "pp_size", 1) or 1),
    }


def check_sglang_graph_capabilities(
    scheduler: Any,
    *,
    _imports: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Fail-Closed capability probe called on ``ma_ping`` (T-13/T-21)."""
    imp = _load_sglang_graph_imports(_imports)
    mr = _get_model_runner(scheduler)
    mode_info = detect_execution_mode(scheduler)
    missing: list[str] = []

    if mr is None:
        missing.append("scheduler.tp_worker.model_runner")
    elif mode_info["decode_graph_active"]:
        has_recap = callable(getattr(mr, "recapture_decode_cuda_graph", None)) or callable(
            getattr(mr, "init_decode_cuda_graph", None)
        )
        if not has_recap:
            missing.append("ModelRunner.init_decode_cuda_graph/recapture_decode_cuda_graph")
        decode_runner = getattr(mr, "decode_cuda_graph_runner", None)
        backend = getattr(decode_runner, "backend", None)
        if backend is None or not callable(getattr(backend, "cleanup", None)):
            if imp.get("release_decode_cuda_graph") is None:
                missing.append("decode_runner.backend.cleanup or release_decode_cuda_graph")

    if mr is not None and mode_info["prefill_graph_active"]:
        if not callable(getattr(mr, "init_prefill_cuda_graph", None)):
            missing.append("ModelRunner.init_prefill_cuda_graph")
        prefill_runner = getattr(mr, "prefill_cuda_graph_runner", None)
        pbackend = getattr(prefill_runner, "backend", None)
        if pbackend is None or not callable(getattr(pbackend, "cleanup", None)):
            missing.append("prefill_runner.backend.cleanup")

    return {
        "compatible": len(missing) == 0,
        "missing": missing,
        "engine": "sglang",
        "execution_mode": mode_info["execution_mode"],
        "decode_graph_active": mode_info["decode_graph_active"],
        "prefill_graph_active": mode_info["prefill_graph_active"],
        "has_recapture_decode_api": bool(mr is not None and callable(getattr(mr, "recapture_decode_cuda_graph", None))),
        "has_init_decode_api": bool(mr is not None and callable(getattr(mr, "init_decode_cuda_graph", None))),
        "has_init_prefill_api": bool(mr is not None and callable(getattr(mr, "init_prefill_cuda_graph", None))),
        "has_release_helper": imp.get("release_decode_cuda_graph") is not None,
        "has_global_pool_reset": imp.get("set_global_graph_memory_pool") is not None,
    }


def _sync_and_empty_cache(torch_mod: Any, torch_npu_mod: Any) -> None:
    if torch_npu_mod is not None and hasattr(torch_npu_mod, "npu"):
        try:
            torch_npu_mod.npu.synchronize()
        except Exception:
            pass
    elif torch_mod is not None and hasattr(torch_mod, "npu"):
        try:
            torch_mod.npu.synchronize()
        except Exception:
            pass
    elif torch_mod is not None and hasattr(torch_mod, "cuda") and torch_mod.cuda.is_available():
        try:
            torch_mod.cuda.synchronize()
        except Exception:
            pass

    if torch_npu_mod is not None and hasattr(torch_npu_mod, "npu"):
        try:
            torch_npu_mod.npu.empty_cache()
        except Exception:
            pass
    elif torch_mod is not None and hasattr(torch_mod, "npu"):
        try:
            torch_mod.npu.empty_cache()
        except Exception:
            pass
    elif torch_mod is not None and hasattr(torch_mod, "cuda") and torch_mod.cuda.is_available():
        try:
            torch_mod.cuda.empty_cache()
        except Exception:
            pass


def invalidate_inprocess_compile_cache(torch_mod: Any = None) -> bool:
    """Clear in-process ``torch._dynamo`` / ``npugraph_ex`` cache before recapture."""
    if torch_mod is None:
        try:
            import torch as torch_mod  # type: ignore
        except Exception:
            return False
    dynamo = getattr(torch_mod, "_dynamo", None)
    if dynamo is not None and callable(getattr(dynamo, "reset", None)):
        dynamo.reset()
        return True
    return False


def _cleanup_runner(runner_obj: Any, *, eager_fallback: Any = None, release_fn: Any = None) -> bool:
    if not _is_graph_runner_active(runner_obj):
        return False
    backend = getattr(runner_obj, "backend", None)
    if backend is not None and callable(getattr(backend, "cleanup", None)):
        backend.cleanup()
        return True
    if callable(getattr(runner_obj, "cleanup", None)):
        runner_obj.cleanup()
        return True
    if callable(release_fn) and eager_fallback is not None:
        try:
            release_fn(decode_runner=runner_obj, eager_runner=eager_fallback)
        except TypeError:
            release_fn(runner_obj, eager_fallback)
        return True
    return False


def clear_and_recapture_sglang_graphs(
    scheduler: Any,
    *,
    recapture_decode: bool = True,
    recapture_prefill: bool = True,
    recapture_draft: bool = True,
    _imports: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute SGLang NPU Graph 6-step safe cleanup + recapture on a Scheduler rank.

    Returns a structured dict including ``capture_call_counts`` (Stage-1 probe counts
    harvested immediately after recapture for T-03 two-phase verification).
    """
    t0 = time.monotonic()
    imp = _load_sglang_graph_imports(_imports)
    torch_mod = imp.get("torch")
    torch_npu_mod = imp.get("torch_npu")
    release_decode_fn = imp.get("release_decode_cuda_graph")
    reset_global_pool_fn = imp.get("set_global_graph_memory_pool")

    mr = _get_model_runner(scheduler)
    if mr is None:
        raise SGLangGraphCapabilityError("scheduler.tp_worker.model_runner is None")

    mode_info = detect_execution_mode(scheduler)
    had_decode = mode_info["decode_graph_active"]
    had_prefill = mode_info["prefill_graph_active"]
    draft_worker = getattr(scheduler, "draft_worker", None)
    had_draft = bool(
        draft_worker is not None
        and any(
            _is_graph_runner_active(getattr(draft_worker, a, None))
            for a in ("cuda_graph_runner", "draft_extend_cuda_graph_runner")
        )
    )

    if not (had_decode or had_prefill or had_draft):
        return {
            "ok": True,
            "recaptured": False,
            "graph_restored": "not_touched",
            "capture_call_counts": {},
            "elapsed_s": round(time.monotonic() - t0, 4),
        }

    # Step 1: Synchronize device before releasing any NPU graph handles.
    _sync_and_empty_cache(torch_mod, torch_npu_mod)

    # Step 2: Explicitly release Decode, Prefill (BCG), and Draft graph runners.
    released: list[str] = []
    eager_runner = getattr(mr, "eager_runner", None)

    if had_decode and recapture_decode:
        _cleanup_runner(
            getattr(mr, "decode_cuda_graph_runner", None),
            eager_fallback=eager_runner,
            release_fn=release_decode_fn,
        )
        mr.decode_cuda_graph_runner = None
        released.append("decode")

    if had_prefill and recapture_prefill:
        _cleanup_runner(getattr(mr, "prefill_cuda_graph_runner", None))
        mr.prefill_cuda_graph_runner = None
        released.append("prefill")

    if had_draft and recapture_draft and draft_worker is not None:
        for attr in ("cuda_graph_runner", "draft_extend_cuda_graph_runner"):
            dr = getattr(draft_worker, attr, None)
            if _is_graph_runner_active(dr):
                _cleanup_runner(dr)
                setattr(draft_worker, attr, None)
                released.append(f"draft.{attr}")

    # Step 3: Reset global graph memory pool (required for BreakableNPUGraphBackend),
    # unfreeze GC if frozen, collect reference cycles, and empty NPU cache.
    if callable(reset_global_pool_fn):
        reset_global_pool_fn(None)

    gc_was_frozen = bool(getattr(gc, "get_freeze_count", lambda: 0)())
    if gc_was_frozen and hasattr(gc, "unfreeze"):
        gc.unfreeze()
    gc.collect()
    _sync_and_empty_cache(torch_mod, torch_npu_mod)

    # Step 4: If torch.compile / npugraph_ex is active, reset Dynamo cache so
    # patched Python methods are retraced instead of replaying stale guards.
    dynamo_reset = False
    if mode_info["enable_torch_compile"]:
        dynamo_reset = invalidate_inprocess_compile_cache(torch_mod)

    # Reset probe counters right before capture so Stage-1 counts measure capture cleanly.
    snapshot_and_reset_stats()

    # Step 5: Recapture Decode, Prefill, and Draft graphs cleanly.
    recaptured_targets: list[str] = []
    if had_decode and recapture_decode:
        if callable(getattr(mr, "init_decode_cuda_graph", None)):
            mr.init_decode_cuda_graph()
        elif callable(getattr(mr, "recapture_decode_cuda_graph", None)):
            mr.recapture_decode_cuda_graph()
        else:
            raise SGLangGraphCapabilityError("ModelRunner missing init_decode_cuda_graph/recapture_decode_cuda_graph")
        recaptured_targets.append("decode")

    if had_prefill and recapture_prefill:
        if callable(getattr(mr, "init_prefill_cuda_graph", None)):
            mr.init_prefill_cuda_graph()
            recaptured_targets.append("prefill")
        else:
            raise SGLangGraphCapabilityError("ModelRunner missing init_prefill_cuda_graph")

    if had_draft and recapture_draft and draft_worker is not None:
        if callable(getattr(draft_worker, "init_cuda_graphs", None)):
            draft_worker.init_cuda_graphs()
            recaptured_targets.append("draft")

    _sync_and_empty_cache(torch_mod, torch_npu_mod)
    if gc_was_frozen and hasattr(gc, "freeze"):
        gc.freeze()

    # Step 6 (Stage 1): Harvest capture-time hit counts for T-03 two-phase probe.
    capture_call_counts = snapshot_and_reset_stats()

    return {
        "ok": True,
        "recaptured": bool(recaptured_targets),
        "graph_restored": "recaptured" if recaptured_targets else "not_touched",
        "released": released,
        "recaptured_targets": recaptured_targets,
        "dynamo_reset": dynamo_reset,
        "capture_call_counts": capture_call_counts,
        "elapsed_s": round(time.monotonic() - t0, 4),
    }


def reconfigure_sglang_decode_graphs(
    scheduler: Any,
    *,
    disable_cuda_graph: bool | None = None,
    decode_bs: list[int] | None = None,
    _imports: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Reconfigure decode NPU graph enablement or batch-size list at runtime."""
    t0 = time.monotonic()
    imp = _load_sglang_graph_imports(_imports)
    torch_mod = imp.get("torch")
    torch_npu_mod = imp.get("torch_npu")
    release_decode_fn = imp.get("release_decode_cuda_graph")

    mr = _get_model_runner(scheduler)
    server_args = getattr(scheduler, "server_args", None)
    if mr is None or server_args is None:
        raise SGLangGraphCapabilityError("scheduler missing model_runner or server_args")

    if disable_cuda_graph is not None:
        want_disable = bool(disable_cuda_graph)
        try:
            from sglang.srt.runtime_context import get_context, get_exec

            ctx = get_context()
            if ctx is not None and callable(getattr(ctx, "override", None)):
                ctx.override("ma_hotswap", disable_cuda_graph=want_disable)
            exec_cfg = get_exec()
            graph_cfg = getattr(getattr(exec_cfg, "graph", None), "cuda_graph_config", None)
            decode_cfg = getattr(graph_cfg, "decode", None) if graph_cfg is not None else None
            if decode_cfg is not None and hasattr(decode_cfg, "backend"):
                from sglang.srt.arg_groups.fields.exec_ import Backend  # type: ignore

                cur_backend = decode_cfg.backend
                if want_disable:
                    if cur_backend != Backend.DISABLED:
                        setattr(mr, "_ma_prev_decode_backend", cur_backend)
                    decode_cfg.backend = Backend.DISABLED
                else:
                    prev = getattr(mr, "_ma_prev_decode_backend", None)
                    decode_cfg.backend = prev if (prev is not None and prev != Backend.DISABLED) else Backend.FULL
        except Exception:
            pass
        for sa in (server_args, getattr(mr, "server_args", None)):
            if sa is not None:
                try:
                    sa.disable_cuda_graph = want_disable
                except (AttributeError, TypeError):
                    pass

    if decode_bs is not None:
        try:
            from sglang.srt.runtime_context import get_context, get_exec

            ctx = get_context()
            if ctx is not None and callable(getattr(ctx, "override", None)):
                ctx.override("ma_hotswap", cuda_graph_bs=list(decode_bs))
            exec_cfg = get_exec()
            graph_cfg = getattr(getattr(exec_cfg, "graph", None), "cuda_graph_config", None)
            decode_cfg = getattr(graph_cfg, "decode", None) if graph_cfg is not None else None
            if decode_cfg is not None and hasattr(decode_cfg, "bs"):
                decode_cfg.bs = list(decode_bs)
        except Exception:
            pass
        for attr in ("cuda_graph_bs", "cuda_graph_bs_decode"):
            if hasattr(server_args, attr):
                try:
                    setattr(server_args, attr, list(decode_bs))
                except (AttributeError, TypeError):
                    pass
        cfg = getattr(mr, "cuda_graph_config", None)
        decode_cfg = getattr(cfg, "decode", None) if cfg is not None else None
        if decode_cfg is not None and hasattr(decode_cfg, "bs"):
            decode_cfg.bs = list(decode_bs)

    # Release existing decode graph first.
    reset_global_pool_fn = imp.get("set_global_graph_memory_pool")
    _sync_and_empty_cache(torch_mod, torch_npu_mod)
    if _is_graph_runner_active(getattr(mr, "decode_cuda_graph_runner", None)):
        _cleanup_runner(
            mr.decode_cuda_graph_runner,
            eager_fallback=getattr(mr, "eager_runner", None),
            release_fn=release_decode_fn,
        )
        mr.decode_cuda_graph_runner = None
    if hasattr(mr, "decode_cuda_graph_captured"):
        try:
            mr.decode_cuda_graph_captured = False
        except Exception:
            pass
    if callable(reset_global_pool_fn):
        reset_global_pool_fn(None)
    gc_was_frozen = bool(getattr(gc, "get_freeze_count", lambda: 0)())
    if gc_was_frozen and hasattr(gc, "unfreeze"):
        gc.unfreeze()
    gc.collect()
    _sync_and_empty_cache(torch_mod, torch_npu_mod)

    effective_disable = (
        bool(disable_cuda_graph)
        if disable_cuda_graph is not None
        else bool(getattr(server_args, "disable_cuda_graph", False))
    )
    if effective_disable:
        mr.decode_cuda_graph_runner = getattr(mr, "eager_runner", None)
        if gc_was_frozen and hasattr(gc, "freeze"):
            gc.freeze()
        return {
            "ok": True,
            "decode_graph_active": False,
            "graph_restored": "not_touched",
            "elapsed_s": round(time.monotonic() - t0, 4),
        }

    if getattr(mr, "graph_shared_output", None) is None:
        try:
            from sglang.srt.model_executor.model_runner_components.cuda_graph_setup import GraphSharedOutput  # type: ignore

            mr.graph_shared_output = GraphSharedOutput.create_for_model_runner(mr)
        except Exception:
            pass

    if callable(getattr(mr, "init_decode_cuda_graph", None)):
        mr.init_decode_cuda_graph()
    elif callable(getattr(mr, "recapture_decode_cuda_graph", None)):
        mr.recapture_decode_cuda_graph()
    else:
        raise SGLangGraphCapabilityError("ModelRunner missing init_decode_cuda_graph/recapture_decode_cuda_graph")

    _sync_and_empty_cache(torch_mod, torch_npu_mod)
    if gc_was_frozen and hasattr(gc, "freeze"):
        gc.freeze()
    return {
        "ok": True,
        "decode_graph_active": _is_graph_runner_active(getattr(mr, "decode_cuda_graph_runner", None)),
        "graph_restored": "recaptured",
        "elapsed_s": round(time.monotonic() - t0, 4),
    }
