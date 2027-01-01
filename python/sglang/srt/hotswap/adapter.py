"""SGLang EngineAdapter binding ``sglang.srt.hotswap`` onto ``sglang.srt.hotswap``."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import types
from typing import Any, Callable, Sequence

from sglang.srt.hotswap.param_taxonomy import classify_config_patch, parse_set_assignments
from sglang.srt.hotswap.taxonomy import (
    COLD_EXTENSIONS,
    PD_COLD_PATH_TOKENS,
    _path_to_module_name,
    classify_changes,
)
from sglang.srt.hotswap.engine_adapter import EngineAdapter, LaunchSpec

_SKILL_SCRIPTS_DIR = Path(__file__).resolve().parents[2]


def sglang_fused_op_rebinder(
    *,
    model_roots: Sequence[Any],
    old_cls: type,
    attr_name: str,
    prev_fn: Any,
    new_wrapped_fn: Any,
    raw_new_fn: Any,
    restorers: list[Callable[[], None]],
) -> int:
    """Clear SGLang ``BaseFusedOp._compiled_native`` and rebind ``_original_forward_method``."""
    from sglang.srt.hotswap.ast_rebind import _iter_live_objects, _unwrap_counted

    prev_raw = _unwrap_counted(prev_fn)
    touched = 0
    for inst in _iter_live_objects(model_roots):
        if not isinstance(inst, old_cls):
            continue
        changed = False
        if hasattr(inst, "_compiled_native") and getattr(inst, "_compiled_native", None) is not None:
            old_cn = getattr(inst, "_compiled_native")
            setattr(inst, "_compiled_native", None)
            restorers.append(lambda _i=inst, _v=old_cn: setattr(_i, "_compiled_native", _v))
            changed = True
        if hasattr(inst, "_original_forward_method"):
            orig_fm = getattr(inst, "_original_forward_method", None)
            if isinstance(orig_fm, types.MethodType) and _unwrap_counted(orig_fm.__func__) is prev_raw:
                setattr(inst, "_original_forward_method", types.MethodType(new_wrapped_fn, inst))
                restorers.append(lambda _i=inst, _v=orig_fm: setattr(_i, "_original_forward_method", _v))
                changed = True
        if changed:
            touched += 1
    return touched


def register_sglang_rebind_hooks() -> None:
    """Register SGLang-specific module prefixes and BaseFusedOp instance rebinder."""
    from sglang.srt.hotswap.ast_rebind import register_instance_rebinder, register_module_prefixes

    register_module_prefixes("sglang", "sgl_kernel_npu")
    register_instance_rebinder(sglang_fused_op_rebinder)


def install_sglang_process_hooks() -> dict[str, Any]:
    """Install SGLang process-side hooks (star-import tracking, Scheduler RPC, HTTP /ma/control)."""
    from sglang.srt.hotswap.ast_rebind import install_star_import_tracking
    from sglang.srt.hotswap.entrypoint import install_http_server_hook
    from sglang.srt.hotswap.plugin_worker import install_scheduler_hook

    register_sglang_rebind_hooks()
    star_ok = install_star_import_tracking()
    sched_ok = install_scheduler_hook(force=True)
    http_ok = install_http_server_hook(force=True)
    return {
        "engine": "sglang",
        "star_import_tracking": bool(star_ok),
        "scheduler_hook": bool(sched_ok),
        "http_server_hook": bool(http_ok),
    }


def detect_sglang_workspace(
    *,
    code_root: Path | None = None,
    workspace: Path | None = None,
    context_data: dict[str, Any] | None = None,
) -> int:
    """Score likelihood (0..100) that ``code_root`` / ``workspace`` targets SGLang."""
    roots: list[Path] = []
    if code_root is not None:
        roots.append(Path(code_root))
    if workspace is not None:
        roots.append(Path(workspace) / "code")
        roots.append(Path(workspace))

    for root in roots:
        if (
            (root / "python" / "sglang" / "__init__.py").is_file()
            or (root / "sglang" / "python" / "sglang" / "__init__.py").is_file()
            or (root / "sglang" / "__init__.py").is_file()
            or (root / "sgl-kernel-npu").is_dir()
            or (root / "sgl_kernel_npu").is_dir()
        ):
            return 100

    texts: list[str] = []
    if isinstance(context_data, dict):
        req_field = context_data.get("requirement")
        if isinstance(req_field, dict):
            texts.append(json.dumps(req_field, ensure_ascii=False))
        elif isinstance(req_field, str) and workspace is not None:
            p = Path(workspace) / Path(req_field).name
            if p.is_file():
                try:
                    texts.append(p.read_text(encoding="utf-8", errors="ignore"))
                except OSError:
                    pass
    if workspace is not None:
        for fname in ("requirement.yaml", "requirement.json", "requirement.md"):
            p = Path(workspace) / fname
            if p.is_file():
                try:
                    texts.append(p.read_text(encoding="utf-8", errors="ignore"))
                except OSError:
                    pass
    combined = "\n".join(texts).lower()
    if combined:
        if re.search(r"\bsglang-(?:hotswap|ascend-model-adapter)\b|\bsgl[-_]kernel", combined):
            return 75
        if re.search(r"\bsglang\b", combined):
            return 60
    return 0


def _build_sglang_launch_spec(
    *,
    model_path: str,
    host: str,
    port: int,
    extra_args: list[str] | None = None,
    code_root: Path | None = None,
    session_dir: Path | None = None,
) -> LaunchSpec:
    extra = list(extra_args or [])
    base: list[str] = [
        "--model-path",
        model_path,
        "--host",
        host,
        "--port",
        str(port),
    ]
    if "--device" not in extra:
        base.extend(["--device", "npu"])
    if "--attention-backend" not in extra:
        base.extend(["--attention-backend", "ascend"])
    if "--trust-remote-code" not in extra:
        base.append("--trust-remote-code")

    return LaunchSpec(
        entrypoint_module="sglang.srt.hotswap.entrypoint",
        base_args=tuple(base),
        extra_env={
            "PYTHONNOUSERSITE": "1",
            "HF_HUB_OFFLINE": os.environ.get("HF_HUB_OFFLINE", "1"),
        },
        cache_root_env="TORCHINDUCTOR_CACHE_DIR",
        cache_dir_prefix="sglang-compile-cache",
        hook_env_vars={
            "MA_HOTSWAP_ENABLE": "1",
            "MA_HOTSWAP_ENGINE": "sglang",
        },
        unset_env_vars=(),
    )


def get_sglang_adapter() -> EngineAdapter:
    """Return the ``EngineAdapter`` for SGLang + Ascend NPU."""
    return EngineAdapter(
        engine_name="sglang",
        skill_name="serving-hotswap",
        aliases=("sglang-hotswap", "sglang-npu"),
        package_names=("sglang", "sgl_kernel_npu"),
        module_prefixes=("sglang", "sgl_kernel_npu"),
        editable_subdirs=(
            ("sglang/python", "sglang"),
            ("python", "sglang"),
            ("sgl-kernel-npu/python", "sgl_kernel_npu"),
            ("sgl_kernel_npu/python", "sgl_kernel_npu"),
            ("sgl_kernel_npu", "sgl_kernel_npu"),
        ),
        path_package_prefixes=("sgl_kernel_npu/", "sglang/"),
        health_path="/health",
        extra_arg_flag="--extra-sglang-arg",
        extra_arg_flags=("--extra-sglang-arg",),
        cache_root_env="TORCHINDUCTOR_CACHE_DIR",
        skill_scripts_dir=None,
        detect_workspace=detect_sglang_workspace,
        build_launch_spec=_build_sglang_launch_spec,
        install_process_hooks=install_sglang_process_hooks,
        register_rebind_hooks=register_sglang_rebind_hooks,
        classify_code_diff=classify_changes,
        classify_config_patch=classify_config_patch,
        parse_config_assignments=parse_set_assignments,
        path_to_module_name=_path_to_module_name,
        cold_extensions=COLD_EXTENSIONS,
        pd_cold_path_tokens=PD_COLD_PATH_TOKENS,
    )


get_adapter = get_sglang_adapter
