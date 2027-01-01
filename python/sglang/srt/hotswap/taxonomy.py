"""AST static modification taxonomy and policy gate for SGLang + Ascend NPU.

Classifies workspace code diffs into deterministic execution tiers:
- ``hot_fast`` (Tier-0, ``recapture_decode_graph = False``):
  - Eager mode: all non-cold Python runtime edits (marks ``triton_jit_recompile=True``
    when ``@triton.jit`` / ``@triton.autotune`` kernels are modified).
  - NPU Graph / ``torch.compile`` mode: edits strictly within out-of-graph paths
    (``srt/sampling/``, ``srt/constrained/``, ``srt/managers/schedule_policy.py``,
    ``srt/managers/scheduler_output_processor_mixin.py``,
    ``srt/managers/scheduler_components/internal_state.py``).
- ``hot_graph`` (Tier-1, ``recapture_decode_graph = True``):
  - NPU Graph / ``torch.compile`` mode: in-graph model/layer/attention/MoE/quant/
    NPU hardware backend / ``BaseFusedOp`` / speculative / Triton edits.
    Populates ``touched_backbone_forward_symbols`` for Step-6 two-phase FX probe.
- ``cold_restart`` (RC=45, normal boundary signal):
  - C++/AscendC/config/non-Python files;
  - Non-Scheduler process paths (``srt/entrypoints/``, ``tokenizer_manager``,
    ``detokenizer_manager``, ``data_parallel_controller``, ``server_args``,
    ``model_loader/``, ``models/registry.py``);
  - Memory pool & PD RDMA/Mooncake/MemFabric paths (``srt/mem_cache/``,
    ``srt/disaggregation/``);
  - Compilation backend files (``hardware_backend/npu/compile_backend.py``) ->
    sets ``invalidate_compile_cache = True``;
  - Constructor/weight-loading methods (``__init__``, ``load_weights``,
    ``process_weights_after_loading``, ``create_weights``, ``process_fuseep_weights``),
    deleted top-level defs, class base / Enum mutations (with ``refactor_hints``);
  - Direct ``@register_custom_op`` / ``direct_register_custom_op`` /
    ``torch.library.impl`` entry functions (T-27).
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from sglang.srt.hotswap.ast_rebind import find_unchanged_top_level_eager_deps

TierType = Literal["hot_fast", "hot_graph", "cold_restart"]
PolicyMode = Literal["fast_iter", "onboarding"]

COLD_EXTENSIONS = frozenset({
    ".c", ".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp", ".cu", ".cuh", ".so",
    ".yaml", ".yml", ".toml", ".json", ".ini", ".cfg", ".cmake", ".sh",
})

# Non-Scheduler process boundaries or startup-only registries (T-06).
NON_WORKER_COLD_PATH_TOKENS: tuple[tuple[str, str], ...] = (
    ("sglang/srt/hotswap/", "modifies hotswap runtime itself; requires cold_restart"),
    ("srt/entrypoints/", "executes in HTTP API server parent process outside Scheduler workers"),
    ("srt/managers/tokenizer_manager", "executes in TokenizerManager process outside Scheduler workers"),
    ("srt/managers/tokenizer_control_mixin", "executes in TokenizerManager process outside Scheduler workers"),
    ("srt/managers/detokenizer_manager", "executes in DetokenizerManager process outside Scheduler workers"),
    ("srt/managers/data_parallel_controller", "executes in DataParallelController process outside Scheduler workers"),
    ("srt/managers/io_struct.py", "shared IPC msgspec schema parsed across all processes"),
    ("srt/server_args.py", "static ServerArgs parsed once at startup"),
    ("srt/arg_groups/", "static CLI arg definitions parsed once at startup"),
    ("srt/models/registry.py", "model registry loaded once during startup"),
    ("srt/model_loader/", "weight loader runs once when loading weights into HBM"),
    ("srt/distributed/parallel_state.py", "process-group topology initialized once at startup"),
    ("srt/platforms/npu.py", "platform capability singleton initialized once at startup"),
)

# Compilation backend/pass files that invalidate disk compile cache (T-04).
COMPILE_CACHE_INVALIDATING_TOKENS: tuple[str, ...] = (
    "hardware_backend/npu/compile_backend.py",
    "compilation/passes/",
    "compiler_interface.py",
)

# Memory pool & PD disaggregation cold-restart paths: KV pool layout and
# Mooncake/MemFabric/Ascend RDMA registrations cannot be safely hot-swapped.
PD_COLD_PATH_TOKENS: tuple[tuple[str, str], ...] = (
    ("srt/disaggregation/", "modifies PD disaggregation transport / bootstrap / Mooncake / MemFabric"),
    ("srt/mem_cache/", "modifies KV / Radix / Mamba memory pool allocation or block layout"),
    ("memory_pool_npu.py", "modifies NPU KV cache memory pool layout"),
    ("dsv4_memory_pool.py", "modifies DeepSeek-V4 NPU KV cache pool layout"),
    ("mooncake", "modifies Mooncake RDMA KV transfer engine / buffer bindings"),
    ("memfabric", "modifies MemFabric RDMA / HCCL transport bindings"),
)

# Out-of-graph Scheduler/Worker paths that do NOT require NPU Graph recapture (T-25).
OUT_OF_GRAPH_PATH_TOKENS: tuple[str, ...] = (
    "srt/sampling/",
    "srt/constrained/",
    "srt/managers/schedule_policy.py",
    "srt/managers/schedule_batch.py",
    "srt/managers/scheduler_output_processor_mixin.py",
    "srt/managers/scheduler_components/internal_state.py",
    "srt/managers/scheduler_components/profiler_manager.py",
    "srt/managers/scheduler_metrics_mixin.py",
)

INIT_OR_WEIGHT_METHODS = frozenset({
    "__init__",
    "__new__",
    "__post_init__",
    "__init_subclass__",
    "load_weights",
    "weight_loader",
    "process_weights_after_loading",
    "create_weights",
    "process_fuseep_weights",
    "prepare_weights",
})

ENUM_BASE_NAMES = frozenset({"Enum", "IntEnum", "StrEnum", "Flag", "IntFlag"})


@dataclass
class ClassifyResult:
    tier: TierType
    recapture_decode_graph: bool
    invalidate_compile_cache: bool
    triton_jit_recompile: bool
    changed_symbols: dict[str, list[str]] = field(default_factory=dict)
    touched_backbone_forward_symbols: list[str] = field(default_factory=list)
    new_files: list[str] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)
    refactor_hints: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "tier": self.tier,
            "recapture_decode_graph": self.recapture_decode_graph,
            "invalidate_compile_cache": self.invalidate_compile_cache,
            "triton_jit_recompile": self.triton_jit_recompile,
            "changed_symbols": self.changed_symbols,
            "touched_backbone_forward_symbols": self.touched_backbone_forward_symbols,
            "new_files": self.new_files,
            "reasons": self.reasons,
            "refactor_hints": self.refactor_hints,
        }


def _norm_path(path: str) -> str:
    return path.replace("\\", "/").lstrip("./")


def _path_to_module_name(path: str, code_root: Path | None = None) -> str:
    norm = _norm_path(path)
    for prefix in ("sgl_kernel_npu/", "sglang/"):
        idx = norm.find(prefix)
        if idx != -1:
            norm = norm[idx:]
            break
    if norm.endswith("/__init__.py"):
        norm = norm[: -len("/__init__.py")]
    elif norm.endswith(".py"):
        norm = norm[:-3]
    return norm.replace("/", ".")


def _is_out_of_graph_path(norm_path: str) -> bool:
    return any(tok in norm_path for tok in OUT_OF_GRAPH_PATH_TOKENS)


def _match_non_worker_cold(norm_path: str) -> str | None:
    for tok, reason in NON_WORKER_COLD_PATH_TOKENS:
        if tok in norm_path:
            return reason
    return None


def _match_pd_cold(norm_path: str) -> str | None:
    for tok, reason in PD_COLD_PATH_TOKENS:
        if tok in norm_path:
            return reason
    return None


def _is_compile_cache_invalidating(norm_path: str) -> bool:
    return any(tok in norm_path for tok in COMPILE_CACHE_INVALIDATING_TOKENS)


def _node_dump(node: ast.AST) -> str:
    return ast.dump(node, include_attributes=False)


def _decorator_names(node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef) -> set[str]:
    names: set[str] = set()
    for dec in node.decorator_list:
        cur: ast.AST = dec.func if isinstance(dec, ast.Call) else dec
        parts: list[str] = []
        while isinstance(cur, ast.Attribute):
            parts.append(cur.attr)
            cur = cur.value
        if isinstance(cur, ast.Name):
            parts.append(cur.id)
        if parts:
            full = ".".join(reversed(parts))
            names.add(full)
            names.add(parts[0])
    return names


def _has_triton_decorator(node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    decs = _decorator_names(node)
    return any(
        d in {"jit", "autotune", "heuristics", "triton.jit", "triton.autotune", "triton.heuristics"}
        or d.endswith(".jit")
        or d.endswith(".autotune")
        for d in decs
    )


def _has_torch_library_impl_decorator(node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    decs = _decorator_names(node)
    return any(
        "register_custom_op" in d
        or "torch.library.impl" in d
        or "torch.library.custom_op" in d
        or "register_fake" in d
        or "direct_register_custom_op" in d
        for d in decs
    )


def _collect_direct_register_custom_op_targets(tree: ast.Module) -> set[str]:
    targets: set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        fname = func.id if isinstance(func, ast.Name) else (func.attr if isinstance(func, ast.Attribute) else "")
        if fname not in {"direct_register_custom_op", "register_custom_op"}:
            continue
        for kw in node.keywords:
            if kw.arg in {"op_func", "fake_impl"} and isinstance(kw.value, ast.Name):
                targets.add(kw.value.id)
        if len(node.args) >= 2 and isinstance(node.args[1], ast.Name):
            targets.add(node.args[1].id)
    return targets


def _is_enum_class(cls_node: ast.ClassDef) -> bool:
    for base in cls_node.bases:
        if isinstance(base, ast.Name) and base.id in ENUM_BASE_NAMES:
            return True
        if isinstance(base, ast.Attribute) and base.attr in ENUM_BASE_NAMES:
            return True
    return False


def _collect_top_level(tree: ast.Module) -> tuple[dict[str, ast.AST], list[str]]:
    defs: dict[str, ast.AST] = {}
    other_dumps: list[str] = []
    for stmt in tree.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            defs[stmt.name] = stmt
        elif isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            defs[stmt.targets[0].id] = stmt
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            defs[stmt.target.id] = stmt
        elif isinstance(stmt, (ast.Import, ast.ImportFrom)):
            other_dumps.append(_node_dump(stmt))
        elif isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str):
            continue
        else:
            other_dumps.append(_node_dump(stmt))
    return defs, other_dumps


def _collect_class_members(cls_node: ast.ClassDef) -> dict[str, ast.AST]:
    members: dict[str, ast.AST] = {}
    for stmt in cls_node.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            members[stmt.name] = stmt
        elif isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            members[stmt.targets[0].id] = stmt
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            members[stmt.target.id] = stmt
    return members


def _class_bases_dump(cls_node: ast.ClassDef) -> list[str]:
    return [_node_dump(b) for b in cls_node.bases] + [
        f"{kw.arg}={_node_dump(kw.value)}" for kw in cls_node.keywords
    ]


def _is_backbone_forward(norm_path: str, cls_name: str | None, func_name: str) -> bool:
    if func_name not in {"forward", "forward_npu", "forward_native", "forward_oot", "_forward_oot"}:
        return False
    if _is_out_of_graph_path(norm_path):
        return False
    if cls_name is None:
        return False
    return any(
        tok in norm_path
        for tok in (
            "srt/models/",
            "srt/layers/",
            "srt/hardware_backend/npu/",
            "sglang/kernels/",
            "sgl_kernel_npu/",
        )
    )


def classify_changes(
    file_changes: dict[str, tuple[str | None, str]],
    *,
    mode: str | None = None,
    execution_mode: str | None = None,
    policy_mode: PolicyMode = "fast_iter",
    allow_cold: bool = False,
    pd_mode: bool = False,
    deleted_files: list[str] | None = None,
    code_root: Path | None = None,
) -> ClassifyResult:
    """Statically classify a set of workspace file diffs for SGLang + Ascend NPU.

    Parameters
    ----------
    file_changes:
        Mapping ``rel_path -> (orig_source_or_None, new_source)``.
        ``orig_source is None`` indicates a newly created file.
    mode:
        One of ``"eager"``, ``"aclgraph"``, ``"npu_graph"``, ``"npugraph_ex"``,
        ``"torch_compile"``.
    policy_mode:
        ``"fast_iter"`` (default, emits refactor hints on init/weight/custom_op)
        or ``"onboarding"``.
    """
    norm_mode = (execution_mode or mode or "eager").strip().lower()
    _ = (allow_cold, pd_mode)
    is_graph_mode = norm_mode in {"aclgraph", "npu_graph", "npugraph_ex", "torch_compile", "cudagraph"}

    reasons: list[str] = []
    refactor_hints: list[str] = []
    changed_symbols: dict[str, list[str]] = {}
    touched_backbone: list[str] = []
    new_files: list[str] = []

    needs_cold = False
    needs_recapture = False
    invalidate_compile_cache = False
    triton_jit_recompile = False

    if deleted_files:
        for rel in deleted_files:
            needs_cold = True
            reasons.append(f"Deleted file requires cold restart: {rel}")

    for raw_path, (orig_src, new_src) in sorted(file_changes.items()):
        norm_path = _norm_path(raw_path)
        suffix = Path(norm_path).suffix.lower()

        if suffix in COLD_EXTENSIONS or suffix != ".py":
            needs_cold = True
            reasons.append(f"Non-Python / native / config file modified ({norm_path})")
            continue

        if _is_compile_cache_invalidating(norm_path):
            needs_cold = True
            invalidate_compile_cache = True
            reasons.append(f"Compilation backend modified ({norm_path}); compile cache must be isolated/invalidated")
            continue

        non_worker_reason = _match_non_worker_cold(norm_path)
        if non_worker_reason is not None:
            needs_cold = True
            reasons.append(f"Non-Scheduler process boundary ({norm_path}): {non_worker_reason}")
            continue

        pd_cold_reason = _match_pd_cold(norm_path)
        if pd_cold_reason is not None:
            needs_cold = True
            reasons.append(f"Memory pool / PD boundary ({norm_path}): {pd_cold_reason}")
            continue

        try:
            new_tree = ast.parse(new_src, filename=norm_path)
        except SyntaxError as exc:
            needs_cold = True
            reasons.append(f"SyntaxError in {norm_path}:{exc.lineno}: {exc.msg}")
            continue

        mod_name = _path_to_module_name(norm_path, code_root=code_root)

        if orig_src is None:
            new_files.append(norm_path)
            new_defs, _ = _collect_top_level(new_tree)
            syms = sorted(new_defs.keys())
            changed_symbols[mod_name] = syms
            for node in new_defs.values():
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and _has_triton_decorator(node):
                    triton_jit_recompile = True
            if is_graph_mode and not _is_out_of_graph_path(norm_path):
                needs_recapture = True
            continue

        try:
            orig_tree = ast.parse(orig_src, filename=norm_path)
        except SyntaxError as exc:
            needs_cold = True
            reasons.append(f"Baseline SyntaxError in {norm_path}:{exc.lineno}: {exc.msg}")
            continue

        orig_defs, orig_other = _collect_top_level(orig_tree)
        new_defs, new_other = _collect_top_level(new_tree)

        if orig_other != new_other:
            # Top-level import/statement edits (like adding a helper import) are allowed
            # unless they register custom ops or alter module-level side effects dangerously.
            orig_reg_calls = _collect_direct_register_custom_op_targets(orig_tree)
            new_reg_calls = _collect_direct_register_custom_op_targets(new_tree)
            if orig_reg_calls != new_reg_calls:
                needs_cold = True
                reasons.append(f"Top-level custom_op registration changed in {norm_path}")

        reg_targets = _collect_direct_register_custom_op_targets(orig_tree) | _collect_direct_register_custom_op_targets(new_tree)
        file_syms: list[str] = []

        # Deleted top-level symbols -> cold_restart
        for name in sorted(set(orig_defs) - set(new_defs)):
            needs_cold = True
            reasons.append(f"Deleted top-level symbol {mod_name}.{name}")

        # Added or modified top-level symbols
        for name, new_node in sorted(new_defs.items()):
            old_node = orig_defs.get(name)
            if old_node is not None and _node_dump(old_node) == _node_dump(new_node):
                continue

            if isinstance(new_node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                file_syms.append(name)
                if _has_triton_decorator(new_node):
                    triton_jit_recompile = True
                if name in reg_targets or _has_torch_library_impl_decorator(new_node):
                    needs_cold = True
                    reasons.append(f"Direct @register_custom_op / torch.library entry modified: {mod_name}.{name} (T-27)")
                    if policy_mode == "fast_iter":
                        refactor_hints.append(
                            f"Extract body of {mod_name}.{name} into a secondary Python helper called inside the registered op so subsequent edits hot-swap cleanly."
                        )
            elif isinstance(new_node, ast.ClassDef):
                if old_node is None:
                    file_syms.append(name)
                    continue
                if not isinstance(old_node, ast.ClassDef):
                    needs_cold = True
                    reasons.append(f"Symbol {mod_name}.{name} changed kind to class")
                    continue
                if _is_enum_class(old_node) or _is_enum_class(new_node):
                    needs_cold = True
                    reasons.append(f"Enum class modified: {mod_name}.{name}")
                    continue
                if _class_bases_dump(old_node) != _class_bases_dump(new_node):
                    needs_cold = True
                    reasons.append(f"Class inheritance bases changed: {mod_name}.{name}")
                    continue

                old_members = _collect_class_members(old_node)
                new_members = _collect_class_members(new_node)

                for mname in sorted(set(old_members) - set(new_members)):
                    needs_cold = True
                    reasons.append(f"Deleted class member {mod_name}.{name}.{mname}")

                for mname, mnode in sorted(new_members.items()):
                    old_m = old_members.get(mname)
                    if old_m is not None and _node_dump(old_m) == _node_dump(mnode):
                        continue
                    qual = f"{name}.{mname}"
                    file_syms.append(qual)

                    if mname in INIT_OR_WEIGHT_METHODS:
                        needs_cold = True
                        reasons.append(f"Init/weight lifecycle method modified: {mod_name}.{qual}")
                        if policy_mode == "fast_iter":
                            refactor_hints.append(
                                f"Avoid editing {qual} during inner-loop iteration; lazy-initialize runtime helper state inside forward() when feasible."
                            )
                        continue

                    if isinstance(mnode, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        if _has_triton_decorator(mnode):
                            triton_jit_recompile = True
                        if _has_torch_library_impl_decorator(mnode):
                            needs_cold = True
                            reasons.append(f"CustomOp/torch.library method modified: {mod_name}.{qual}")
                        if _is_backbone_forward(norm_path, name, mname):
                            touched_backbone.append(f"{mod_name}.{qual}")
            else:
                file_syms.append(name)

        # Check whether unchanged top-level eager module statements depend on modified symbols
        if file_syms and not needs_cold:
            eager_deps = find_unchanged_top_level_eager_deps(orig_tree, new_tree)
            if eager_deps:
                needs_cold = True
                for dep_desc, dep_syms in eager_deps:
                    reasons.append(
                        f"Top-level eager import-time dependency in {mod_name} ({dep_desc}: {dep_syms}); cold_restart required."
                    )

        if file_syms:
            changed_symbols[mod_name] = sorted(set(file_syms))
            if is_graph_mode and not _is_out_of_graph_path(norm_path):
                needs_recapture = True

    if needs_cold:
        tier: TierType = "cold_restart"
        needs_recapture = False
    elif needs_recapture:
        tier = "hot_graph"
    else:
        tier = "hot_fast"

    return ClassifyResult(
        tier=tier,
        recapture_decode_graph=needs_recapture,
        invalidate_compile_cache=invalidate_compile_cache,
        triton_jit_recompile=triton_jit_recompile,
        changed_symbols=changed_symbols,
        touched_backbone_forward_symbols=sorted(set(touched_backbone)),
        new_files=sorted(new_files),
        reasons=reasons,
        refactor_hints=refactor_hints,
    )
