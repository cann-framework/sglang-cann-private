"""AST incremental compilation, CustomOp idempotent guard, and in-place rebinding.

Defends against:
- T-05 / T-26: Module-level ``op_registry`` / ``op_registry_oot`` and
  ``CustomOp.register`` (including ``dynamic_arg_dims``) + ``register_oot``
  (all three decorator forms) idempotent guard during incremental exec.
- T-27: In-place rebinding of Python ``CustomOp._forward_method`` bound methods
  across live model/speculator/encoder instances, while failing closed with
  ``ColdRestartRequiredError`` on ``maybe_compile`` / compiled closures.
- T-15: Two-phase call counting wrappers and ``freeze_stats()`` stripping
  before latency measurement.
"""

from __future__ import annotations

import ast
import builtins
from collections import deque
from collections.abc import Callable, Iterable, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
import functools
import inspect
import linecache
from pathlib import Path
import sys
import sysconfig
import types
from weakref import WeakKeyDictionary
from typing import Any


class ColdRestartRequiredError(RuntimeError):
    """Raised when an in-place rebind hits a non-hot-swappable runtime boundary."""


# Global runtime state inside each Worker process.
_CALL_COUNTS: dict[str, int] = {}
_ACTIVE_RESTORERS: list[Callable[[], None]] = []
# Each entry: (owner_obj, attr_name, raw_fn, slot_kind)
# slot_kind in {"attr", "classmethod", "staticmethod", "property", "method_instance"}
_COUNTED_SLOTS: list[tuple[Any, str, Any, str]] = []
_GENERATION: int = 0
_COMMITTED_GENERATION: int = 0
# Cache of parsed top-level branch-merged import bindings keyed by (path, mtime_ns, size).
_MODULE_IMPORT_CACHE: dict[tuple[str, int, int], Any] = {}


def get_generation() -> int:
    return _GENERATION


def get_committed_generation() -> int:
    return _COMMITTED_GENERATION


def advance_pending_generation() -> int:
    """Advance uncommitted generation to ``_COMMITTED_GENERATION + 1``."""
    global _GENERATION
    _GENERATION = _COMMITTED_GENERATION + 1
    return _GENERATION


def revert_generation_to_committed() -> int:
    """Restore generation back to ``_COMMITTED_GENERATION`` on rollback."""
    global _GENERATION
    _GENERATION = _COMMITTED_GENERATION
    return _GENERATION


def commit_generation() -> int:
    """Advance ``_COMMITTED_GENERATION`` to current ``_GENERATION``."""
    global _COMMITTED_GENERATION
    _COMMITTED_GENERATION = _GENERATION
    return _COMMITTED_GENERATION


def has_pending_uncommitted() -> bool:
    return bool(_ACTIVE_RESTORERS)


def get_stats() -> dict[str, int]:
    return dict(_CALL_COUNTS)


def reset_stats() -> None:
    _CALL_COUNTS.clear()


def snapshot_and_reset_stats() -> dict[str, int]:
    """Capture current phase counts (e.g., capture phase) and reset for next phase."""
    snap = dict(_CALL_COUNTS)
    _CALL_COUNTS.clear()
    return snap


def reset_runtime_state() -> None:
    """Safely clear all module-level tracking state (used on worker shutdown/tests)."""
    global _GENERATION, _COMMITTED_GENERATION
    _CALL_COUNTS.clear()
    _ACTIVE_RESTORERS.clear()
    _COUNTED_SLOTS.clear()
    _MODULE_IMPORT_CACHE.clear()
    _GENERATION = 0
    _COMMITTED_GENERATION = 0


def _unwrap_counted(obj: Any) -> Any:
    """Return the underlying raw callable if wrapped by our counter."""
    cur = obj
    seen: set[int] = set()
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        try:
            is_counted = bool(getattr(cur, "_ma_counted", False))
            has_wrapped = is_counted and hasattr(cur, "__wrapped__")
            if has_wrapped:
                cur = cur.__wrapped__
                continue
        except Exception:
            # Lazy/placeholder objects (e.g. vllm.utils.import_utils.PlaceholderModule)
            # may raise ModuleNotFoundError from __getattr__ on any attribute probe.
            break
        break
    return cur


class _CountedKernelProxy:
    """Counter wrapper preserving ``kernel[grid](*args, **kwargs)`` for Triton JIT kernels."""

    def __init__(self, symbol_key: str, raw_kernel: Any) -> None:
        self._ma_symbol = symbol_key
        self._ma_counted = True
        self.__wrapped__ = raw_kernel

    def __getitem__(self, grid: Any) -> Callable[..., Any]:
        launched = self.__wrapped__[grid]

        def _counted_launch(*args: Any, **kwargs: Any) -> Any:
            _CALL_COUNTS[self._ma_symbol] = _CALL_COUNTS.get(self._ma_symbol, 0) + 1
            return launched(*args, **kwargs)

        return _counted_launch

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        _CALL_COUNTS[self._ma_symbol] = _CALL_COUNTS.get(self._ma_symbol, 0) + 1
        return self.__wrapped__(*args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.__wrapped__, name)


def _is_triton_like_kernel(obj: Any) -> bool:
    cls_name = type(obj).__name__
    if cls_name in {"JITFunction", "Autotuner", "Heuristics"}:
        return True
    return hasattr(obj, "__getitem__") and callable(getattr(obj, "__getitem__", None)) and (
        hasattr(obj, "fn") or hasattr(obj, "run")
    )


def wrap_callable_with_counter(symbol_key: str, raw_fn: Any) -> Any:
    """Wrap a Python function, coroutine, or Triton kernel with a lightweight hit counter."""
    raw = _unwrap_counted(raw_fn)
    if _is_triton_like_kernel(raw):
        return _CountedKernelProxy(symbol_key, raw)

    if inspect.iscoroutinefunction(raw):

        @functools.wraps(raw)
        async def _async_counted(*args: Any, **kwargs: Any) -> Any:
            _CALL_COUNTS[symbol_key] = _CALL_COUNTS.get(symbol_key, 0) + 1
            return await raw(*args, **kwargs)

        _async_counted._ma_counted = True  # type: ignore[attr-defined]
        _async_counted.__wrapped__ = raw  # type: ignore[attr-defined]
        return _async_counted

    @functools.wraps(raw)
    def _counted(*args: Any, **kwargs: Any) -> Any:
        _CALL_COUNTS[symbol_key] = _CALL_COUNTS.get(symbol_key, 0) + 1
        return raw(*args, **kwargs)

    _counted._ma_counted = True  # type: ignore[attr-defined]
    _counted.__wrapped__ = raw  # type: ignore[attr-defined]
    return _counted


def freeze_stats() -> int:
    """Strip all counter wrappers (T-15) and restore raw callables before benchmarking."""
    unwrapped = 0
    for owner, attr_name, raw_fn, slot_kind in _COUNTED_SLOTS:
        try:
            if slot_kind == "method_instance":
                setattr(owner, attr_name, types.MethodType(raw_fn, owner))
            elif slot_kind == "classmethod":
                setattr(owner, attr_name, classmethod(raw_fn))
            elif slot_kind == "staticmethod":
                setattr(owner, attr_name, staticmethod(raw_fn))
            elif slot_kind == "property":
                setattr(owner, attr_name, raw_fn)
            else:
                setattr(owner, attr_name, raw_fn)
            unwrapped += 1
        except Exception:
            continue
    _COUNTED_SLOTS.clear()
    return unwrapped


def _top_level_node_key(node: ast.stmt, index: int) -> tuple[str, str]:
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return ("func", node.name)
    if isinstance(node, ast.ClassDef):
        return ("class", node.name)
    if isinstance(node, ast.Import):
        names = ",".join(f"{a.name}:{a.asname or ''}" for a in node.names)
        return ("import", names)
    if isinstance(node, ast.ImportFrom):
        names = ",".join(f"{a.name}:{a.asname or ''}" for a in node.names)
        return ("import_from", f"{node.level}:{node.module or ''}:{names}")
    if isinstance(node, ast.Assign):
        targets = ",".join(ast.dump(t, include_attributes=False) for t in node.targets)
        return ("assign", targets)
    if isinstance(node, ast.AnnAssign):
        return ("ann_assign", ast.dump(node.target, include_attributes=False))
    return ("stmt", f"{type(node).__name__}:{index}")


def changed_module_code(
    original_source: str | None,
    new_source: str,
    filename: str,
) -> types.CodeType:
    """Compile only added or modified top-level AST nodes to skip unchanged side effects."""
    if original_source is None:
        return compile(new_source, filename, "exec")

    orig_tree = ast.parse(original_source, filename=filename)
    new_tree = ast.parse(new_source, filename=filename)

    orig_dumps: dict[tuple[str, str], list[str]] = {}
    orig_all_dumps: list[str] = []
    for idx, node in enumerate(orig_tree.body):
        dump = ast.dump(node, include_attributes=False)
        orig_all_dumps.append(dump)
        key = _top_level_node_key(node, idx)
        orig_dumps.setdefault(key, []).append(dump)

    # Track remaining unchanged occurrences by exact dump so reordered unchanged
    # side-effect statements (e.g., direct_register_custom_op) are not re-executed.
    remaining_dumps: dict[str, int] = {}
    for dump in orig_all_dumps:
        remaining_dumps[dump] = remaining_dumps.get(dump, 0) + 1

    changed_nodes: list[ast.stmt] = []
    for idx, node in enumerate(new_tree.body):
        dump = ast.dump(node, include_attributes=False)
        if remaining_dumps.get(dump, 0) > 0:
            remaining_dumps[dump] -= 1
            continue
        changed_nodes.append(node)

    delta_mod = ast.Module(body=changed_nodes, type_ignores=[])
    ast.fix_missing_locations(delta_mod)
    return compile(delta_mod, filename, "exec")


def _mangle_class_attr(cls_name: str, attr_name: str) -> str:
    """Apply Python's standard private-attribute name mangling (``__x`` -> ``_Cls__x``)."""
    if attr_name.startswith("__") and not attr_name.endswith("__"):
        stripped = cls_name.lstrip("_")
        if stripped:
            return f"_{stripped}{attr_name}"
    return attr_name


@dataclass(frozen=True)
class _ClassMemberDiff:
    """AST diff summary for a single class body."""

    changed_attrs: set[str] | None
    dynamic_attrs: set[str]
    deleted_attrs: set[str]
    orig_declared_attrs: set[str]


@dataclass(frozen=True)
class _ClassMemberInfo:
    """Guard-path-aware static member summary extracted from a single class body."""

    entries: dict[str, list[tuple[tuple[tuple[str, str], ...], str]]]
    eval_deps: dict[str, set[str]]
    in_control_flow: set[str]
    declared: set[str]
    method_names: set[str]
    opaque_stmts: list[tuple[tuple[tuple[str, str], ...], str]]


def _collect_ast_target_names(target: ast.AST) -> tuple[list[str], bool]:
    """Extract bound variable names from an assignment/delete target; returns (names, has_opaque)."""
    if isinstance(target, ast.Name):
        return [target.id], False
    if isinstance(target, (ast.Tuple, ast.List)):
        names: list[str] = []
        opaque = False
        for elt in target.elts:
            sub_names, sub_opaque = _collect_ast_target_names(elt)
            names.extend(sub_names)
            opaque = opaque or sub_opaque
        return names, opaque
    if isinstance(target, ast.Starred):
        return _collect_ast_target_names(target.value)
    return [], True


def _collect_expr_load_names(node: ast.AST | None) -> set[str]:
    if node is None:
        return set()
    return {
        n.id
        for n in ast.walk(node)
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)
    }


def _unmangle_class_attr(cls_name: str, mangled: str) -> str | None:
    stripped = cls_name.lstrip("_")
    prefix = f"_{stripped}__"
    if stripped and mangled.startswith(prefix) and not mangled.endswith("__"):
        return mangled[len(f"_{stripped}"):]
    return None


def _is_opaque_class_body_expr(expr: ast.expr) -> bool:
    """Return True if an expression statement inside a class body may mutate class namespace dynamically."""
    if isinstance(expr, ast.Constant) and isinstance(expr.value, str):
        return False
    for node in ast.walk(expr):
        if isinstance(node, ast.Call):
            fn = node.func
            if isinstance(fn, ast.Name) and fn.id in {"exec", "eval", "setattr", "delattr", "locals", "vars"}:
                return True
            if isinstance(fn, ast.Attribute) and fn.attr in {"update", "pop", "setdefault", "clear"}:
                if (
                    isinstance(fn.value, ast.Call)
                    and isinstance(fn.value.func, ast.Name)
                    and fn.value.func.id in {"locals", "vars"}
                ):
                    return True
    return False


def _collect_stmt_eager_deps(stmt: ast.stmt) -> set[str]:
    """Collect Name(Load) ids eagerly evaluated during class-body execution of ``stmt``."""
    if isinstance(stmt, ast.Assign):
        return _collect_expr_load_names(stmt.value)
    if isinstance(stmt, ast.AnnAssign):
        return _collect_expr_load_names(stmt.value) if stmt.value is not None else set()
    if isinstance(stmt, ast.AugAssign):
        t_names, _ = _collect_ast_target_names(stmt.target)
        return set(t_names) | _collect_expr_load_names(stmt.value)
    if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
        deps: set[str] = set()
        for dec in stmt.decorator_list:
            deps.update(_collect_expr_load_names(dec))
        for d in stmt.args.defaults:
            deps.update(_collect_expr_load_names(d))
        for d in stmt.args.kw_defaults:
            if d is not None:
                deps.update(_collect_expr_load_names(d))
        return deps
    if isinstance(stmt, ast.ClassDef):
        deps = set()
        for b in stmt.bases:
            deps.update(_collect_expr_load_names(b))
        for kw in stmt.keywords:
            deps.update(_collect_expr_load_names(kw.value))
        for dec in stmt.decorator_list:
            deps.update(_collect_expr_load_names(dec))
        return deps
    return set()


def _extract_class_member_info(cls_node: ast.ClassDef) -> _ClassMemberInfo:
    """Extract per-member guard-path-qualified AST trajectories and eager dependencies."""
    cls_name = cls_node.name
    entries: dict[str, list[tuple[tuple[tuple[str, str], ...], str]]] = {}
    eval_deps: dict[str, set[str]] = {}
    in_control_flow: set[str] = set()
    declared: set[str] = set()
    method_names: set[str] = set()
    opaque_stmts: list[tuple[tuple[tuple[str, str], ...], str]] = []
    # Track simple `alias = name` bindings so pure method aliases keep single-symbol probe behavior.
    simple_alias_rhs: dict[str, set[str]] = {}

    def _record(
        raw_name: str,
        guard_path: tuple[tuple[str, str], ...],
        dump: str,
        deps: set[str],
        guard_dep_names: set[str],
    ) -> None:
        mangled = _mangle_class_attr(cls_name, raw_name)
        declared.add(mangled)
        entries.setdefault(mangled, []).append((guard_path, dump))
        eval_deps.setdefault(mangled, set()).update(deps | guard_dep_names)
        if guard_path:
            in_control_flow.add(mangled)

    def _walk(
        stmts: Sequence[ast.stmt],
        guard_path: tuple[tuple[str, str], ...],
        guard_dep_names: set[str],
    ) -> None:
        for stmt in stmts:
            dump = ast.dump(stmt, include_attributes=False)
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                method_names.add(stmt.name)
                method_names.add(_mangle_class_attr(cls_name, stmt.name))
                _record(stmt.name, guard_path, dump, _collect_stmt_eager_deps(stmt), guard_dep_names)
            elif isinstance(stmt, ast.ClassDef):
                _record(stmt.name, guard_path, dump, _collect_stmt_eager_deps(stmt), guard_dep_names)
            elif isinstance(stmt, ast.Assign):
                names: list[str] = []
                opaque = False
                for t in stmt.targets:
                    t_names, t_opaque = _collect_ast_target_names(t)
                    names.extend(t_names)
                    opaque = opaque or t_opaque
                if opaque or not names:
                    opaque_stmts.append((guard_path, dump))
                stmt_deps = _collect_stmt_eager_deps(stmt)
                is_simple_name_rhs = isinstance(stmt.value, ast.Name)
                for n in names:
                    if is_simple_name_rhs and isinstance(stmt.value, ast.Name):
                        mangled = _mangle_class_attr(cls_name, n)
                        simple_alias_rhs.setdefault(mangled, set()).add(stmt.value.id)
                    _record(n, guard_path, dump, stmt_deps, guard_dep_names)
            elif isinstance(stmt, ast.AnnAssign):
                # Bare type annotations (`x: int`) populate __annotations__, not cls.__dict__.
                if stmt.value is not None:
                    t_names, t_opaque = _collect_ast_target_names(stmt.target)
                    if t_opaque or not t_names:
                        opaque_stmts.append((guard_path, dump))
                    stmt_deps = _collect_stmt_eager_deps(stmt)
                    for n in t_names:
                        _record(n, guard_path, dump, stmt_deps, guard_dep_names)
            elif isinstance(stmt, ast.AugAssign):
                t_names, t_opaque = _collect_ast_target_names(stmt.target)
                if t_opaque or not t_names:
                    opaque_stmts.append((guard_path, dump))
                stmt_deps = _collect_stmt_eager_deps(stmt)
                for n in t_names:
                    _record(n, guard_path, dump, stmt_deps, guard_dep_names)
            elif isinstance(stmt, ast.Delete):
                names = []
                opaque = False
                for t in stmt.targets:
                    t_names, t_opaque = _collect_ast_target_names(t)
                    names.extend(t_names)
                    opaque = opaque or t_opaque
                if opaque or not names:
                    opaque_stmts.append((guard_path, dump))
                for n in names:
                    _record(n, guard_path, dump, set(), guard_dep_names)
            elif isinstance(stmt, ast.Import):
                for alias in stmt.names:
                    bound = alias.asname or alias.name.split(".", 1)[0]
                    _record(bound, guard_path, dump, set(), guard_dep_names)
            elif isinstance(stmt, ast.ImportFrom):
                for alias in stmt.names:
                    if alias.name == "*":
                        opaque_stmts.append((guard_path, dump))
                    else:
                        bound = alias.asname or alias.name
                        _record(bound, guard_path, dump, set(), guard_dep_names)
            elif isinstance(stmt, ast.If):
                cond_dump = ast.dump(stmt.test, include_attributes=False)
                cond_deps = guard_dep_names | _collect_expr_load_names(stmt.test)
                _walk(stmt.body, guard_path + (("If.body", cond_dump),), cond_deps)
                _walk(stmt.orelse, guard_path + (("If.orelse", cond_dump),), cond_deps)
            elif isinstance(stmt, (ast.For, ast.AsyncFor)):
                hdr = f"{ast.dump(stmt.target, include_attributes=False)}:{ast.dump(stmt.iter, include_attributes=False)}"
                iter_deps = guard_dep_names | _collect_expr_load_names(stmt.iter)
                t_names, t_opaque = _collect_ast_target_names(stmt.target)
                if t_opaque:
                    opaque_stmts.append((guard_path, dump))
                for n in t_names:
                    _record(n, guard_path + (("For.target", hdr),), hdr, iter_deps, set())
                _walk(stmt.body, guard_path + (("For.body", hdr),), iter_deps)
                _walk(stmt.orelse, guard_path + (("For.orelse", hdr),), iter_deps)
            elif isinstance(stmt, ast.While):
                cond_dump = ast.dump(stmt.test, include_attributes=False)
                cond_deps = guard_dep_names | _collect_expr_load_names(stmt.test)
                _walk(stmt.body, guard_path + (("While.body", cond_dump),), cond_deps)
                _walk(stmt.orelse, guard_path + (("While.orelse", cond_dump),), cond_deps)
            elif isinstance(stmt, (ast.With, ast.AsyncWith)):
                hdr = ";".join(ast.dump(it, include_attributes=False) for it in stmt.items)
                ctx_deps = set(guard_dep_names)
                for item in stmt.items:
                    ctx_deps.update(_collect_expr_load_names(item.context_expr))
                    if item.optional_vars is not None:
                        t_names, t_opaque = _collect_ast_target_names(item.optional_vars)
                        if t_opaque:
                            opaque_stmts.append((guard_path, dump))
                        for n in t_names:
                            _record(n, guard_path + (("With.var", hdr),), hdr, ctx_deps, set())
                _walk(stmt.body, guard_path + (("With.body", hdr),), ctx_deps)
            elif isinstance(stmt, ast.Try) or (hasattr(ast, "TryStar") and isinstance(stmt, ast.TryStar)):  # type: ignore[attr-defined]
                _walk(stmt.body, guard_path + (("Try.body", ""),), guard_dep_names)
                for idx, handler in enumerate(stmt.handlers):
                    h_hdr = f"{ast.dump(handler.type, include_attributes=False) if handler.type else '*'}:{handler.name or ''}"
                    h_deps = guard_dep_names | _collect_expr_load_names(handler.type)
                    if handler.name:
                        _record(handler.name, guard_path + ((f"Try.except.{idx}.var", h_hdr),), h_hdr, h_deps, set())
                    _walk(handler.body, guard_path + ((f"Try.except.{idx}", h_hdr),), h_deps)
                _walk(stmt.orelse, guard_path + (("Try.orelse", ""),), guard_dep_names)
                _walk(stmt.finalbody, guard_path + (("Try.finally", ""),), guard_dep_names)
            elif hasattr(ast, "Match") and isinstance(stmt, ast.Match):  # type: ignore[attr-defined]
                subj_dump = ast.dump(stmt.subject, include_attributes=False)
                subj_deps = guard_dep_names | _collect_expr_load_names(stmt.subject)
                for idx, case in enumerate(stmt.cases):
                    c_hdr = (
                        f"{subj_dump}:{ast.dump(case.pattern, include_attributes=False)}:"
                        f"{ast.dump(case.guard, include_attributes=False) if case.guard else ''}"
                    )
                    c_deps = subj_deps | _collect_expr_load_names(case.guard)
                    _walk(case.body, guard_path + ((f"Match.case.{idx}", c_hdr),), c_deps)
            elif isinstance(stmt, ast.Expr):
                if _is_opaque_class_body_expr(stmt.value):
                    opaque_stmts.append((guard_path, dump))
            elif isinstance(stmt, (ast.Pass, ast.Assert, ast.Raise)):
                continue
            else:
                opaque_stmts.append((guard_path, dump))

    _walk(cls_node.body, (), set())

    # Pure intra-class method aliases (e.g. `forward = impl` where `impl` is a method)
    # are synchronized directionally by `_patch_existing_class` using the shared wrapper;
    # keep them out of eager eval_deps so `rebound_symbols` stays minimal and exact.
    for mangled, rhs_names in simple_alias_rhs.items():
        if mangled in eval_deps:
            for rhs in rhs_names:
                if rhs in method_names or _mangle_class_attr(cls_name, rhs) in method_names:
                    eval_deps[mangled].discard(rhs)

    return _ClassMemberInfo(
        entries=entries,
        eval_deps=eval_deps,
        in_control_flow=in_control_flow,
        declared=declared,
        method_names=method_names,
        opaque_stmts=opaque_stmts,
    )


def _extract_module_level_member_entries(
    tree: ast.Module,
) -> dict[str, list[tuple[tuple[tuple[str, str], ...], str]]]:
    """Map module-level bound names to their guard-path-qualified statement dumps."""
    entries: dict[str, list[tuple[tuple[tuple[str, str], ...], str]]] = {}

    def _walk(stmts: Sequence[ast.stmt], guard_path: tuple[tuple[str, str], ...]) -> None:
        for stmt in stmts:
            dump = ast.dump(stmt, include_attributes=False)
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                entries.setdefault(stmt.name, []).append((guard_path, dump))
            elif isinstance(stmt, ast.Assign):
                for t in stmt.targets:
                    t_names, _ = _collect_ast_target_names(t)
                    for n in t_names:
                        entries.setdefault(n, []).append((guard_path, dump))
            elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
                t_names, _ = _collect_ast_target_names(stmt.target)
                for n in t_names:
                    entries.setdefault(n, []).append((guard_path, dump))
            elif isinstance(stmt, ast.AugAssign):
                t_names, _ = _collect_ast_target_names(stmt.target)
                for n in t_names:
                    entries.setdefault(n, []).append((guard_path, dump))
            elif isinstance(stmt, ast.Delete):
                for t in stmt.targets:
                    t_names, _ = _collect_ast_target_names(t)
                    for n in t_names:
                        entries.setdefault(n, []).append((guard_path, dump))
            elif isinstance(stmt, ast.Import):
                for alias in stmt.names:
                    bound = alias.asname or alias.name.split(".", 1)[0]
                    entries.setdefault(bound, []).append((guard_path, dump))
            elif isinstance(stmt, ast.ImportFrom):
                for alias in stmt.names:
                    if alias.name != "*":
                        bound = alias.asname or alias.name
                        entries.setdefault(bound, []).append((guard_path, dump))
            elif isinstance(stmt, ast.If):
                cond_dump = ast.dump(stmt.test, include_attributes=False)
                _walk(stmt.body, guard_path + (("If.body", cond_dump),))
                _walk(stmt.orelse, guard_path + (("If.orelse", cond_dump),))
            elif isinstance(stmt, (ast.For, ast.AsyncFor, ast.While)):
                _walk(stmt.body, guard_path + (("Loop.body", dump),))
                _walk(stmt.orelse, guard_path + (("Loop.orelse", dump),))
            elif isinstance(stmt, (ast.With, ast.AsyncWith)):
                _walk(stmt.body, guard_path + (("With.body", ""),))
            elif isinstance(stmt, ast.Try) or (hasattr(ast, "TryStar") and isinstance(stmt, ast.TryStar)):  # type: ignore[attr-defined]
                _walk(stmt.body, guard_path + (("Try.body", ""),))
                for idx, handler in enumerate(stmt.handlers):
                    _walk(handler.body, guard_path + ((f"Try.except.{idx}", ""),))
                _walk(stmt.orelse, guard_path + (("Try.orelse", ""),))
                _walk(stmt.finalbody, guard_path + (("Try.finally", ""),))
            elif hasattr(ast, "Match") and isinstance(stmt, ast.Match):  # type: ignore[attr-defined]
                for idx, case in enumerate(stmt.cases):
                    _walk(case.body, guard_path + ((f"Match.case.{idx}", ""),))

    _walk(tree.body, ())
    return entries


def _changed_class_members(
    original_source: str,
    new_source: str,
    filename: str,
) -> dict[str, _ClassMemberDiff]:
    """Compute per-class guard-path-aware AST diff preserving runtime class attributes."""
    orig_tree = ast.parse(original_source, filename=filename)
    new_tree = ast.parse(new_source, filename=filename)

    orig_mod_entries = _extract_module_level_member_entries(orig_tree)
    new_mod_entries = _extract_module_level_member_entries(new_tree)
    changed_mod_names: set[str] = {
        name
        for name in (set(orig_mod_entries) | set(new_mod_entries))
        if orig_mod_entries.get(name) != new_mod_entries.get(name)
    }

    orig_classes = {
        node.name: node for node in orig_tree.body if isinstance(node, ast.ClassDef)
    }
    result: dict[str, _ClassMemberDiff] = {}
    for node in new_tree.body:
        if not isinstance(node, ast.ClassDef) or node.name not in orig_classes:
            continue
        cls_name = node.name
        orig_info = _extract_class_member_info(orig_classes[cls_name])
        new_info = _extract_class_member_info(node)

        deleted = orig_info.declared - new_info.declared

        if orig_info.opaque_stmts != new_info.opaque_stmts:
            result[cls_name] = _ClassMemberDiff(
                changed_attrs=None,
                dynamic_attrs=orig_info.declared | new_info.declared,
                deleted_attrs=deleted,
                orig_declared_attrs=orig_info.declared,
            )
            continue

        direct_changed = {
            m_name
            for m_name, new_ent in new_info.entries.items()
            if orig_info.entries.get(m_name) != new_ent
        }
        direct_changed |= _find_reordered_class_body_attrs(orig_classes[cls_name], node)

        # Propagate eager class-body evaluation dependencies (e.g. `_k = 1->2; helper = bind(_k)`
        # or `if FLAG:` when module-level `FLAG` changed) without touching unrelated siblings
        # such as an unchanged `scale = 1` whose runtime value was set to `Op.scale = 3`.
        tainted_names: set[str] = set(changed_mod_names)
        tainted_names.discard(cls_name)
        for m_name in direct_changed | deleted:
            tainted_names.add(m_name)
            unmangled = _unmangle_class_attr(cls_name, m_name)
            if unmangled:
                tainted_names.add(unmangled)

        changed_set = set(direct_changed)
        propagated: set[str] = set()
        while True:
            newly_added: list[str] = []
            for m_name, deps in new_info.eval_deps.items():
                if m_name in changed_set:
                    continue
                if deps & tainted_names:
                    newly_added.append(m_name)
            if not newly_added:
                break
            for m_name in newly_added:
                changed_set.add(m_name)
                propagated.add(m_name)
                tainted_names.add(m_name)
                unmangled = _unmangle_class_attr(cls_name, m_name)
                if unmangled:
                    tainted_names.add(unmangled)

        dynamic_attrs = (
            changed_set & (orig_info.in_control_flow | new_info.in_control_flow)
        ) | propagated

        result[cls_name] = _ClassMemberDiff(
            changed_attrs=changed_set,
            dynamic_attrs=dynamic_attrs,
            deleted_attrs=deleted,
            orig_declared_attrs=orig_info.declared,
        )
    return result


@contextmanager
def idempotent_custom_op_guard():
    """Run all engine-registered idempotent op-registration guards during AST exec.

    Engine plugins register their framework-specific guards (for example, vLLM's
    ``CustomOp`` / ``PluggableLayer`` ``register`` / ``register_oot`` guard) via
    ``register_idempotent_guard(...)``, keeping ``sglang.srt.hotswap.ast_rebind`` free
    of engine-specific module imports.
    """
    extra_cms = []
    try:
        for factory in list(_EXTRA_IDEMPOTENT_GUARDS):
            cm = factory()
            cm.__enter__()
            extra_cms.append(cm)
        yield
    finally:
        for cm in reversed(extra_cms):
            try:
                cm.__exit__(None, None, None)
            except Exception:
                pass


_FORWARD_DISPATCH_ATTRS = frozenset({
    "forward",
    "forward_oot",
    "_forward_oot",
    "forward_native",
    "forward_cuda",
    "forward_npu",
    "forward_torch_npu",
    "forward_triton",
    "forward_hip",
    "forward_xpu",
    "forward_cpu",
    "forward_tpu",
})

_EXTRA_MODULE_PREFIXES: list[str] = []
_EXTRA_IDEMPOTENT_GUARDS: list[Callable[[], Any]] = []
_EXTRA_INSTANCE_REBINDERS: list[Callable[..., int]] = []


def register_module_prefixes(*prefixes: str) -> None:
    """Register additional engine package prefixes scanned during cross-module propagation."""
    for p in prefixes:
        if p and p not in _EXTRA_MODULE_PREFIXES:
            _EXTRA_MODULE_PREFIXES.append(p)


def register_idempotent_guard(guard_factory: Callable[[], Any]) -> None:
    """Register a context-manager factory invoked during AST re-execution."""
    if guard_factory not in _EXTRA_IDEMPOTENT_GUARDS:
        _EXTRA_IDEMPOTENT_GUARDS.append(guard_factory)


def register_instance_rebinder(rebinder: Callable[..., int]) -> None:
    """Register an engine-specific per-instance method-cache rebinder."""
    if rebinder not in _EXTRA_INSTANCE_REBINDERS:
        _EXTRA_INSTANCE_REBINDERS.append(rebinder)


def clear_engine_hooks() -> None:
    """Clear registered engine prefixes, guards, and instance rebinders (tests only)."""
    _EXTRA_MODULE_PREFIXES.clear()
    _EXTRA_IDEMPOTENT_GUARDS.clear()
    _EXTRA_INSTANCE_REBINDERS.clear()


def _iter_live_objects(roots: Sequence[Any]) -> Iterable[Any]:
    """Yield live module/layer objects from roots (supporting nn.Module.modules() and plain objects)."""
    visited: set[int] = set()
    stack: list[Any] = [r for r in roots if r is not None]
    while stack:
        obj = stack.pop()
        obj_id = id(obj)
        if obj_id in visited:
            continue
        visited.add(obj_id)
        yield obj

        modules_fn = getattr(obj, "modules", None)
        if callable(modules_fn):
            try:
                for sub in modules_fn():
                    if sub is not None and id(sub) not in visited:
                        stack.append(sub)
            except Exception:
                pass

        if isinstance(obj, (list, tuple, set)):
            for item in obj:
                if item is not None and id(item) not in visited:
                    stack.append(item)
        elif isinstance(obj, dict):
            for val in obj.values():
                if val is not None and id(val) not in visited:
                    stack.append(val)
        elif hasattr(obj, "__dict__"):
            for key, val in vars(obj).items():
                if key.startswith("__") or val is None:
                    continue
                if isinstance(val, (int, float, str, bytes, bool)):
                    continue
                if id(val) not in visited:
                    # Only recurse into container-like or module-like attributes to stay bounded.
                    if (
                        hasattr(val, "_forward_method")
                        or callable(getattr(val, "modules", None))
                        or key in {"model", "draft_model", "speculator", "encoder_runner", "layers", "tp_worker", "draft_worker", "model_runner", "model_runner_list"}
                    ):
                        stack.append(val)


def rebind_custom_op_instances(
    model_roots: Sequence[Any],
    old_cls: type,
    attr_name: str,
    prev_fn: Any,
    new_wrapped_fn: Any,
    raw_new_fn: Any,
    restorers: list[Callable[[], None]],
) -> int:
    """Rebind cached ``_forward_method`` on live CustomOp instances (T-27 Python layer).

    - Bound ``types.MethodType`` whose ``__func__`` matches ``prev_fn`` -> rebind in place.
    - Non-``MethodType`` (e.g., ``maybe_compile`` compiled closure) on a forward dispatch
      method -> raise ``ColdRestartRequiredError`` (fail closed).
    """
    prev_raw = _unwrap_counted(prev_fn)
    rebound = 0
    for inst in _iter_live_objects(model_roots):
        if not isinstance(inst, old_cls):
            continue
        if not hasattr(inst, "_forward_method"):
            continue
        cur = getattr(inst, "_forward_method")
        if cur is None:
            continue
        if isinstance(cur, types.MethodType):
            cur_raw = _unwrap_counted(cur.__func__)
            if cur_raw is prev_raw:
                setattr(inst, "_forward_method", types.MethodType(new_wrapped_fn, inst))
                restorers.append(lambda _i=inst, _c=cur: setattr(_i, "_forward_method", _c))
                _COUNTED_SLOTS.append((inst, "_forward_method", raw_new_fn, "method_instance"))
                rebound += 1
        elif attr_name in _FORWARD_DISPATCH_ATTRS:
            raise ColdRestartRequiredError(
                f"Fused/CustomOp instance {type(inst).__name__}._forward_method is "
                f"{type(cur).__name__} (not a bound MethodType; likely maybe_compile "
                f"or compiled closure). Cold restart required."
            )
    for extra_fn in list(_EXTRA_INSTANCE_REBINDERS):
        rebound += int(
            extra_fn(
                model_roots=model_roots,
                old_cls=old_cls,
                attr_name=attr_name,
                prev_fn=prev_fn,
                new_wrapped_fn=new_wrapped_fn,
                raw_new_fn=raw_new_fn,
                restorers=restorers,
            )
            or 0
        )
    return rebound


def _is_type_checking_guard(test: ast.expr) -> bool:
    if isinstance(test, ast.Name) and test.id == "TYPE_CHECKING":
        return True
    if isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING":
        return True
    return False


def _resolve_import_from_module(sm: types.ModuleType, node: ast.ImportFrom) -> str | None:
    """Resolve an absolute or relative ``ast.ImportFrom`` inside module ``sm``."""
    if node.level == 0:
        return node.module or ""
    pkg = getattr(sm, "__package__", None)
    if not isinstance(pkg, str) or not pkg:
        mod_name = getattr(sm, "__name__", "")
        if getattr(sm, "__path__", None) is not None:
            pkg = mod_name
        elif "." in mod_name:
            pkg = mod_name.rsplit(".", 1)[0]
        else:
            pkg = ""
    parts = pkg.split(".") if pkg else []
    up = node.level - 1
    if up > len(parts):
        return None
    base = parts[: len(parts) - up] if up > 0 else parts
    if node.module:
        return ".".join(base + [node.module])
    return ".".join(base)


@dataclass
class _ImportBindingState:
    """Path-merged module-level import bindings.

    - ``explicit[local_name]`` is the set of possible origins across all feasible
      control-flow paths: ``(resolved_module, orig_symbol)`` for ``from`` imports,
      or ``None`` when unbound / locally assigned / deleted / shadowed.
    - ``star[resolved_module]`` records names definitely shadowed after an unresolved star import.
    """

    explicit: dict[str, set[tuple[str, str] | None]]
    star: dict[str, set[str]]

    def copy(self) -> _ImportBindingState:
        return _ImportBindingState(
            explicit={k: set(v) for k, v in self.explicit.items()},
            star={k: set(shadowed) for k, shadowed in self.star.items()},
        )


def _merge_import_states(states: Sequence[_ImportBindingState]) -> _ImportBindingState:
    if not states:
        return _ImportBindingState(explicit={}, star={})
    if len(states) == 1:
        return states[0].copy()

    all_names: set[str] = set()
    all_star_mods: set[str] = set()
    for st in states:
        all_names.update(st.explicit.keys())
        all_star_mods.update(st.star.keys())

    merged_explicit: dict[str, set[tuple[str, str] | None]] = {}
    for name in all_names:
        origins: set[tuple[str, str] | None] = set()
        for st in states:
            if name in st.explicit:
                origins.update(st.explicit[name])
            else:
                origins.add(None)
        merged_explicit[name] = origins

    merged_star: dict[str, set[str]] = {}
    for mod_name in all_star_mods:
        present = [st.star[mod_name] for st in states if mod_name in st.star]
        merged_star[mod_name] = set.intersection(*present)

    return _ImportBindingState(explicit=merged_explicit, star=merged_star)


_STAR_EXPORT_HISTORY: WeakKeyDictionary = WeakKeyDictionary()


def _star_export_names(module: types.ModuleType) -> frozenset[str] | None:
    """Snapshot ordinary star exports at import time without invoking dynamic lookups."""
    namespace = vars(module)
    if "__getattr__" in namespace:
        return None
    if "__all__" in namespace:
        exports = namespace["__all__"]
        if type(exports) in (tuple, list) and all(type(name) is str for name in exports):
            return frozenset(exports)
        return None
    return frozenset(name for name in namespace if isinstance(name, str) and not name.startswith("_"))


def install_star_import_tracking() -> None:
    """Observe module-level star imports in hot-swap processes before model packages load."""
    original_import = builtins.__import__
    if getattr(original_import, "_ma_tracks_star_imports", False):
        return

    def tracking_import(name, globals=None, locals=None, fromlist=(), level=0):
        module = original_import(name, globals, locals, fromlist, level)
        if type(fromlist) is not tuple or len(fromlist) != 1 or type(fromlist[0]) is not str:
            return module
        if fromlist[0] != "*" or type(globals) is not dict or type(globals.get("__name__")) is not str:
            return module
        consumer = sys.modules.get(globals["__name__"])
        if type(consumer) is types.ModuleType and type(module) is types.ModuleType:
            history = _STAR_EXPORT_HISTORY.setdefault(consumer, WeakKeyDictionary())
            exports = _star_export_names(module) if globals is vars(consumer) and locals is globals else None
            # Repeated imports with different exports cannot be represented by one set.
            history[module] = exports if history.get(module, exports) == exports else None
        return module

    tracking_import._ma_tracks_star_imports = True
    builtins.__import__ = tracking_import


def _extract_module_import_bindings(
    sm: types.ModuleType,
) -> _ImportBindingState | None:
    """Parse ``sm`` source into path-merged module-level import bindings.

    Returns ``None`` if source is unavailable or cannot be parsed.
    """
    sm_file = getattr(sm, "__file__", None)
    if isinstance(sm_file, str) and sm_file.endswith((".pyc", ".pyo")):
        try:
            sm_file = inspect.getsourcefile(sm)
        except Exception:
            sm_file = None

    cache_key: tuple[str, int, int] | None = None
    source: str | None = None
    filename = "<unknown>"

    if isinstance(sm_file, str) and sm_file:
        filename = sm_file
        p = Path(sm_file)
        try:
            if p.is_file():
                st = p.stat()
                cache_key = (str(p), st.st_mtime_ns, st.st_size)
                cached = _MODULE_IMPORT_CACHE.get(cache_key)
                if cached is not None:
                    return cached
                source = p.read_text(encoding="utf-8", errors="replace")
        except OSError:
            source = None
        if source is None:
            lines = linecache.getlines(sm_file)
            if lines:
                source = "".join(lines)

    if source is None:
        return None

    try:
        tree = ast.parse(source, filename=filename)
    except SyntaxError:
        return None

    def _invalidate_local(state: _ImportBindingState, name: str) -> None:
        state.explicit[name] = {None}
        for shadowed in state.star.values():
            shadowed.add(name)

    has_star_import = False

    def _walk(stmts: Sequence[ast.stmt], state: _ImportBindingState) -> _ImportBindingState:
        nonlocal has_star_import
        cur = state
        for stmt in stmts:
            if isinstance(stmt, ast.ImportFrom):
                target_mod = _resolve_import_from_module(sm, stmt)
                if not target_mod:
                    continue
                if stmt.names[0].name == "*":
                    has_star_import = True
                    source_module = sys.modules.get(target_mod)
                    exports = None
                    if type(source_module) is types.ModuleType:
                        exports = _STAR_EXPORT_HISTORY.get(sm, {}).get(source_module)
                    if exports is None:
                        # An unresolved export list might shadow an earlier binding.
                        for origins in cur.explicit.values():
                            origins.add(None)
                        cur.star[target_mod] = set()
                        continue
                    names = [(name, name) for name in exports]
                else:
                    names = [(alias.name, alias.asname or alias.name) for alias in stmt.names]
                for original_name, local_name in names:
                    cur.explicit[local_name] = {(target_mod, original_name)}
                    for shadowed in cur.star.values():
                        shadowed.add(local_name)
            elif isinstance(stmt, ast.Import):
                for alias in stmt.names:
                    local_name = alias.asname or alias.name.split(".", 1)[0]
                    _invalidate_local(cur, local_name)
            elif isinstance(stmt, ast.Assign):
                for target in stmt.targets:
                    t_names, _ = _collect_ast_target_names(target)
                    for n in t_names:
                        _invalidate_local(cur, n)
            elif isinstance(stmt, ast.AnnAssign):
                if stmt.value is not None:
                    t_names, _ = _collect_ast_target_names(stmt.target)
                    for n in t_names:
                        _invalidate_local(cur, n)
            elif isinstance(stmt, ast.AugAssign):
                t_names, _ = _collect_ast_target_names(stmt.target)
                for n in t_names:
                    _invalidate_local(cur, n)
            elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                _invalidate_local(cur, stmt.name)
            elif isinstance(stmt, ast.Delete):
                for target in stmt.targets:
                    t_names, _ = _collect_ast_target_names(target)
                    for n in t_names:
                        _invalidate_local(cur, n)
            elif isinstance(stmt, ast.If):
                if _is_type_checking_guard(stmt.test):
                    cur = _walk(stmt.orelse, cur)
                elif isinstance(stmt.test, ast.Constant) and isinstance(stmt.test.value, bool):
                    cur = _walk(stmt.body if stmt.test.value else stmt.orelse, cur)
                else:
                    s_true = _walk(stmt.body, cur.copy())
                    s_false = _walk(stmt.orelse, cur.copy())
                    cur = _merge_import_states((s_true, s_false))
            elif isinstance(stmt, (ast.For, ast.AsyncFor, ast.While)):
                s_iter = cur.copy()
                if isinstance(stmt, (ast.For, ast.AsyncFor)):
                    t_names, _ = _collect_ast_target_names(stmt.target)
                    for n in t_names:
                        _invalidate_local(s_iter, n)
                s_iter = _walk(stmt.body, s_iter)
                s_after = _merge_import_states((cur, s_iter))
                if stmt.orelse:
                    s_else = _walk(stmt.orelse, s_after.copy())
                    cur = _merge_import_states((s_after, s_else))
                else:
                    cur = s_after
            elif isinstance(stmt, (ast.With, ast.AsyncWith)):
                for item in stmt.items:
                    if item.optional_vars is not None:
                        t_names, _ = _collect_ast_target_names(item.optional_vars)
                        for n in t_names:
                            _invalidate_local(cur, n)
                cur = _walk(stmt.body, cur)
            elif isinstance(stmt, ast.Try) or (hasattr(ast, "TryStar") and isinstance(stmt, ast.TryStar)):  # type: ignore[attr-defined]
                s_before = cur.copy()
                s_body = _walk(stmt.body, cur.copy())
                s_ok = _walk(stmt.orelse, s_body.copy())
                exits: list[_ImportBindingState] = [s_ok]
                if stmt.handlers:
                    s_handler_in = _merge_import_states((s_before, s_body))
                    for handler in stmt.handlers:
                        s_h = s_handler_in.copy()
                        if handler.name:
                            _invalidate_local(s_h, handler.name)
                        exits.append(_walk(handler.body, s_h))
                cur = _merge_import_states(exits)
                if stmt.finalbody:
                    cur = _walk(stmt.finalbody, cur)
            elif hasattr(ast, "Match") and isinstance(stmt, ast.Match):  # type: ignore[attr-defined]
                case_exits: list[_ImportBindingState] = []
                has_irrefutable = False
                for case in stmt.cases:
                    pat = case.pattern
                    if (
                        case.guard is None
                        and hasattr(ast, "MatchAs")
                        and isinstance(pat, ast.MatchAs)  # type: ignore[attr-defined]
                        and pat.pattern is None
                    ):
                        has_irrefutable = True
                    case_exits.append(_walk(case.body, cur.copy()))
                if not has_irrefutable:
                    case_exits.append(cur.copy())
                cur = _merge_import_states(case_exits)
        return cur

    result = _walk(tree.body, _ImportBindingState(explicit={}, star={}))
    # Re-imports may make previously observed star bindings ambiguous.
    if cache_key is not None and not has_star_import:
        _MODULE_IMPORT_CACHE[cache_key] = result
    return result


def _classify_import_binding(
    bindings_info: _ImportBindingState,
    attr_key: str,
    src_mod: str,
    src_sym: str,
) -> str:
    """Classify ``attr_key``'s import origin relative to ``(src_mod, src_sym)``.

    Returns:
    - ``"confirmed"``: every feasible control-flow path binds ``attr_key`` uniquely to ``(src_mod, src_sym)``;
    - ``"ambiguous"``: ``(src_mod, src_sym)`` is one possible origin (e.g. conditional ``if/else`` or
      ``try/except`` import), but other paths bind another module/value or leave it unbound;
    - ``"unrelated"``: ``attr_key`` cannot originate from ``(src_mod, src_sym)``.
    """
    explicit_origins = bindings_info.explicit.get(attr_key)
    possible_via_explicit = explicit_origins is not None and (src_mod, src_sym) in explicit_origins

    star_entry = bindings_info.star.get(src_mod) if attr_key == src_sym else None
    possible_via_star = star_entry is not None and attr_key not in star_entry

    if not possible_via_explicit and not possible_via_star:
        return "unrelated"

    if explicit_origins == {(src_mod, src_sym)}:
        return "confirmed"

    return "ambiguous"


def _is_module_owned_callable(obj: Any, module_name: str) -> bool:
    """Return True if ``obj`` is a FunctionType or Triton kernel defined in ``module_name``."""
    raw = _unwrap_counted(obj)
    if isinstance(raw, types.FunctionType):
        return getattr(raw, "__module__", None) == module_name
    if _is_triton_like_kernel(raw):
        inner = getattr(raw, "fn", None)
        if isinstance(inner, types.FunctionType):
            return getattr(inner, "__module__", None) == module_name
        return getattr(raw, "__module__", None) == module_name
    return False


def _is_non_workspace_dir(dir_path: Path) -> bool:
    """Return True if ``dir_path`` belongs to Python stdlib or third-party site-packages."""
    parts = set(dir_path.parts)
    if "site-packages" in parts or "dist-packages" in parts:
        return True
    for key in ("stdlib", "platstdlib"):
        raw = sysconfig.get_paths().get(key)
        if not raw:
            continue
        try:
            stdlib_dir = Path(raw).resolve()
            if dir_path == stdlib_dir or stdlib_dir in dir_path.parents:
                return True
        except OSError:
            continue
    return False


def _module_parent_dir(mod: Any) -> Path | None:
    mod_file = getattr(mod, "__file__", None)
    if not isinstance(mod_file, str) or not mod_file:
        return None
    try:
        return Path(mod_file).resolve().parent
    except OSError:
        return None


def _sync_cross_module_aliases(
    module_name: str,
    symbol_name: str,
    old_val: Any,
    new_val: Any,
    restorers: list[Callable[[], None]],
    *,
    allow_identity_fallback: bool = False,
) -> int:
    """Propagate module-level replacement to verified cross-module import bindings.

    For non-callable data (e.g. ints, strings, booleans) and callables that may still
    be referenced under another name, ONLY path-unambiguous ``from <mod> import <sym>``
    bindings (plus confirmed re-export chains) are updated so independent constants with
    shared Python interned identities (e.g. small integers) are never corrupted.

    If a consumer module holds ``old_val`` under a conditional/ambiguous import whose
    possible origins include ``(src_mod, src_sym)`` and identity cannot uniquely prove
    ownership, fails closed with ``ColdRestartRequiredError`` rather than silently
    leaving the consumer on a stale constant or corrupting an unrelated branch.
    """
    if old_val is new_val:
        return 0
    old_raw = _unwrap_counted(old_val)
    top_pkg = module_name.split(".", 1)[0]
    prefixes = tuple(dict.fromkeys((*_EXTRA_MODULE_PREFIXES, top_pkg)))
    src_parent_dir = _module_parent_dir(sys.modules.get(module_name))
    if src_parent_dir is not None and _is_non_workspace_dir(src_parent_dir):
        src_parent_dir = None

    worklist: deque[tuple[str, str, bool]] = deque([(module_name, symbol_name, allow_identity_fallback)])
    visited_edges: set[tuple[str, str]] = {(module_name, symbol_name)}
    updated_slots: set[tuple[str, str]] = set()
    synced = 0

    while worklist:
        src_mod, src_sym, id_fallback = worklist.popleft()
        for mod_name, sm in list(sys.modules.items()):
            if sm is None or mod_name == src_mod or mod_name == module_name:
                continue
            in_prefix = mod_name in prefixes or any(mod_name.startswith(p + ".") for p in prefixes)
            if not in_prefix:
                if src_parent_dir is None:
                    continue
                sm_parent = _module_parent_dir(sm)
                if sm_parent is None or sm_parent != src_parent_dir:
                    continue
            mod_dict = getattr(sm, "__dict__", None)
            if not isinstance(mod_dict, dict):
                continue

            matched_items: list[tuple[str, Any]] = []
            for attr_key, cur in list(mod_dict.items()):
                if attr_key.startswith("__"):
                    continue
                if (mod_name, attr_key) in updated_slots:
                    continue
                if cur is old_val or _unwrap_counted(cur) is old_raw:
                    matched_items.append((attr_key, cur))
            if not matched_items:
                continue

            if not id_fallback:
                bindings_info = _extract_module_import_bindings(sm)
                if bindings_info is None:
                    continue
                confirmed_items: list[tuple[str, Any]] = []
                for attr_key, cur in matched_items:
                    status = _classify_import_binding(bindings_info, attr_key, src_mod, src_sym)
                    if status == "confirmed":
                        confirmed_items.append((attr_key, cur))
                    elif status == "ambiguous":
                        raise ColdRestartRequiredError(
                            f"Conditional/ambiguous import binding for `{mod_name}.{attr_key}` "
                            f"may reference updated `{src_mod}.{src_sym}` (cannot verify active "
                            f"branch safely without cold_restart)."
                        )
                matched_items = confirmed_items
                if not matched_items:
                    continue

            for attr_key, cur in matched_items:
                updated_slots.add((mod_name, attr_key))
                setattr(sm, attr_key, new_val)
                restorers.append(lambda _m=sm, _k=attr_key, _v=cur: setattr(_m, _k, _v))
                raw_new = _unwrap_counted(new_val)
                if getattr(new_val, "_ma_counted", False):
                    _COUNTED_SLOTS.append((sm, attr_key, raw_new, "attr"))
                synced += 1
                if not id_fallback and (mod_name, attr_key) not in visited_edges:
                    visited_edges.add((mod_name, attr_key))
                    worklist.append((mod_name, attr_key, False))
    return synced


def _collect_top_level_binding_indices(
    tree: ast.Module,
) -> tuple[dict[str, list[int]], set[str], list[int]]:
    """Map each module-level bound name to the top-level statement indices that bind/delete it.

    Returns ``(binding_indices, conditional_names, star_import_indices)`` where:
    - ``binding_indices[name]`` lists distinct top-level ``tree.body`` indices touching ``name``;
    - ``conditional_names`` records names touched inside control-flow statements (not
      unconditional single top-level bindings);
    - ``star_import_indices`` lists top-level indices containing ``from ... import *``.
    """
    binding_indices: dict[str, list[int]] = {}
    conditional_names: set[str] = set()
    star_indices: list[int] = []

    def _add(name: str, idx: int, *, conditional: bool) -> None:
        lst = binding_indices.setdefault(name, [])
        if not lst or lst[-1] != idx:
            lst.append(idx)
        if conditional:
            conditional_names.add(name)

    def _walk(stmts: Sequence[ast.stmt], top_idx: int, *, conditional: bool) -> None:
        for s in stmts:
            if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                _add(s.name, top_idx, conditional=conditional)
            elif isinstance(s, ast.Assign):
                for t in s.targets:
                    t_names, _ = _collect_ast_target_names(t)
                    for n in t_names:
                        _add(n, top_idx, conditional=conditional)
            elif isinstance(s, ast.AnnAssign) and s.value is not None:
                t_names, _ = _collect_ast_target_names(s.target)
                for n in t_names:
                    _add(n, top_idx, conditional=conditional)
            elif isinstance(s, ast.AugAssign):
                t_names, _ = _collect_ast_target_names(s.target)
                for n in t_names:
                    _add(n, top_idx, conditional=conditional)
            elif isinstance(s, ast.Delete):
                for t in s.targets:
                    t_names, _ = _collect_ast_target_names(t)
                    for n in t_names:
                        _add(n, top_idx, conditional=conditional)
            elif isinstance(s, ast.Import):
                for a in s.names:
                    _add(a.asname or a.name.split(".", 1)[0], top_idx, conditional=conditional)
            elif isinstance(s, ast.ImportFrom):
                for a in s.names:
                    if a.name == "*":
                        if not star_indices or star_indices[-1] != top_idx:
                            star_indices.append(top_idx)
                    else:
                        _add(a.asname or a.name, top_idx, conditional=conditional)
            elif isinstance(s, (ast.If, ast.For, ast.AsyncFor, ast.While)):
                if isinstance(s, (ast.For, ast.AsyncFor)):
                    t_names, _ = _collect_ast_target_names(s.target)
                    for n in t_names:
                        _add(n, top_idx, conditional=True)
                _walk(s.body, top_idx, conditional=True)
                _walk(s.orelse, top_idx, conditional=True)
            elif isinstance(s, (ast.With, ast.AsyncWith)):
                for item in s.items:
                    if item.optional_vars is not None:
                        t_names, _ = _collect_ast_target_names(item.optional_vars)
                        for n in t_names:
                            _add(n, top_idx, conditional=True)
                _walk(s.body, top_idx, conditional=True)
            elif isinstance(s, ast.Try) or (hasattr(ast, "TryStar") and isinstance(s, ast.TryStar)):  # type: ignore[attr-defined]
                _walk(s.body, top_idx, conditional=True)
                for h in s.handlers:
                    if h.name:
                        _add(h.name, top_idx, conditional=True)
                    _walk(h.body, top_idx, conditional=True)
                _walk(s.orelse, top_idx, conditional=True)
                _walk(s.finalbody, top_idx, conditional=True)
            elif hasattr(ast, "Match") and isinstance(s, ast.Match):  # type: ignore[attr-defined]
                for case in s.cases:
                    _walk(case.body, top_idx, conditional=True)

    for idx, stmt in enumerate(tree.body):
        _walk([stmt], idx, conditional=False)

    return binding_indices, conditional_names, star_indices


def _extract_module_level_aliases_from_tree(tree: ast.Module) -> tuple[dict[str, str], set[int]]:
    """Extract provably ordered, single-assignment top-level aliases ``alias = target``.

    An alias ``alias = target`` at statement index ``idx`` is accepted ONLY when:
    1. ``alias`` is bound unconditionally once across the module (at ``idx``);
    2. ``target`` is bound unconditionally once across the module (at ``target_idx``);
    3. ``target_idx < idx`` (strict execution order);
    4. No star import appears after ``target_idx`` that could rebind either name.
    """
    binding_indices, conditional_names, star_indices = _collect_top_level_binding_indices(tree)
    aliases: dict[str, str] = {}
    alias_stmt_indices: set[int] = set()

    def _can_alias(lhs_name: str, target_name: str, idx: int) -> bool:
        if lhs_name == target_name:
            return False
        if lhs_name in conditional_names or target_name in conditional_names:
            return False
        if binding_indices.get(lhs_name) != [idx]:
            return False
        target_locs = binding_indices.get(target_name)
        if not target_locs or len(target_locs) != 1:
            return False
        target_idx = target_locs[0]
        if target_idx >= idx:
            return False
        if any(s_idx > target_idx for s_idx in star_indices):
            return False
        return True

    for idx, stmt in enumerate(tree.body):
        if (
            isinstance(stmt, ast.Assign)
            and isinstance(stmt.value, ast.Name)
            and all(isinstance(lhs, ast.Name) for lhs in stmt.targets)
        ):
            target_name = stmt.value.id
            lhs_names = [lhs.id for lhs in stmt.targets if isinstance(lhs, ast.Name)]
            if lhs_names and all(_can_alias(n, target_name, idx) for n in lhs_names):
                for n in lhs_names:
                    aliases[n] = target_name
                alias_stmt_indices.add(idx)
        elif (
            isinstance(stmt, ast.AnnAssign)
            and isinstance(stmt.target, ast.Name)
            and isinstance(stmt.value, ast.Name)
        ):
            if _can_alias(stmt.target.id, stmt.value.id, idx):
                aliases[stmt.target.id] = stmt.value.id
                alias_stmt_indices.add(idx)

    return aliases, alias_stmt_indices


def _extract_module_level_aliases(source: str, filename: str) -> dict[str, str]:
    """Extract unconditional top-level simple symbol aliases ``alias = target`` from module AST."""
    tree = ast.parse(source, filename=filename)
    aliases, _ = _extract_module_level_aliases_from_tree(tree)
    return aliases


def _collect_target_load_names(target: ast.AST) -> set[str]:
    """Collect Name(Load) references embedded in assignment/delete targets (e.g. ``REG[KEY] = v``)."""
    if isinstance(target, ast.Name):
        return set()
    if isinstance(target, (ast.Tuple, ast.List)):
        loads: set[str] = set()
        for elt in target.elts:
            loads.update(_collect_target_load_names(elt))
        return loads
    if isinstance(target, ast.Starred):
        return _collect_target_load_names(target.value)
    return _collect_expr_load_names(target)


def _collect_top_level_stmt_eager_deps(stmt: ast.stmt, *, local_bound: set[str] | None = None) -> set[str]:
    """Collect module-scope Name(Load) ids eagerly evaluated when ``stmt`` runs at import time."""
    shadowed = set(local_bound) if local_bound else set()

    def _filter(names: set[str]) -> set[str]:
        return names - shadowed if shadowed else names

    if isinstance(stmt, ast.Assign):
        deps = _collect_expr_load_names(stmt.value)
        for t in stmt.targets:
            deps.update(_collect_target_load_names(t))
        return _filter(deps)
    if isinstance(stmt, ast.AnnAssign):
        deps = _collect_target_load_names(stmt.target)
        if stmt.value is not None:
            deps.update(_collect_expr_load_names(stmt.value))
        return _filter(deps)
    if isinstance(stmt, ast.AugAssign):
        t_names, _ = _collect_ast_target_names(stmt.target)
        deps = set(t_names) | _collect_target_load_names(stmt.target) | _collect_expr_load_names(stmt.value)
        return _filter(deps)
    if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return _filter(_collect_stmt_eager_deps(stmt))
    if isinstance(stmt, ast.ClassDef):
        deps = _filter(_collect_stmt_eager_deps(stmt))
        cls_local = set(shadowed)
        for sub in stmt.body:
            deps.update(_collect_top_level_stmt_eager_deps(sub, local_bound=cls_local))
            if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                cls_local.add(sub.name)
            elif isinstance(sub, ast.Assign):
                for t in sub.targets:
                    t_names, _ = _collect_ast_target_names(t)
                    cls_local.update(t_names)
            elif isinstance(sub, ast.AnnAssign) and sub.value is not None:
                t_names, _ = _collect_ast_target_names(sub.target)
                cls_local.update(t_names)
        return deps
    if isinstance(stmt, ast.Expr):
        if isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str):
            return set()
        return _filter(_collect_expr_load_names(stmt.value))
    if isinstance(stmt, ast.Delete):
        deps = set()
        for t in stmt.targets:
            deps.update(_collect_target_load_names(t))
        return _filter(deps)
    if isinstance(stmt, ast.Assert):
        return _filter(_collect_expr_load_names(stmt.test) | _collect_expr_load_names(stmt.msg))
    if isinstance(stmt, ast.If):
        if _is_type_checking_guard(stmt.test):
            return set()
        if isinstance(stmt.test, ast.Constant) and stmt.test.value is False:
            return set()
        deps = _filter(_collect_expr_load_names(stmt.test))
        for sub in stmt.body:
            deps.update(_collect_top_level_stmt_eager_deps(sub, local_bound=shadowed))
        for sub in stmt.orelse:
            deps.update(_collect_top_level_stmt_eager_deps(sub, local_bound=shadowed))
        return deps
    if isinstance(stmt, (ast.For, ast.AsyncFor)):
        deps = _filter(_collect_expr_load_names(stmt.iter) | _collect_target_load_names(stmt.target))
        for sub in stmt.body:
            deps.update(_collect_top_level_stmt_eager_deps(sub, local_bound=shadowed))
        for sub in stmt.orelse:
            deps.update(_collect_top_level_stmt_eager_deps(sub, local_bound=shadowed))
        return deps
    if isinstance(stmt, ast.While):
        deps = _filter(_collect_expr_load_names(stmt.test))
        for sub in stmt.body:
            deps.update(_collect_top_level_stmt_eager_deps(sub, local_bound=shadowed))
        for sub in stmt.orelse:
            deps.update(_collect_top_level_stmt_eager_deps(sub, local_bound=shadowed))
        return deps
    if isinstance(stmt, (ast.With, ast.AsyncWith)):
        deps = set()
        for item in stmt.items:
            deps.update(_filter(_collect_expr_load_names(item.context_expr)))
            if item.optional_vars is not None:
                deps.update(_filter(_collect_target_load_names(item.optional_vars)))
        for sub in stmt.body:
            deps.update(_collect_top_level_stmt_eager_deps(sub, local_bound=shadowed))
        return deps
    if isinstance(stmt, ast.Try) or (hasattr(ast, "TryStar") and isinstance(stmt, ast.TryStar)):  # type: ignore[attr-defined]
        deps = set()
        for sub in stmt.body:
            deps.update(_collect_top_level_stmt_eager_deps(sub, local_bound=shadowed))
        for handler in stmt.handlers:
            deps.update(_filter(_collect_expr_load_names(handler.type)))
            for sub in handler.body:
                deps.update(_collect_top_level_stmt_eager_deps(sub, local_bound=shadowed))
        for sub in stmt.orelse:
            deps.update(_collect_top_level_stmt_eager_deps(sub, local_bound=shadowed))
        for sub in stmt.finalbody:
            deps.update(_collect_top_level_stmt_eager_deps(sub, local_bound=shadowed))
        return deps
    if hasattr(ast, "Match") and isinstance(stmt, ast.Match):  # type: ignore[attr-defined]
        deps = _filter(_collect_expr_load_names(stmt.subject))
        for case in stmt.cases:
            deps.update(_filter(_collect_expr_load_names(case.guard)))
            for sub in case.body:
                deps.update(_collect_top_level_stmt_eager_deps(sub, local_bound=shadowed))
        return deps
    return set()


def _describe_top_level_stmt(stmt: ast.stmt) -> str:
    if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return f"{type(stmt).__name__} `{stmt.name}`"
    if isinstance(stmt, ast.Assign):
        names: list[str] = []
        for t in stmt.targets:
            t_names, _ = _collect_ast_target_names(t)
            names.extend(t_names)
        if names:
            return f"assignment `{', '.join(names)}`"
    if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
        return f"assignment `{stmt.target.id}`"
    if isinstance(stmt, ast.AugAssign) and isinstance(stmt.target, ast.Name):
        return f"augmented assignment `{stmt.target.id}`"
    return f"top-level `{type(stmt).__name__}`"


def _stmt_has_eager_side_effect(stmt: ast.stmt) -> bool:
    """Return True if executing ``stmt`` at module top level may produce order-sensitive side effects."""
    if isinstance(stmt, ast.Pass):
        return False
    if isinstance(stmt, ast.Expr):
        return not (isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str))
    if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
        if stmt.decorator_list:
            return True
        return any(
            isinstance(n, ast.Call)
            for expr in (*stmt.args.defaults, *(d for d in stmt.args.kw_defaults if d is not None))
            for n in ast.walk(expr)
        )
    if isinstance(stmt, ast.ClassDef):
        if stmt.decorator_list:
            return True
        for sub in stmt.body:
            if not isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)) and _stmt_has_eager_side_effect(sub):
                return True
        return False
    if isinstance(stmt, ast.Assign):
        return any(isinstance(n, ast.Call) for n in ast.walk(stmt.value))
    if isinstance(stmt, ast.AnnAssign):
        return stmt.value is not None and any(isinstance(n, ast.Call) for n in ast.walk(stmt.value))
    if isinstance(stmt, ast.AugAssign):
        return True
    if isinstance(stmt, (ast.Import, ast.ImportFrom)):
        return isinstance(stmt, ast.ImportFrom) and any(a.name == "*" for a in stmt.names)
    if isinstance(stmt, ast.If):
        if _is_type_checking_guard(stmt.test) or (isinstance(stmt.test, ast.Constant) and stmt.test.value is False):
            return False
        return True
    return True


def _stmt_top_level_writes(stmt: ast.stmt) -> set[str]:
    bindings, _, _ = _collect_top_level_binding_indices(ast.Module(body=[stmt], type_ignores=[]))
    return set(bindings.keys())


def _find_reordered_top_level_conflicts(
    orig_tree: ast.Module,
    new_tree: ast.Module,
) -> list[tuple[str, list[str]]]:
    """Detect unchanged top-level statements whose relative order inverted across a data/effect dependency."""
    orig_queues: dict[str, deque[int]] = {}
    for o_idx, node in enumerate(orig_tree.body):
        d = ast.dump(node, include_attributes=False)
        orig_queues.setdefault(d, deque()).append(o_idx)

    # Match unchanged statements in FIFO order: list of (orig_idx, new_idx, stmt).
    matched: list[tuple[int, int, ast.stmt]] = []
    for n_idx, node in enumerate(new_tree.body):
        d = ast.dump(node, include_attributes=False)
        q = orig_queues.get(d)
        if q:
            o_idx = q.popleft()
            matched.append((o_idx, n_idx, node))

    # Fast path: strictly increasing orig_idx means zero relative reordering among unchanged stmts.
    is_ordered = all(matched[i][0] < matched[i + 1][0] for i in range(len(matched) - 1))
    if is_ordered:
        return []

    meta = [
        (
            o_idx,
            n_idx,
            stmt,
            _stmt_top_level_writes(stmt),
            _collect_top_level_stmt_eager_deps(stmt),
            _stmt_has_eager_side_effect(stmt),
        )
        for o_idx, n_idx, stmt in matched
    ]

    conflicts: list[tuple[str, list[str]]] = []
    for i in range(len(meta)):
        o_a, n_a, stmt_a, w_a, r_a, se_a = meta[i]
        for j in range(i + 1, len(meta)):
            o_b, n_b, stmt_b, w_b, r_b, se_b = meta[j]
            # matched is sorted by n_idx (n_a < n_b), so o_a > o_b means stmt_b preceded stmt_a in orig
            # and moved after stmt_a in new.
            if o_a <= o_b:
                continue
            shared = sorted((w_a & w_b) | (w_a & r_b) | (r_a & w_b))
            if shared:
                conflicts.append(
                    (
                        f"reordered {_describe_top_level_stmt(stmt_b)} across {_describe_top_level_stmt(stmt_a)}",
                        shared,
                    )
                )
            elif (se_a and (se_b or bool(w_b) or bool(r_b))) or (se_b and (se_a or bool(w_a) or bool(r_a))):
                conflicts.append(
                    (
                        f"reordered side-effecting {_describe_top_level_stmt(stmt_b)} across {_describe_top_level_stmt(stmt_a)}",
                        sorted((w_a | w_b | r_a | r_b))[:3] or ["<side_effect>"],
                    )
                )
    return conflicts


def _find_reordered_class_body_attrs(orig_cls: ast.ClassDef, new_cls: ast.ClassDef) -> set[str]:
    """Return mangled class attribute names affected by order-sensitive statement reordering in class body."""
    orig_queues: dict[str, deque[int]] = {}
    for o_idx, node in enumerate(orig_cls.body):
        d = ast.dump(node, include_attributes=False)
        orig_queues.setdefault(d, deque()).append(o_idx)

    matched: list[tuple[int, int, ast.stmt]] = []
    for n_idx, node in enumerate(new_cls.body):
        d = ast.dump(node, include_attributes=False)
        q = orig_queues.get(d)
        if q:
            matched.append((q.popleft(), n_idx, node))

    if all(matched[i][0] < matched[i + 1][0] for i in range(len(matched) - 1)):
        return set()

    cls_name = new_cls.name
    meta = [
        (
            o_idx,
            _stmt_top_level_writes(stmt),
            _collect_top_level_stmt_eager_deps(stmt),
            _stmt_has_eager_side_effect(stmt),
        )
        for o_idx, _n_idx, stmt in matched
    ]
    affected: set[str] = set()
    for i in range(len(meta)):
        o_a, w_a, r_a, se_a = meta[i]
        for j in range(i + 1, len(meta)):
            o_b, w_b, r_b, se_b = meta[j]
            if o_a <= o_b:
                continue
            if (
                (w_a & w_b)
                or (w_a & r_b)
                or (r_a & w_b)
                or (se_a and (se_b or bool(w_b) or bool(r_b)))
                or (se_b and (se_a or bool(w_a) or bool(r_a)))
            ):
                for raw_name in w_a | w_b:
                    affected.add(_mangle_class_attr(cls_name, raw_name))
    return affected


def find_unchanged_top_level_eager_deps(
    orig_tree: ast.Module,
    new_tree: ast.Module,
) -> list[tuple[str, list[str]]]:
    """Detect unchanged top-level statements with eager import-time deps on changed module symbols,
    multi-assigned modified symbols, or order-sensitive reordering among unchanged top-level statements.

    Pure unconditional top-level aliases (``ALIAS = TARGET``) are excluded because
    ``apply_module_hot_code`` synchronizes them directly. In-place-patched top-level
    classes are excluded from taint because their class object identity is preserved.
    """
    conflicts: list[tuple[str, list[str]]] = _find_reordered_top_level_conflicts(orig_tree, new_tree)

    orig_entries = _extract_module_level_member_entries(orig_tree)
    new_entries = _extract_module_level_member_entries(new_tree)
    changed_names: set[str] = {
        name
        for name in (set(orig_entries) | set(new_entries))
        if orig_entries.get(name) != new_entries.get(name)
    }
    if not changed_names:
        return conflicts

    orig_top_classes = {
        s.name for s in orig_tree.body if isinstance(s, ast.ClassDef)
    }
    new_top_classes = {
        s.name for s in new_tree.body if isinstance(s, ast.ClassDef)
    }
    in_place_classes = orig_top_classes & new_top_classes

    tainted: set[str] = changed_names - in_place_classes
    if not tainted:
        return conflicts

    orig_bindings, _, _ = _collect_top_level_binding_indices(orig_tree)
    new_bindings, _, _ = _collect_top_level_binding_indices(new_tree)
    for name in sorted(tainted):
        if len(orig_bindings.get(name, ())) > 1 or len(new_bindings.get(name, ())) > 1:
            conflicts.append((f"multi-assigned symbol `{name}`", [name]))

    orig_aliases, _ = _extract_module_level_aliases_from_tree(orig_tree)
    pure_aliases, pure_alias_indices = _extract_module_level_aliases_from_tree(new_tree)
    safe_alias_indices: set[int] = set()
    for idx in pure_alias_indices:
        stmt = new_tree.body[idx]
        if isinstance(stmt, ast.Assign):
            lhs_names = [t.id for t in stmt.targets if isinstance(t, ast.Name)]
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            lhs_names = [stmt.target.id]
        else:
            lhs_names = []
        if lhs_names and all(orig_aliases.get(n) == pure_aliases.get(n) for n in lhs_names):
            safe_alias_indices.add(idx)

    while True:
        added = False
        for alias_name, target_name in pure_aliases.items():
            if target_name in tainted and alias_name not in tainted:
                tainted.add(alias_name)
                added = True
        if not added:
            break

    # Identify unchanged top-level statements with the exact same multiset matching as changed_module_code.
    remaining_dumps: dict[str, int] = {}
    for node in orig_tree.body:
        d = ast.dump(node, include_attributes=False)
        remaining_dumps[d] = remaining_dumps.get(d, 0) + 1

    for idx, node in enumerate(new_tree.body):
        d = ast.dump(node, include_attributes=False)
        if remaining_dumps.get(d, 0) <= 0:
            continue
        remaining_dumps[d] -= 1
        if idx in safe_alias_indices:
            continue
        eager_deps = _collect_top_level_stmt_eager_deps(node)
        hit = sorted(eager_deps & tainted)
        if hit:
            conflicts.append((_describe_top_level_stmt(node), hit))
    return conflicts


def _rebind_fn_class_closure(
    fn: types.FunctionType,
    old_cls: type,
    new_cls: type,
    seen: dict[int, Any],
) -> types.FunctionType:
    """Rebind zero-arg ``super()`` ``__class__`` closure cells from ``new_cls`` to preserved ``old_cls``."""
    fid = id(fn)
    if fid in seen:
        return seen[fid]

    new_closure = fn.__closure__
    changed = False
    if fn.__closure__:
        freevars = fn.__code__.co_freevars
        rebuilt_cells = []
        for idx, cell in enumerate(fn.__closure__):
            var_name = freevars[idx] if idx < len(freevars) else ""
            try:
                cell_val = cell.cell_contents
            except ValueError:
                rebuilt_cells.append(cell)
                continue
            if var_name == "__class__" and cell_val is new_cls:
                rebuilt_cells.append(types.CellType(old_cls))
                changed = True
            elif isinstance(cell_val, types.FunctionType):
                new_inner = _rebind_fn_class_closure(cell_val, old_cls, new_cls, seen)
                if new_inner is not cell_val:
                    rebuilt_cells.append(types.CellType(new_inner))
                    changed = True
                else:
                    rebuilt_cells.append(cell)
            else:
                rebuilt_cells.append(cell)
        if changed:
            new_closure = tuple(rebuilt_cells)

    new_dict: dict[str, Any] | None = None
    if fn.__dict__:
        rebuilt_dict = {}
        dict_changed = False
        for k, v in fn.__dict__.items():
            if isinstance(v, types.FunctionType):
                nv = _rebind_fn_class_closure(v, old_cls, new_cls, seen)
                if nv is not v:
                    dict_changed = True
                rebuilt_dict[k] = nv
            else:
                rebuilt_dict[k] = v
        if dict_changed:
            changed = True
            new_dict = rebuilt_dict

    if not changed:
        return fn

    rebound = types.FunctionType(
        fn.__code__,
        fn.__globals__,
        fn.__name__,
        fn.__defaults__,
        new_closure,
    )
    rebound.__kwdefaults__ = fn.__kwdefaults__
    rebound.__annotations__ = dict(fn.__annotations__)
    rebound.__doc__ = fn.__doc__
    rebound.__qualname__ = fn.__qualname__
    rebound.__module__ = fn.__module__
    if new_dict is not None:
        rebound.__dict__.update(new_dict)
    elif fn.__dict__:
        rebound.__dict__.update(fn.__dict__)
    seen[fid] = rebound
    return rebound


def _rebind_desc_class_closure(
    desc: Any,
    old_cls: type,
    new_cls: type,
    seen: dict[int, Any],
) -> Any:
    if isinstance(desc, types.FunctionType):
        return _rebind_fn_class_closure(desc, old_cls, new_cls, seen)
    if isinstance(desc, staticmethod) and isinstance(desc.__func__, types.FunctionType):
        new_fn = _rebind_fn_class_closure(desc.__func__, old_cls, new_cls, seen)
        return staticmethod(new_fn) if new_fn is not desc.__func__ else desc
    if isinstance(desc, classmethod) and isinstance(desc.__func__, types.FunctionType):
        new_fn = _rebind_fn_class_closure(desc.__func__, old_cls, new_cls, seen)
        return classmethod(new_fn) if new_fn is not desc.__func__ else desc
    if isinstance(desc, property):
        fget = _rebind_fn_class_closure(desc.fget, old_cls, new_cls, seen) if isinstance(desc.fget, types.FunctionType) else desc.fget
        fset = _rebind_fn_class_closure(desc.fset, old_cls, new_cls, seen) if isinstance(desc.fset, types.FunctionType) else desc.fset
        fdel = _rebind_fn_class_closure(desc.fdel, old_cls, new_cls, seen) if isinstance(desc.fdel, types.FunctionType) else desc.fdel
        if fget is not desc.fget or fset is not desc.fset or fdel is not desc.fdel:
            return property(fget, fset, fdel, desc.__doc__)
    return desc


def _code_fingerprint(code: types.CodeType) -> tuple[Any, ...]:
    consts = tuple(
        _code_fingerprint(c) if isinstance(c, types.CodeType) else (type(c).__qualname__, c)
        for c in code.co_consts
    )
    return (
        code.co_argcount,
        code.co_posonlyargcount,
        code.co_kwonlyargcount,
        code.co_flags,
        code.co_code,
        consts,
        code.co_names,
        code.co_varnames,
        code.co_freevars,
        code.co_cellvars,
    )


def _closure_values_equivalent(
    fa: types.FunctionType,
    fb: types.FunctionType,
    seen: set[tuple[int, int]],
) -> bool:
    ca = fa.__closure__ or ()
    cb = fb.__closure__ or ()
    if len(ca) != len(cb):
        return False
    freevars_a = fa.__code__.co_freevars
    freevars_b = fb.__code__.co_freevars
    if freevars_a != freevars_b:
        return False
    for idx, (cell_a, cell_b) in enumerate(zip(ca, cb)):
        var_name = freevars_a[idx] if idx < len(freevars_a) else ""
        try:
            va = cell_a.cell_contents
            has_a = True
        except ValueError:
            va = None
            has_a = False
        try:
            vb = cell_b.cell_contents
            has_b = True
        except ValueError:
            vb = None
            has_b = False
        if has_a != has_b:
            return False
        if not has_a:
            continue
        # Zero-arg super() binds __class__ to old_cls vs new_cls (same class name).
        if var_name == "__class__" and isinstance(va, type) and isinstance(vb, type) and va.__name__ == vb.__name__:
            continue
        if isinstance(_unwrap_counted(va), types.FunctionType) and isinstance(_unwrap_counted(vb), types.FunctionType):
            if not _functions_equivalent(va, vb, seen):
                return False
            continue
        if va is vb:
            continue
        if type(va) is not type(vb):
            return False
        try:
            if va != vb:
                return False
        except Exception:
            return False
    return True


def _functions_equivalent(a: Any, b: Any, seen: set[tuple[int, int]] | None = None) -> bool:
    fa = _unwrap_counted(a)
    fb = _unwrap_counted(b)
    if not (isinstance(fa, types.FunctionType) and isinstance(fb, types.FunctionType)):
        return fa is fb
    pair = (id(fa), id(fb))
    if seen is None:
        seen = set()
    if pair in seen:
        return True
    seen.add(pair)
    return (
        _code_fingerprint(fa.__code__) == _code_fingerprint(fb.__code__)
        and fa.__defaults__ == fb.__defaults__
        and fa.__kwdefaults__ == fb.__kwdefaults__
        and _closure_values_equivalent(fa, fb, seen)
    )


def _descriptors_equivalent(old_desc: Any, new_desc: Any) -> bool:
    """Compare runtime descriptors when dynamic class-body statements prevent pure AST filtering."""
    if old_desc is new_desc:
        return True
    if isinstance(old_desc, staticmethod) and isinstance(new_desc, staticmethod):
        return _functions_equivalent(old_desc.__func__, new_desc.__func__)
    if isinstance(old_desc, classmethod) and isinstance(new_desc, classmethod):
        return _functions_equivalent(old_desc.__func__, new_desc.__func__)
    if isinstance(old_desc, property) and isinstance(new_desc, property):
        return (
            _functions_equivalent(old_desc.fget, new_desc.fget)
            and _functions_equivalent(old_desc.fset, new_desc.fset)
            and _functions_equivalent(old_desc.fdel, new_desc.fdel)
        )
    if isinstance(_unwrap_counted(old_desc), types.FunctionType) and isinstance(
        _unwrap_counted(new_desc), types.FunctionType
    ):
        return _functions_equivalent(old_desc, new_desc)
    try:
        return bool(old_desc == new_desc)
    except Exception:
        return False


def _extract_raw_callable(desc: Any) -> Any:
    if isinstance(desc, (staticmethod, classmethod)):
        return _unwrap_counted(desc.__func__)
    return _unwrap_counted(desc)


def _patch_existing_class(
    module_name: str,
    cls_name: str,
    old_cls: type,
    new_cls: type,
    model_roots: Sequence[Any],
    restorers: list[Callable[[], None]],
    rebound_symbols: list[str],
    changed_attrs: set[str] | None = None,
    dynamic_attrs: set[str] | None = None,
    deleted_attrs: set[str] | None = None,
    orig_declared_attrs: set[str] | None = None,
) -> int:
    """Patch only changed/new methods and attributes from ``new_cls`` onto ``old_cls`` in place.

    Also synchronizes intra-class method aliases (e.g. ``forward = impl``) only when
    ``new_cls`` confirms the alias still targets the newly replaced function, and removes
    only class overrides confirmed removed from original source (never deleting
    runtime-initialized class attributes).
    """
    instance_rebinds = 0
    class_rebind_seen: dict[int, Any] = {}
    patched_attrs: set[str] = set()
    # Maps id(old_raw_fn) -> list of (new_raw_fn, new_wrapped, id(raw_new_in_new_cls))
    replaced_raw_map: dict[int, list[tuple[Any, Any, int]]] = {}
    skip_attrs = {"__dict__", "__weakref__", "__doc__", "__module__", "__annotations__"}
    dyn_set = dynamic_attrs or set()

    for attr_name, raw_new_desc in new_cls.__dict__.items():
        if attr_name in skip_attrs:
            continue
        if changed_attrs is not None and attr_name not in changed_attrs:
            continue
        orig_new_raw_id = id(_extract_raw_callable(raw_new_desc))
        new_desc = _rebind_desc_class_closure(raw_new_desc, old_cls, new_cls, class_rebind_seen)
        had_old = attr_name in old_cls.__dict__
        old_desc = old_cls.__dict__.get(attr_name)

        # For attrs touched via dynamic class-body statements (or opaque fallback), filter by
        # exact runtime/bytecode/closure equivalence so unmodified methods stay untouched.
        if (changed_attrs is None or attr_name in dyn_set) and had_old and _descriptors_equivalent(old_desc, new_desc):
            continue

        patched_attrs.add(attr_name)
        sym_key = f"{module_name}.{cls_name}.{attr_name}"
        if isinstance(new_desc, staticmethod):
            raw_new = _unwrap_counted(new_desc.__func__)
            wrapped = wrap_callable_with_counter(sym_key, raw_new)
            if had_old and isinstance(old_desc, staticmethod):
                replaced_raw_map.setdefault(id(_unwrap_counted(old_desc.__func__)), []).append(
                    (raw_new, wrapped, orig_new_raw_id)
                )
            setattr(old_cls, attr_name, staticmethod(wrapped))
            _COUNTED_SLOTS.append((old_cls, attr_name, raw_new, "staticmethod"))
            rebound_symbols.append(sym_key)
        elif isinstance(new_desc, classmethod):
            raw_new = _unwrap_counted(new_desc.__func__)
            wrapped = wrap_callable_with_counter(sym_key, raw_new)
            if had_old and isinstance(old_desc, classmethod):
                replaced_raw_map.setdefault(id(_unwrap_counted(old_desc.__func__)), []).append(
                    (raw_new, wrapped, orig_new_raw_id)
                )
            setattr(old_cls, attr_name, classmethod(wrapped))
            _COUNTED_SLOTS.append((old_cls, attr_name, raw_new, "classmethod"))
            rebound_symbols.append(sym_key)
        elif isinstance(new_desc, property):
            raw_fget = _unwrap_counted(new_desc.fget) if isinstance(new_desc.fget, types.FunctionType) else new_desc.fget
            raw_fset = _unwrap_counted(new_desc.fset) if isinstance(new_desc.fset, types.FunctionType) else new_desc.fset
            raw_fdel = _unwrap_counted(new_desc.fdel) if isinstance(new_desc.fdel, types.FunctionType) else new_desc.fdel
            raw_prop = property(raw_fget, raw_fset, raw_fdel, new_desc.__doc__)

            old_prop = old_desc if (had_old and isinstance(old_desc, property)) else None
            old_fget = old_prop.fget if old_prop is not None else None
            old_fset = old_prop.fset if old_prop is not None else None
            old_fdel = old_prop.fdel if old_prop is not None else None

            wrapped_keys: list[str] = []
            if isinstance(raw_fget, types.FunctionType) and not (
                old_fget is not None and _functions_equivalent(old_fget, raw_fget)
            ):
                k = f"{sym_key}.fget"
                w_fget: Any = wrap_callable_with_counter(k, raw_fget)
                wrapped_keys.append(k)
            else:
                w_fget = raw_fget

            if isinstance(raw_fset, types.FunctionType) and not (
                old_fset is not None and _functions_equivalent(old_fset, raw_fset)
            ):
                k = f"{sym_key}.fset"
                w_fset: Any = wrap_callable_with_counter(k, raw_fset)
                wrapped_keys.append(k)
            else:
                w_fset = raw_fset

            if isinstance(raw_fdel, types.FunctionType) and not (
                old_fdel is not None and _functions_equivalent(old_fdel, raw_fdel)
            ):
                k = f"{sym_key}.fdel"
                w_fdel: Any = wrap_callable_with_counter(k, raw_fdel)
                wrapped_keys.append(k)
            else:
                w_fdel = raw_fdel

            setattr(old_cls, attr_name, property(w_fget, w_fset, w_fdel, new_desc.__doc__))
            if wrapped_keys:
                _COUNTED_SLOTS.append((old_cls, attr_name, raw_prop, "property"))
                rebound_symbols.extend(wrapped_keys)
            else:
                rebound_symbols.append(sym_key)
        elif isinstance(new_desc, types.FunctionType) or _is_triton_like_kernel(new_desc):
            raw_new = _unwrap_counted(new_desc)
            wrapped = wrap_callable_with_counter(sym_key, raw_new)
            prev_fn = old_desc if had_old else None
            if prev_fn is not None:
                replaced_raw_map.setdefault(id(_unwrap_counted(prev_fn)), []).append(
                    (raw_new, wrapped, orig_new_raw_id)
                )
            setattr(old_cls, attr_name, wrapped)
            if had_old:
                restorers.append(lambda _c=old_cls, _k=attr_name, _v=old_desc: setattr(_c, _k, _v))
            else:
                restorers.append(lambda _c=old_cls, _k=attr_name: delattr(_c, _k))
            _COUNTED_SLOTS.append((old_cls, attr_name, raw_new, "attr"))
            rebound_symbols.append(sym_key)
            if prev_fn is not None:
                instance_rebinds += rebind_custom_op_instances(
                    model_roots=model_roots,
                    old_cls=old_cls,
                    attr_name=attr_name,
                    prev_fn=prev_fn,
                    new_wrapped_fn=wrapped,
                    raw_new_fn=raw_new,
                    restorers=restorers,
                )
            continue
        else:
            if had_old and old_desc is new_desc:
                continue
            setattr(old_cls, attr_name, new_desc)
            rebound_symbols.append(sym_key)

        if had_old:
            restorers.append(lambda _c=old_cls, _k=attr_name, _v=old_desc: setattr(_c, _k, _v))
        else:
            restorers.append(lambda _c=old_cls, _k=attr_name: delattr(_c, _k))

    # Remove ONLY class overrides confirmed removed or declared in a changed/re-evaluated branch
    # (never delete runtime-initialized class attributes such as `Op.scale = 3`, even when an
    # untouched conditional branch in the same class also declares `scale`).
    to_delete: set[str] = set(deleted_attrs or ())
    if orig_declared_attrs:
        for orig_attr in orig_declared_attrs:
            if (
                (changed_attrs is None or orig_attr in changed_attrs)
                and orig_attr not in skip_attrs
                and orig_attr in old_cls.__dict__
                and orig_attr not in new_cls.__dict__
            ):
                to_delete.add(orig_attr)
    for del_attr in sorted(to_delete):
        if del_attr in skip_attrs or del_attr not in old_cls.__dict__ or del_attr in new_cls.__dict__:
            continue
        old_desc = old_cls.__dict__[del_attr]
        delattr(old_cls, del_attr)
        restorers.append(lambda _c=old_cls, _k=del_attr, _v=old_desc: setattr(_c, _k, _v))

    # Synchronize intra-class method aliases ONLY when new_cls confirms the alias
    # points to the exact same newly updated function (prevents reverse-overwriting
    # `impl` when only `forward = alternate` changed).
    if replaced_raw_map:
        for alias_name, old_alias_desc in list(old_cls.__dict__.items()):
            if alias_name in skip_attrs or alias_name in patched_attrs:
                continue
            if alias_name not in new_cls.__dict__:
                continue
            new_alias_raw_id = id(_extract_raw_callable(new_cls.__dict__[alias_name]))

            if isinstance(old_alias_desc, staticmethod):
                old_raw = _unwrap_counted(old_alias_desc.__func__)
                candidates = replaced_raw_map.get(id(old_raw)) or ()
                match = next((c for c in candidates if c[2] == new_alias_raw_id), None)
                if match is not None:
                    raw_new, wrapped, _ = match
                    setattr(old_cls, alias_name, staticmethod(wrapped))
                    restorers.append(lambda _c=old_cls, _k=alias_name, _v=old_alias_desc: setattr(_c, _k, _v))
                    _COUNTED_SLOTS.append((old_cls, alias_name, raw_new, "staticmethod"))
            elif isinstance(old_alias_desc, classmethod):
                old_raw = _unwrap_counted(old_alias_desc.__func__)
                candidates = replaced_raw_map.get(id(old_raw)) or ()
                match = next((c for c in candidates if c[2] == new_alias_raw_id), None)
                if match is not None:
                    raw_new, wrapped, _ = match
                    setattr(old_cls, alias_name, classmethod(wrapped))
                    restorers.append(lambda _c=old_cls, _k=alias_name, _v=old_alias_desc: setattr(_c, _k, _v))
                    _COUNTED_SLOTS.append((old_cls, alias_name, raw_new, "classmethod"))
            elif isinstance(_unwrap_counted(old_alias_desc), types.FunctionType) or _is_triton_like_kernel(old_alias_desc):
                old_raw = _unwrap_counted(old_alias_desc)
                candidates = replaced_raw_map.get(id(old_raw)) or ()
                match = next((c for c in candidates if c[2] == new_alias_raw_id), None)
                if match is not None:
                    raw_new, wrapped, _ = match
                    setattr(old_cls, alias_name, wrapped)
                    restorers.append(lambda _c=old_cls, _k=alias_name, _v=old_alias_desc: setattr(_c, _k, _v))
                    _COUNTED_SLOTS.append((old_cls, alias_name, raw_new, "attr"))
                    instance_rebinds += rebind_custom_op_instances(
                        model_roots=model_roots,
                        old_cls=old_cls,
                        attr_name=alias_name,
                        prev_fn=old_alias_desc,
                        new_wrapped_fn=wrapped,
                        raw_new_fn=raw_new,
                        restorers=restorers,
                    )

    return instance_rebinds


def _apply_new_module(
    module_name: str,
    new_source: str,
    filename: str,
    restorers: list[Callable[[], None]],
) -> dict[str, Any]:
    """Load a newly created ``.py`` module into ``sys.modules`` with revert tracking."""
    code_obj = changed_module_code(None, new_source, filename)
    mod = types.ModuleType(module_name)
    mod.__file__ = filename
    if "." in module_name:
        mod.__package__ = module_name.rsplit(".", 1)[0]
    else:
        mod.__package__ = ""

    prev_mod = sys.modules.get(module_name)
    sys.modules[module_name] = mod
    if prev_mod is None:
        restorers.append(lambda _n=module_name: sys.modules.pop(_n, None))
    else:
        restorers.append(lambda _n=module_name, _m=prev_mod: sys.modules.__setitem__(_n, _m))

    if "." in module_name:
        parent_name, child_attr = module_name.rsplit(".", 1)
        parent = sys.modules.get(parent_name)
        if parent is not None:
            had_parent_attr = hasattr(parent, child_attr)
            prev_parent_attr = getattr(parent, child_attr, None)
            setattr(parent, child_attr, mod)
            if had_parent_attr:
                restorers.append(lambda _p=parent, _a=child_attr, _v=prev_parent_attr: setattr(_p, _a, _v))
            else:
                restorers.append(lambda _p=parent, _a=child_attr: delattr(_p, _a))

    with idempotent_custom_op_guard():
        exec(code_obj, mod.__dict__)

    rebound_symbols: list[str] = []
    for attr_name, val in list(mod.__dict__.items()):
        if attr_name.startswith("__"):
            continue
        if isinstance(val, types.FunctionType) or _is_triton_like_kernel(val):
            if getattr(val, "__module__", module_name) != module_name and not _is_triton_like_kernel(val):
                continue
            sym_key = f"{module_name}.{attr_name}"
            raw_val = _unwrap_counted(val)
            wrapped = wrap_callable_with_counter(sym_key, raw_val)
            setattr(mod, attr_name, wrapped)
            _COUNTED_SLOTS.append((mod, attr_name, raw_val, "attr"))
            rebound_symbols.append(sym_key)
        elif isinstance(val, type) and getattr(val, "__module__", None) == module_name:
            for m_name, m_val in list(val.__dict__.items()):
                if m_name.startswith("__"):
                    continue
                if isinstance(m_val, types.FunctionType):
                    sym_key = f"{module_name}.{attr_name}.{m_name}"
                    raw_m = _unwrap_counted(m_val)
                    wrapped_m = wrap_callable_with_counter(sym_key, raw_m)
                    setattr(val, m_name, wrapped_m)
                    _COUNTED_SLOTS.append((val, m_name, raw_m, "attr"))
                    rebound_symbols.append(sym_key)
                elif isinstance(m_val, property):
                    sym_key = f"{module_name}.{attr_name}.{m_name}"
                    raw_fget = _unwrap_counted(m_val.fget) if isinstance(m_val.fget, types.FunctionType) else m_val.fget
                    raw_fset = _unwrap_counted(m_val.fset) if isinstance(m_val.fset, types.FunctionType) else m_val.fset
                    raw_fdel = _unwrap_counted(m_val.fdel) if isinstance(m_val.fdel, types.FunctionType) else m_val.fdel
                    raw_prop = property(raw_fget, raw_fset, raw_fdel, m_val.__doc__)
                    new_keys: list[str] = []
                    if isinstance(raw_fget, types.FunctionType):
                        k = f"{sym_key}.fget"
                        w_fget: Any = wrap_callable_with_counter(k, raw_fget)
                        new_keys.append(k)
                    else:
                        w_fget = raw_fget
                    if isinstance(raw_fset, types.FunctionType):
                        k = f"{sym_key}.fset"
                        w_fset: Any = wrap_callable_with_counter(k, raw_fset)
                        new_keys.append(k)
                    else:
                        w_fset = raw_fset
                    if isinstance(raw_fdel, types.FunctionType):
                        k = f"{sym_key}.fdel"
                        w_fdel: Any = wrap_callable_with_counter(k, raw_fdel)
                        new_keys.append(k)
                    else:
                        w_fdel = raw_fdel
                    setattr(val, m_name, property(w_fget, w_fset, w_fdel, m_val.__doc__))
                    if new_keys:
                        _COUNTED_SLOTS.append((val, m_name, raw_prop, "property"))
                        rebound_symbols.extend(new_keys)
                    else:
                        rebound_symbols.append(sym_key)

    return {
        "module": module_name,
        "created": True,
        "rebound_symbols": rebound_symbols,
        "custom_op_rebinds": 0,
        "alias_syncs": 0,
    }


def _rebind_fn_globals(
    fn: types.FunctionType,
    target_globals: dict[str, Any],
    source_globals: dict[str, Any],
    seen: dict[int, Any],
) -> types.FunctionType:
    """Clone a function so its ``__globals__`` points to live ``mod.__dict__``."""
    if fn.__globals__ is not source_globals:
        return fn
    fid = id(fn)
    if fid in seen:
        return seen[fid]

    new_closure = fn.__closure__
    if fn.__closure__:
        rebuilt_cells = []
        changed_cell = False
        for cell in fn.__closure__:
            try:
                cell_val = cell.cell_contents
            except ValueError:
                rebuilt_cells.append(cell)
                continue
            new_cell_val = _rebind_obj_globals(cell_val, target_globals, source_globals, seen)
            if new_cell_val is not cell_val:
                rebuilt_cells.append(types.CellType(new_cell_val))
                changed_cell = True
            else:
                rebuilt_cells.append(cell)
        if changed_cell:
            new_closure = tuple(rebuilt_cells)

    rebound = types.FunctionType(
        fn.__code__,
        target_globals,
        fn.__name__,
        fn.__defaults__,
        new_closure,
    )
    rebound.__kwdefaults__ = fn.__kwdefaults__
    rebound.__annotations__ = dict(fn.__annotations__)
    rebound.__doc__ = fn.__doc__
    rebound.__qualname__ = fn.__qualname__
    rebound.__module__ = fn.__module__
    if fn.__dict__:
        for k, v in fn.__dict__.items():
            rebound.__dict__[k] = _rebind_obj_globals(v, target_globals, source_globals, seen)
    seen[fid] = rebound
    return rebound


def _rebind_obj_globals(
    obj: Any,
    target_globals: dict[str, Any],
    source_globals: dict[str, Any],
    seen: dict[int, Any],
) -> Any:
    """Rebind ``__globals__`` for newly exec'd functions, descriptors, classes, and Triton kernels."""
    if isinstance(obj, types.FunctionType):
        return _rebind_fn_globals(obj, target_globals, source_globals, seen)
    if isinstance(obj, staticmethod):
        fn = obj.__func__
        if isinstance(fn, types.FunctionType):
            new_fn = _rebind_fn_globals(fn, target_globals, source_globals, seen)
            return staticmethod(new_fn) if new_fn is not fn else obj
        return obj
    if isinstance(obj, classmethod):
        fn = obj.__func__
        if isinstance(fn, types.FunctionType):
            new_fn = _rebind_fn_globals(fn, target_globals, source_globals, seen)
            return classmethod(new_fn) if new_fn is not fn else obj
        return obj
    if isinstance(obj, property):
        fget = _rebind_fn_globals(obj.fget, target_globals, source_globals, seen) if isinstance(obj.fget, types.FunctionType) else obj.fget
        fset = _rebind_fn_globals(obj.fset, target_globals, source_globals, seen) if isinstance(obj.fset, types.FunctionType) else obj.fset
        fdel = _rebind_fn_globals(obj.fdel, target_globals, source_globals, seen) if isinstance(obj.fdel, types.FunctionType) else obj.fdel
        if fget is not obj.fget or fset is not obj.fset or fdel is not obj.fdel:
            return property(fget, fset, fdel, obj.__doc__)
        return obj
    if _is_triton_like_kernel(obj):
        inner_fn = getattr(obj, "fn", None)
        if isinstance(inner_fn, types.FunctionType) and inner_fn.__globals__ is source_globals:
            try:
                obj.fn = _rebind_fn_globals(inner_fn, target_globals, source_globals, seen)
            except Exception:
                pass
        return obj
    if isinstance(obj, type):
        cid = id(obj)
        if cid in seen:
            return obj
        seen[cid] = obj
        for attr_name, desc in list(obj.__dict__.items()):
            if attr_name in {"__dict__", "__weakref__", "__module__", "__doc__"}:
                continue
            new_desc = _rebind_obj_globals(desc, target_globals, source_globals, seen)
            if new_desc is not desc:
                try:
                    setattr(obj, attr_name, new_desc)
                except Exception:
                    pass
        return obj
    return obj


def apply_module_hot_code(
    module_name: str,
    new_source: str,
    original_source: str | None = None,
    filename: str | None = None,
    model_roots: Sequence[Any] = (),
) -> dict[str, Any]:
    """Incrementally compile and rebind changed symbols of a single module in place."""
    local_restorers: list[Callable[[], None]] = []
    slots_before = len(_COUNTED_SLOTS)
    resolved_filename = filename or f"<hotswap:{module_name}>"

    try:
        if original_source is None or module_name not in sys.modules:
            result = _apply_new_module(module_name, new_source, resolved_filename, local_restorers)
            _ACTIVE_RESTORERS.extend(local_restorers)
            return result

        mod = sys.modules[module_name]
        resolved_filename = filename or getattr(mod, "__file__", None) or resolved_filename
        orig_tree = ast.parse(original_source, filename=resolved_filename)
        new_tree = ast.parse(new_source, filename=resolved_filename)
        eager_dep_conflicts = find_unchanged_top_level_eager_deps(orig_tree, new_tree)
        if eager_dep_conflicts:
            detail = "; ".join(
                f"{desc} eagerly depends on {', '.join(syms)}"
                for desc, syms in eager_dep_conflicts[:3]
            )
            raise ColdRestartRequiredError(
                f"Module `{module_name}` has unchanged top-level statements with eager "
                f"dependencies on modified symbols ({detail}); cold_restart required."
            )

        code_obj = changed_module_code(original_source, new_source, resolved_filename)
        changed_members_by_class = _changed_class_members(original_source, new_source, resolved_filename)

        orig_snapshot = dict(mod.__dict__)
        exec_ns = dict(orig_snapshot)

        with idempotent_custom_op_guard():
            exec(code_obj, exec_ns)

        # Rebind __globals__ of all newly defined functions/methods/classes from
        # temporary exec_ns back to live mod.__dict__ so subsequent hot-swaps of
        # sibling helpers are immediately visible to previously hot-swapped callers.
        rebind_seen: dict[int, Any] = {}
        for name, val in list(exec_ns.items()):
            if name.startswith("__"):
                continue
            if name in orig_snapshot and val is orig_snapshot[name]:
                continue
            exec_ns[name] = _rebind_obj_globals(val, mod.__dict__, exec_ns, rebind_seen)

        rebound_symbols: list[str] = []
        custom_op_rebinds = 0
        alias_syncs = 0
        patched_mod_names: set[str] = set()
        # name -> (old_val, new_val_in_mod, raw_new_if_counted_else_None)
        patched_mod_values: dict[str, tuple[Any, Any, Any | None]] = {}
        pending_cross_syncs: list[tuple[str, Any, Any]] = []  # (symbol_name, old_val, new_val)

        for name, new_val in exec_ns.items():
            if name.startswith("__"):
                continue
            had_old = name in orig_snapshot
            old_val = orig_snapshot.get(name)
            if had_old and new_val is old_val:
                continue

            patched_mod_names.add(name)
            if had_old and isinstance(old_val, type) and isinstance(new_val, type):
                cls_diff = changed_members_by_class.get(name)
                custom_op_rebinds += _patch_existing_class(
                    module_name=module_name,
                    cls_name=name,
                    old_cls=old_val,
                    new_cls=new_val,
                    model_roots=model_roots,
                    restorers=local_restorers,
                    rebound_symbols=rebound_symbols,
                    changed_attrs=cls_diff.changed_attrs if cls_diff is not None else None,
                    dynamic_attrs=cls_diff.dynamic_attrs if cls_diff is not None else None,
                    deleted_attrs=cls_diff.deleted_attrs if cls_diff is not None else None,
                    orig_declared_attrs=cls_diff.orig_declared_attrs if cls_diff is not None else None,
                )
            elif isinstance(new_val, types.FunctionType) or _is_triton_like_kernel(new_val):
                sym_key = f"{module_name}.{name}"
                raw_new = _unwrap_counted(new_val)
                wrapped = wrap_callable_with_counter(sym_key, raw_new)
                setattr(mod, name, wrapped)
                _COUNTED_SLOTS.append((mod, name, raw_new, "attr"))
                if had_old:
                    patched_mod_values[name] = (old_val, wrapped, raw_new)
                    local_restorers.append(lambda _m=mod, _k=name, _v=old_val: setattr(_m, _k, _v))
                else:
                    local_restorers.append(lambda _m=mod, _k=name: delattr(_m, _k))
                rebound_symbols.append(sym_key)
                if had_old:
                    pending_cross_syncs.append((name, old_val, wrapped))
            else:
                setattr(mod, name, new_val)
                if had_old:
                    patched_mod_values[name] = (old_val, new_val, None)
                    local_restorers.append(lambda _m=mod, _k=name, _v=old_val: setattr(_m, _k, _v))
                else:
                    local_restorers.append(lambda _m=mod, _k=name: delattr(_m, _k))
                rebound_symbols.append(f"{module_name}.{name}")
                if had_old:
                    pending_cross_syncs.append((name, old_val, new_val))

        # Synchronize same-module top-level aliases (both callables and constants/data,
        # including multi-hop chains like `A = SCALE; B = A`) directionally using AST
        # alias declarations in new_tree so repointing never overwrites the target.
        if patched_mod_values:
            mod_aliases, _ = _extract_module_level_aliases_from_tree(new_tree)
            while True:
                progressed = False
                for alias_name, target_name in mod_aliases.items():
                    if alias_name in patched_mod_names or target_name not in patched_mod_values:
                        continue
                    if alias_name not in orig_snapshot:
                        continue
                    old_alias_val = orig_snapshot[alias_name]
                    old_target_val, new_target_val, raw_new_counted = patched_mod_values[target_name]
                    if _unwrap_counted(old_alias_val) is _unwrap_counted(old_target_val):
                        setattr(mod, alias_name, new_target_val)
                        local_restorers.append(lambda _m=mod, _k=alias_name, _v=old_alias_val: setattr(_m, _k, _v))
                        if raw_new_counted is not None:
                            _COUNTED_SLOTS.append((mod, alias_name, raw_new_counted, "attr"))
                        patched_mod_names.add(alias_name)
                        patched_mod_values[alias_name] = (old_alias_val, new_target_val, raw_new_counted)
                        alias_syncs += 1
                        pending_cross_syncs.append((alias_name, old_alias_val, new_target_val))
                        progressed = True
                if not progressed:
                    break

        # Synchronize cross-module aliases AFTER mod.__dict__ updates settle.
        # Identity fallback is ONLY allowed for unique module-owned callables whose old
        # function object is no longer alive on mod.__dict__; all data/constants and
        # surviving callables require AST-confirmed import bindings.
        if pending_cross_syncs:
            surviving_callable_ids = {
                id(_unwrap_counted(v))
                for k, v in mod.__dict__.items()
                if not k.startswith("__")
                and (isinstance(_unwrap_counted(v), types.FunctionType) or _is_triton_like_kernel(v))
            }
            for sym_name, old_val, new_val in pending_cross_syncs:
                old_raw = _unwrap_counted(old_val)
                new_raw = _unwrap_counted(new_val)
                is_new_callable = isinstance(new_raw, types.FunctionType) or _is_triton_like_kernel(new_raw)
                allow_id_fallback = (
                    is_new_callable
                    and _is_module_owned_callable(old_val, module_name)
                    and (id(old_raw) not in surviving_callable_ids)
                )
                alias_syncs += _sync_cross_module_aliases(
                    module_name,
                    sym_name,
                    old_val,
                    new_val,
                    local_restorers,
                    allow_identity_fallback=allow_id_fallback,
                )

        _ACTIVE_RESTORERS.extend(local_restorers)
        return {
            "module": module_name,
            "created": False,
            "rebound_symbols": rebound_symbols,
            "custom_op_rebinds": custom_op_rebinds,
            "alias_syncs": alias_syncs,
        }
    except Exception:
        # Roll back partial mutations from this single module immediately.
        for undo in reversed(local_restorers):
            try:
                undo()
            except Exception:
                pass
        del _COUNTED_SLOTS[slots_before:]
        raise


def apply_hot_code_batch(
    modules: Sequence[dict[str, Any]],
    model_roots: Sequence[Any] = (),
) -> dict[str, Any]:
    """Apply an ordered batch of module updates and increment generation once on success."""
    global _GENERATION
    restorers_before = len(_ACTIVE_RESTORERS)
    slots_before = len(_COUNTED_SLOTS)
    rebound_symbols: list[str] = []
    module_results: list[dict[str, Any]] = []
    total_custom_op_rebinds = 0
    total_alias_syncs = 0

    try:
        for spec in modules:
            res = apply_module_hot_code(
                module_name=spec["module"],
                new_source=spec["new_source"],
                original_source=spec.get("original_source"),
                filename=spec.get("filename"),
                model_roots=model_roots,
            )
            module_results.append(res)
            rebound_symbols.extend(res["rebound_symbols"])
            total_custom_op_rebinds += res["custom_op_rebinds"]
            total_alias_syncs += res["alias_syncs"]
    except Exception:
        # Unwind only the modules applied in this failed batch.
        batch_restorers = _ACTIVE_RESTORERS[restorers_before:]
        del _ACTIVE_RESTORERS[restorers_before:]
        for undo in reversed(batch_restorers):
            try:
                undo()
            except Exception:
                pass
        del _COUNTED_SLOTS[slots_before:]
        raise

    _GENERATION = _COMMITTED_GENERATION + 1
    return {
        "generation": _GENERATION,
        "rebound_symbols": rebound_symbols,
        "custom_op_rebinds": total_custom_op_rebinds,
        "alias_syncs": total_alias_syncs,
        "modules": module_results,
    }


def revert_active_patches() -> int:
    """Undo all uncommitted in-place symbol rebinds in reverse order and restore generation."""
    global _GENERATION
    count = len(_ACTIVE_RESTORERS)
    for undo in reversed(_ACTIVE_RESTORERS):
        undo()
    _ACTIVE_RESTORERS.clear()
    _COUNTED_SLOTS.clear()
    _CALL_COUNTS.clear()
    _GENERATION = _COMMITTED_GENERATION
    return count


def commit_active_patches() -> int:
    """Finalize pending patches (dropping restorer closures) and advance committed generation."""
    global _COMMITTED_GENERATION
    _ACTIVE_RESTORERS.clear()
    _COMMITTED_GENERATION = _GENERATION
    return _GENERATION
