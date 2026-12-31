"""EngineAdapter contract for plugging any inference framework into ``sglang.srt.hotswap``.

Each inference engine plugin under ``scripts/engines/<name>/`` (``vllm``,
``sglang``, future ``mindie``, ``trtllm``, ``omniinfer``, etc.) provides an
``EngineAdapter`` instance specifying:
1. Package/module roots and editable repo layout discovery;
2. Workspace/requirement auto-detection scorer (``detect_workspace``);
3. Zero-intrusion launch command & T-14 hook env vars (``LaunchSpec``);
4. Process-side hook installer (``install_process_hooks``) and AST rebind hooks
   (``register_rebind_hooks``);
5. AST static diff classifier (``hot_fast`` / ``hot_graph`` / ``cold_restart``);
6. Fail-Closed runtime parameter whitelist classifier.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable


from sglang.srt.hotswap.control_protocol import GraphCapabilityError


@dataclass(frozen=True)
class LaunchSpec:
    """Engine-specific command and environment for rendering ``launch.sh``."""

    entrypoint_module: str
    base_args: tuple[str, ...] = ()
    extra_env: dict[str, str] = field(default_factory=dict)
    cache_root_env: str = ""
    cache_dir_prefix: str = "hotswap-cache"
    hook_env_vars: dict[str, str] = field(default_factory=dict)
    unset_env_vars: tuple[str, ...] = ()


@dataclass(frozen=True)
class EngineAdapter:
    """Plugin contract implemented by every inference framework adapter."""

    engine_name: str
    skill_name: str = "serving-hotswap"
    # Optional engine name aliases (e.g. legacy skill IDs like "vllm-hotswap", "vllm-ascend").
    aliases: tuple[str, ...] = ()
    # Top-level importable Python packages belonging to this engine (for Preflight inode check & PYTHONPATH).
    package_names: tuple[str, ...] = ()
    # Module prefixes scanned during cross-module alias propagation in ast_rebind.
    module_prefixes: tuple[str, ...] = ()
    # Candidate relative editable directories inside a multi-repo code_root, e.g. (("sglang/python", "sglang"), ...).
    editable_subdirs: tuple[tuple[str, str], ...] = ()
    # Relative path prefixes used when mapping workspace paths to Python module names.
    path_package_prefixes: tuple[str, ...] = ()
    # Health endpoint path checked during readiness wait.
    health_path: str = "/health"
    # Primary CLI flag name for passing extra engine arguments (in addition to universal ``--extra-engine-arg`` / ``--extra-arg``).
    extra_arg_flag: str = "--extra-engine-arg"
    # All accepted engine-specific CLI flag aliases for extra args.
    extra_arg_flags: tuple[str, ...] = ()
    # Engine-specific cache root env var protected against conflict with cache isolation (e.g. ``VLLM_CACHE_ROOT``).
    cache_root_env: str = ""
    # Path to the skill's ``scripts/`` directory (put on PYTHONPATH ahead of site-packages).
    skill_scripts_dir: Path | None = None
    # Workspace/requirement confidence scorer: (code_root, workspace, context_data) -> int (0..100).
    detect_workspace: Callable[..., int] | None = None
    # Builder producing ``LaunchSpec`` for ``render_launch_script``.
    build_launch_spec: Callable[..., LaunchSpec] | None = None
    # Process-side hook installer called from sitecustomize.py when MA_HOTSWAP_ENABLE=1.
    install_process_hooks: Callable[[], dict[str, Any]] | None = None
    # Registers engine-specific AST idempotent guards / instance rebinders into sglang.srt.hotswap.ast_rebind.
    register_rebind_hooks: Callable[[], None] | None = None
    # AST static diff classifier: (diffs, *, execution_mode, policy_mode, ...) -> ClassifyResult-like object.
    classify_code_diff: Callable[..., Any] | None = None
    # Runtime config patch classifier: (updates, *, execution_mode, ...) -> ConfigClassifyResult-like object.
    classify_config_patch: Callable[..., Any] | None = None
    # Parse raw key=val strings into typed config patch dict.
    parse_config_assignments: Callable[[list[str]], dict[str, Any]] | None = None
    # Optional path -> Python module name resolver (defaults to generic sglang.srt.hotswap mapper).
    path_to_module_name: Callable[[str, Path | None], str | None] | None = None
    # Extensions that always require cold restart.
    cold_extensions: frozenset[str] = field(
        default_factory=lambda: frozenset({
            ".c", ".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp", ".cu", ".cuh", ".so",
            ".yaml", ".yml", ".toml", ".json", ".ini", ".cfg", ".cmake", ".sh",
        })
    )
    # Default PD cold-restart path tokens (informational/extensible).
    pd_cold_path_tokens: tuple[tuple[str, str], ...] = ()

    def all_extra_arg_flags(self) -> tuple[str, ...]:
        """Return deduplicated CLI flags accepted for forwarding extra engine args."""
        flags = ["--extra-engine-arg", "--extra-arg", self.extra_arg_flag, *self.extra_arg_flags]
        return tuple(dict.fromkeys(f for f in flags if f))

    def activate_rebind_hooks(self) -> None:
        """Register engine prefixes and optional AST rebind hooks idempotently."""
        from sglang.srt.hotswap.ast_rebind import register_module_prefixes

        if self.module_prefixes:
            register_module_prefixes(*self.module_prefixes)
        if callable(self.register_rebind_hooks):
            self.register_rebind_hooks()

    def resolve_pythonpath_entries(self, code_root: Path, *, extra_pkg_parent: Path | None = None) -> list[str]:
        """Resolve ordered ``PYTHONPATH`` entries for editable engine tree + skill + shared core."""
        entries: list[str] = []
        root_res = code_root.resolve()
        matched_sub = False
        for rel_dir, pkg_name in self.editable_subdirs:
            candidate = root_res / rel_dir
            if (candidate / pkg_name / "__init__.py").is_file():
                entries.append(str(candidate))
                matched_sub = True
        if not matched_sub or any((root_res / pkg / "__init__.py").is_file() for pkg in self.package_names):
            entries.append(str(root_res))
        if self.skill_scripts_dir is not None:
            entries.append(str(self.skill_scripts_dir.resolve()))
        if extra_pkg_parent is not None:
            core_str = str(extra_pkg_parent.resolve())
            if core_str not in entries:
                entries.append(core_str)
        return list(dict.fromkeys(entries))
