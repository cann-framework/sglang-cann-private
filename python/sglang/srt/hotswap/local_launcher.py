"""Local process launch/stop helpers for self-contained engine hotswap (no cluster scheduler code)."""

from __future__ import annotations

from collections.abc import Callable
import inspect
import os
from pathlib import Path
import re
import shlex
import signal
import subprocess
import time
from typing import Any

from sglang.srt.hotswap.engine_adapter import EngineAdapter, LaunchSpec
from sglang.srt.hotswap.session_store import (
    DEFAULT_ASCEND_CACHE_SUBDIR,
    DOMAIN_ENV_PREFLIGHT,
    HotswapClientError,
    get_active_adapter,
)

_ENV_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_RESERVED_LAUNCH_ENV_KEYS = frozenset({
    "MA_HOTSWAP_ENABLE",
    "MA_HOTSWAP_ENGINE",
    "MA_HOTSWAP_ENGINE_CORE_HOOK",
    "MA_HOTSWAP_SESSION_DIR",
    "MA_CONTROL_TOKEN",
    "MA_INSTANCE_ID",
    "PYTHONPATH",
})


def _default_run_cmd(argv: list[str], *, timeout: int = 120, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(argv, capture_output=True, text=True, timeout=timeout, check=check)


def _invoke_run_cmd(
    run_cmd: Callable[..., Any],
    argv: list[str],
    *,
    timeout: int | None = 120,
    check: bool = True,
) -> Any:
    if run_cmd is _default_run_cmd:
        return run_cmd(argv, timeout=timeout, check=check)
    kwargs: dict[str, Any] = {}
    try:
        params = inspect.signature(run_cmd).parameters
        has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        if has_varkw or "timeout" in params:
            kwargs["timeout"] = timeout
        if has_varkw or "check" in params:
            kwargs["check"] = check
    except (TypeError, ValueError):
        kwargs["check"] = check
    return run_cmd(argv, **kwargs)


def resolve_ascend_cache_path(
    sessions_root: Path,
    ascend_cache_dir: Path | str | None = None,
) -> Path:
    if ascend_cache_dir is not None and str(ascend_cache_dir).strip():
        return Path(ascend_cache_dir).expanduser().resolve()
    env_override = (os.environ.get("MA_HOTSWAP_ASCEND_CACHE_DIR") or "").strip()
    if env_override:
        return Path(env_override).expanduser().resolve()
    return (Path(sessions_root).expanduser().resolve() / DEFAULT_ASCEND_CACHE_SUBDIR)


def build_restart_cache_env(
    session: dict[str, Any],
    *,
    invalidate_compile_cache: bool = False,
    adapter: EngineAdapter | None = None,
) -> dict[str, str]:
    eng = adapter or get_active_adapter()
    env_updates: dict[str, str] = {}
    ascend_cache = (session.get("ascend_cache_path") or "").strip()
    if ascend_cache:
        env_updates["ASCEND_CACHE_PATH"] = ascend_cache
    if invalidate_compile_cache and eng.cache_root_env:
        prefix = f"{eng.engine_name}-cache"
        env_updates[eng.cache_root_env] = f"/tmp/ma-hotswap-{prefix}-r{int(time.time())}"
    return env_updates


def _parse_extra_env(
    items: list[str] | None,
    *,
    cache_isolation_sha: str | None = None,
    cache_root_env: str = "",
) -> list[tuple[str, str]]:
    if not items:
        return []
    ordered: dict[str, str] = {}
    for raw in items:
        if not isinstance(raw, str) or "=" not in raw:
            raise HotswapClientError(
                f"Invalid --env entry {raw!r}: expected KEY=VALUE format.",
                failure_domain=DOMAIN_ENV_PREFLIGHT,
            )
        key, val = raw.split("=", 1)
        key = key.strip()
        if not _ENV_KEY_RE.match(key):
            raise HotswapClientError(
                f"Invalid --env variable name {key!r}: must match ^[A-Za-z_][A-Za-z0-9_]*$.",
                failure_domain=DOMAIN_ENV_PREFLIGHT,
            )
        if key in _RESERVED_LAUNCH_ENV_KEYS or (cache_isolation_sha and cache_root_env and key == cache_root_env):
            raise HotswapClientError(
                f"Cannot override reserved hotswap control environment variable {key!r} via --env.",
                failure_domain=DOMAIN_ENV_PREFLIGHT,
            )
        ordered[key] = val
    return list(ordered.items())


def render_launch_script(
    *,
    session_dir: Path,
    code_root: Path,
    model_path: str,
    port: int,
    instance_id: str,
    control_token: str,
    host: str = "127.0.0.1",
    npus: int = 1,
    extra_engine_args: list[str] | None = None,
    extra_env: list[str] | None = None,
    cache_isolation_sha: str | None = None,
    ascend_cache_dir: Path | str | None = None,
    adapter: EngineAdapter | None = None,
) -> Path:
    eng = adapter or get_active_adapter()
    assert eng.build_launch_spec is not None
    spec: LaunchSpec = eng.build_launch_spec(
        model_path=model_path,
        host=host,
        port=port,
        extra_args=extra_engine_args,
        code_root=code_root,
        session_dir=session_dir,
    )
    parsed_env = _parse_extra_env(
        extra_env,
        cache_isolation_sha=cache_isolation_sha,
        cache_root_env=spec.cache_root_env or eng.cache_root_env,
    )
    extra_pypaths: list[str] = []
    regular_env: list[tuple[str, str]] = []
    for k, v in parsed_env:
        if k in {"EXTRA_PYTHONPATH", "MA_HOTSWAP_EXTRA_PYTHONPATH"}:
            extra_pypaths.extend(p for p in v.split(":") if p)
            continue
        regular_env.append((k, v))

    env_lines: list[str] = []
    for k, v in regular_env:
        if k == "PYTHONNOUSERSITE" and v.strip().lower() in {"", "0", "false", "no"}:
            env_lines.append("unset PYTHONNOUSERSITE\n")
        else:
            env_lines.append(f"export {k}={shlex.quote(v)}\n")

    pythonpath_entries = eng.resolve_pythonpath_entries(code_root)
    for ep in extra_pypaths:
        if ep not in pythonpath_entries:
            pythonpath_entries.append(ep)
    pythonpath_prefix = ":".join(dict.fromkeys(pythonpath_entries))

    unset_lines = "".join(f"unset {k} || true\n" for k in spec.unset_env_vars)
    spec_env_lines = "".join(
        f"export {k}={shlex.quote(v)}\n" for k, v in spec.extra_env.items()
    )
    hook_env_lines = "".join(
        f"export {k}={shlex.quote(v)}\n"
        for k, v in spec.hook_env_vars.items()
        if k not in {"MA_HOTSWAP_ENABLE", "MA_HOTSWAP_ENGINE"}
    )
    cache_line = ""
    if cache_isolation_sha and spec.cache_root_env:
        cache_line = (
            f"export {spec.cache_root_env}="
            f"{shlex.quote(f'/tmp/ma-hotswap-{spec.cache_dir_prefix}-{cache_isolation_sha[:12]}')}\n"
        )
    ascend_cache = resolve_ascend_cache_path(session_dir.parent, ascend_cache_dir)
    all_args = list(spec.base_args) + list(extra_engine_args or [])
    args_block = " \\\n  ".join(shlex.quote(a) for a in all_args)

    script = (
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n\n"
        "unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy || true\n"
        'export NO_PROXY="127.0.0.1,localhost"\n'
        f"cd {shlex.quote(str(code_root))}\n"
        f"{unset_lines}"
        f'export PYTHONPATH={shlex.quote(pythonpath_prefix)}":${{PYTHONPATH:-}}"\n'
        "export MA_HOTSWAP_ENABLE=1\n"
        f"export MA_HOTSWAP_ENGINE={shlex.quote(eng.engine_name)}\n"
        f"export MA_HOTSWAP_SESSION_DIR={shlex.quote(str(session_dir))}\n"
        f"{hook_env_lines}"
        f'export MA_INSTANCE_ID="${{MA_INSTANCE_ID:-{instance_id}}}"\n'
        f"export MA_CONTROL_TOKEN={shlex.quote(control_token)}\n"
        f"export ASCEND_CACHE_PATH={shlex.quote(str(ascend_cache))}\n"
        f"{spec_env_lines}"
        f"{cache_line}"
        f"{''.join(env_lines)}\n"
        f'echo "$$" > {shlex.quote(str(session_dir / "local.pid"))}\n'
        f"exec python3 -m {shlex.quote(spec.entrypoint_module)}"
        + (f" \\\n  {args_block}\n" if args_block else "\n")
    )
    launch_path = session_dir / "launch.sh"
    launch_path.parent.mkdir(parents=True, exist_ok=True)
    launch_path.write_text(script, encoding="utf-8")
    os.chmod(launch_path, 0o700)
    return launch_path


def _best_effort_stop_on_preflight_failure(
    session_dir: Path,
    session: dict[str, Any],
    *,
    run_cmd: Callable[..., Any] = _default_run_cmd,
) -> dict[str, Any]:
    """Stop any locally spawned server if preflight fails before session reaches IDLE."""
    del session_dir, run_cmd
    return stop_local_session(session)


def stop_local_session(session: dict[str, Any]) -> dict[str, Any]:
    """Stop a locally spawned hotswap process group if present."""
    pid = session.get("local_pid")
    if isinstance(pid, int) and pid > 0:
        try:
            os.killpg(pid, signal.SIGTERM)
            return {"mode": "local", "pid": pid, "signaled": True}
        except ProcessLookupError:
            return {"mode": "local", "pid": pid, "signaled": False, "already_exited": True}
        except OSError as exc:
            return {"mode": "local", "pid": pid, "signaled": False, "error": str(exc)}
    return {"mode": "external", "signaled": False}
