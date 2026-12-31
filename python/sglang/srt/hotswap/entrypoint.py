"""Zero-intrusion SGLang HTTP server launcher & wrap/attach `/ma/control` mounter.

Supports BOTH launch modes with strict T-14 physical isolation:
1. **Managed Launch (`python3 -m sglang_hotswap.entrypoint ...`)**:
   - Performs Ascend NPU device pre-initialization (same guard as ``sgl_run.py``);
   - Installs Scheduler RPC hook + mounts ``POST /ma/control`` on SGLang's FastAPI
     ``app`` with constant-time Bearer ``MA_CONTROL_TOKEN`` auth;
   - Delegates directly to ``sglang.launch_server`` preserving 100% of SGLang
     CLI flags (colocated TP/EP/DP, PD ``--disaggregation-mode prefill|decode``,
     ``--cuda-graph-bs-decode``, ``--admin-api-key``, etc.).
2. **Wrap/Attach Mode (existing PD/colocated scripts)**:
   - Setting ``MA_HOTSWAP_ENABLE=1`` + ``MA_CONTROL_TOKEN=<tok>`` with
     ``sglang-hotswap/scripts`` on ``PYTHONPATH`` causes ``sitecustomize.py`` to
     auto-mount ``POST /ma/control`` when ``sglang.srt.entrypoints.http_server``
     is imported — zero edits to SGLang repo or launch scripts.
3. **Pure Cold Start (T-14)**:
   - Without ``MA_HOTSWAP_ENABLE=1``, nothing is hooked and ``/ma/control`` returns 404.
"""

from __future__ import annotations

import importlib.abc
import os
from pathlib import Path
import runpy
import sys
from typing import Any

from sglang.srt.hotswap.control_protocol import (
    ALL_ACTIONS,
    MUTATING_ACTIONS,
    get_control_lock,
    verify_bearer_token,
)
from sglang.srt.hotswap.plugin_worker import (
    MA_HOTSWAP_ENABLE_ENV,
    dispatch_control_via_tokenizer,
    install_scheduler_hook,
)

_HTTP_SERVER_MODULE = "sglang.srt.entrypoints.http_server"
_HTTP_MOUNTED_FLAG = "_ma_sglang_control_route_mounted"


async def handle_ma_control_action(
    tokenizer_manager: Any,
    body: dict[str, Any],
    *,
    app_state: Any = None,
) -> tuple[int, dict[str, Any]]:
    """Core async handler for ``POST /ma/control`` (unit-testable without FastAPI)."""
    action = str(body.get("action", "")).strip()
    if isinstance(body.get("payload"), dict):
        payload = dict(body["payload"])
    else:
        payload = {k: v for k, v in body.items() if k != "action"}
    if action not in ALL_ACTIONS:
        return 400, {"ok": False, "error": f"Unsupported action: {action!r}"}

    if tokenizer_manager is None:
        return 503, {"ok": False, "error": "tokenizer_manager_not_ready"}

    async def _run() -> tuple[int, dict[str, Any]]:
        if action == "flush_cache":
            flush_fn = getattr(tokenizer_manager, "flush_cache", None)
            if not callable(flush_fn):
                return 501, {"ok": False, "error": "tokenizer_manager.flush_cache unavailable"}
            res = await flush_fn()
            ok = bool(getattr(res, "success", True))
            return (200 if ok else 500), {
                "ok": ok,
                "action": action,
                "instance_id": os.environ.get("MA_INSTANCE_ID", ""),
                "message": str(getattr(res, "message", "")),
            }

        if action == "profile_start":
            start_fn = getattr(tokenizer_manager, "start_profile", None)
            if not callable(start_fn):
                return 501, {"ok": False, "error": "tokenizer_manager.start_profile unavailable"}
            try:
                from sglang.srt.managers.io_struct import ProfileReq

                req_kwargs = {k: v for k, v in payload.items() if hasattr(ProfileReq, k)}
                res = await start_fn(ProfileReq(**req_kwargs))
            except ImportError:
                res = await start_fn()
            return 200, {
                "ok": bool(getattr(res, "success", True)),
                "action": action,
                "instance_id": os.environ.get("MA_INSTANCE_ID", ""),
                "message": str(getattr(res, "message", "")),
            }

        if action == "profile_stop":
            stop_fn = getattr(tokenizer_manager, "stop_profile", None)
            if not callable(stop_fn):
                return 501, {"ok": False, "error": "tokenizer_manager.stop_profile unavailable"}
            res = await stop_fn()
            return 200, {
                "ok": bool(getattr(res, "success", True)),
                "action": action,
                "instance_id": os.environ.get("MA_INSTANCE_ID", ""),
                "message": str(getattr(res, "message", "")),
            }

        # Handle api_server logging toggles alongside scheduler/worker updates.
        if action == "update_config":
            updates: dict[str, Any] = {}
            for bucket in ("updates", "api_server_updates"):
                part = payload.get(bucket)
                if isinstance(part, dict):
                    updates.update(part)
            api_updates = {k: v for k, v in updates.items() if k.startswith("api_server.")}
            if api_updates:
                cfg_log_fn = getattr(tokenizer_manager, "configure_logging", None)
                if callable(cfg_log_fn):
                    try:
                        from sglang.srt.managers.io_struct import ConfigureLoggingReq

                        log_kwargs: dict[str, Any] = {}
                        if "api_server.log_requests" in api_updates:
                            log_kwargs["log_requests"] = bool(api_updates["api_server.log_requests"])
                        if "api_server.log_requests_level" in api_updates:
                            log_kwargs["log_requests_level"] = int(api_updates["api_server.log_requests_level"])
                        if log_kwargs:
                            await cfg_log_fn(ConfigureLoggingReq(**log_kwargs))
                    except Exception:
                        pass

        pause_needed = action in {"hot_code", "update_config", "revert"}
        out = await dispatch_control_via_tokenizer(
            tokenizer_manager,
            action,
            payload,
            pause_for_mutation=pause_needed,
        )
        if isinstance(out, dict):
            out.setdefault("protocol_version", "1")
        return (200 if out.get("ok") else 500), out

    if action in MUTATING_ACTIONS:
        lock = get_control_lock(app_state)
        async with lock:
            return await _run()
    return await _run()


def mount_ma_control_route(http_server_mod: Any) -> bool:
    """Mount ``POST /ma/control`` onto SGLang's FastAPI ``app`` idempotently."""
    if getattr(http_server_mod, _HTTP_MOUNTED_FLAG, False):
        return True
    app = getattr(http_server_mod, "app", None)
    if app is None:
        return False

    from fastapi import Request
    from fastapi.responses import JSONResponse

    async def _ma_control_endpoint(request):  # type: ignore[no-untyped-def]
        expected = os.environ.get("MA_CONTROL_TOKEN", "")
        ok_auth, status_code, auth_err = verify_bearer_token(
            request.headers.get("authorization"), expected
        )
        if not ok_auth:
            return JSONResponse(status_code=status_code, content={"ok": False, "error": auth_err})

        try:
            body = await request.json()
            if not isinstance(body, dict):
                return JSONResponse(status_code=400, content={"ok": False, "error": "JSON object body required"})
        except Exception as exc:
            return JSONResponse(status_code=400, content={"ok": False, "error": f"Invalid JSON body: {exc}"})

        get_gs = getattr(http_server_mod, "get_global_state", None)
        gs = get_gs() if callable(get_gs) else getattr(http_server_mod, "_global_state", None)
        tm = getattr(gs, "tokenizer_manager", None) if gs is not None else None
        code, resp = await handle_ma_control_action(tm, body, app_state=getattr(app, "state", None))
        return JSONResponse(status_code=code, content=resp)

    # Resolve Request annotation explicitly so PEP 563 (`from __future__ import annotations`)
    # never causes FastAPI to treat `request` as a missing query parameter.
    _ma_control_endpoint.__annotations__ = {"request": Request, "return": JSONResponse}
    app.add_api_route("/ma/control", _ma_control_endpoint, methods=["POST"])

    setattr(http_server_mod, _HTTP_MOUNTED_FLAG, True)
    return True


class _HttpServerHookFinder(importlib.abc.MetaPathFinder):
    """Auto-mount ``POST /ma/control`` when ``sglang.srt.entrypoints.http_server`` loads."""

    _ma_hook_name = "sglang_http_server_hook"

    def __init__(self) -> None:
        self._in_find = False

    def find_spec(self, fullname: str, path: Any, target: Any = None) -> Any:
        if fullname != _HTTP_SERVER_MODULE or self._in_find:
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
                    if not getattr(orig_loader, "_ma_http_wrapped", False):
                        orig_exec = orig_loader.exec_module

                        def _wrapped_exec(module: Any, _orig=orig_exec) -> None:
                            _orig(module)
                            mount_ma_control_route(module)

                        orig_loader.exec_module = _wrapped_exec  # type: ignore[method-assign]
                        orig_loader._ma_http_wrapped = True  # type: ignore[attr-defined]
                    return spec
            return None
        finally:
            self._in_find = False


def install_http_server_hook(*, force: bool = False) -> bool:
    """Install FastAPI ``/ma/control`` mounter (strictly gated by ``MA_HOTSWAP_ENABLE=1``)."""
    if not force and os.environ.get(MA_HOTSWAP_ENABLE_ENV, "").strip() != "1":
        return False
    existing = sys.modules.get(_HTTP_SERVER_MODULE)
    if existing is not None:
        mount_ma_control_route(existing)
    if not any(getattr(f, "_ma_hook_name", None) == _HttpServerHookFinder._ma_hook_name for f in sys.meta_path):
        sys.meta_path.insert(0, _HttpServerHookFinder())
    return True


def _preinit_npu_device() -> None:
    """Pre-initialize NPU device 0 (mirrors ``sgl_run.py`` guard on Ascend950DT)."""
    if os.environ.get("MA_SGLANG_SKIP_NPU_PREINIT", "").strip() == "1":
        return
    try:
        import torch  # type: ignore
        import torch_npu  # type: ignore  # noqa: F401

        if hasattr(torch, "npu") and torch.npu.is_available():
            torch.npu.set_device(0)
    except Exception:
        pass


def _ensure_bootstrap_pythonpath() -> str:
    """Prepend ``_bootstrap`` to ``PYTHONPATH`` so SGLang spawn workers install RPC hooks."""
    bootstrap_dir = str((Path(__file__).resolve().parent / "_bootstrap").resolve())
    existing = os.environ.get("PYTHONPATH", "")
    parts = [p for p in existing.split(os.pathsep) if p]
    if bootstrap_dir not in parts:
        os.environ["PYTHONPATH"] = os.pathsep.join([bootstrap_dir, *parts])
    return bootstrap_dir


def main(argv: list[str] | None = None) -> int:
    os.environ[MA_HOTSWAP_ENABLE_ENV] = "1"
    _ensure_bootstrap_pythonpath()
    install_scheduler_hook(force=True)
    install_http_server_hook(force=True)
    _preinit_npu_device()

    cli_args = list(sys.argv[1:] if argv is None else argv)
    sys.argv = ["sglang.launch_server", *cli_args]
    runpy.run_module("sglang.launch_server", run_name="__main__", alter_sys=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
