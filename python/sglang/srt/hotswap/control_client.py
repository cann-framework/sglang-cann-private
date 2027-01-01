"""HTTP ``/ma/control`` transport, SSH peer file sync/cleanup, and restart hook runner."""

from __future__ import annotations

from collections.abc import Callable
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import signal
import socket
import stat
import subprocess
import time
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import ProxyHandler, Request, build_opener, urlopen

from sglang.srt.hotswap.session_store import (
    DEFAULT_RESTART_TIMEOUT,
    DEFAULT_RPC_TIMEOUT,
    DOMAIN_ENV_PREFLIGHT,
    DOMAIN_INFRA_TRANSPORT,
    EXIT_ERROR,
    HotswapClientError,
    _default_run_cmd,
    _with_failure_domain,
)



def probe_free_port(host: str = "127.0.0.1", preferred_port: int | None = None) -> int:
    """Bind a TCP socket via stdlib to verify or allocate a free local port."""
    if preferred_port is not None and preferred_port > 0:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind((host, preferred_port))
                return preferred_port
            except OSError as exc:
                raise HotswapClientError(
                    f"Requested port {host}:{preferred_port} is already in use: {exc}",
                    failure_domain=DOMAIN_ENV_PREFLIGHT,
                ) from exc
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


def _open_control_request(
    req: Request,
    *,
    timeout: float,
    transport: Callable[..., Any],
) -> Any:
    """Open control HTTP request, bypassing host proxies for loopback endpoints."""
    if transport is urlopen:
        parsed = urlparse(req.full_url)
        if (parsed.hostname or "").lower() in {"127.0.0.1", "localhost", "::1"}:
            opener = build_opener(ProxyHandler({}))
            return opener.open(req, timeout=timeout)
    return transport(req, timeout=timeout)


def _control_post(
    control_url: str,
    token: str,
    payload: dict[str, Any],
    *,
    timeout: float = DEFAULT_RPC_TIMEOUT,
    transport: Callable[..., Any] = urlopen,
) -> dict[str, Any]:
    action = str(payload.get("action") or "unknown")
    data = json.dumps(payload).encode("utf-8")
    req = Request(
        control_url,
        data=data,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {token}",
        },
        method="POST",
    )
    t0 = time.monotonic()
    try:
        with _open_control_request(req, timeout=timeout, transport=transport) as resp:
            raw = resp.read().decode("utf-8")
            return json.loads(raw)
    except HTTPError as exc:
        body = ""
        try:
            body = exc.read().decode("utf-8", errors="ignore")
        except Exception:
            pass
        raise HotswapClientError(
            f"/ma/control action={action} HTTP {exc.code}: {body or exc.reason}",
            payload={
                "ok": False,
                "action": action,
                "http_status": exc.code,
                "body": body,
                "elapsed_s": round(time.monotonic() - t0, 4),
            },
            failure_domain=DOMAIN_INFRA_TRANSPORT,
        ) from exc
    except (TimeoutError, socket.timeout) as exc:
        elapsed = round(time.monotonic() - t0, 4)
        raise HotswapClientError(
            f"/ma/control action={action} timed out after {elapsed:.2f}s (limit={timeout}s)",
            payload={
                "ok": False,
                "error": f"/ma/control action={action} timed out after {elapsed:.2f}s (limit={timeout}s)",
                "action": action,
                "timed_out": True,
                "timeout_s": timeout,
                "elapsed_s": elapsed,
            },
            failure_domain=DOMAIN_INFRA_TRANSPORT,
        ) from exc
    except (URLError, OSError) as exc:
        elapsed = round(time.monotonic() - t0, 4)
        is_timeout = isinstance(getattr(exc, "reason", None), (TimeoutError, socket.timeout))
        msg = (
            f"/ma/control action={action} timed out after {elapsed:.2f}s (limit={timeout}s): {exc}"
            if is_timeout
            else f"/ma/control action={action} transport error: {exc}"
        )
        raise HotswapClientError(
            msg,
            payload={
                "ok": False,
                "error": msg,
                "action": action,
                "timed_out": is_timeout,
                "timeout_s": timeout,
                "elapsed_s": elapsed,
            },
            failure_domain=DOMAIN_INFRA_TRANSPORT,
        ) from exc


def _ssh_base_args(session_dir: Path, peer: str) -> list[str]:
    ctl_dir = session_dir / "ssh-ctl"
    ctl_dir.mkdir(parents=True, exist_ok=True)
    safe_peer = re.sub(r"[^a-zA-Z0-9_.-]", "_", peer)
    ctl_sock = ctl_dir / f"cm-{safe_peer}.sock"
    return [
        "ssh",
        "-o", "BatchMode=yes",
        "-o", "ControlMaster=auto",
        "-o", "ControlPersist=300",
        "-o", f"ControlPath={ctl_sock}",
        "-o", "ConnectTimeout=15",
        peer,
    ]


def _sync_files_to_peer(
    session_dir: Path,
    peer: str,
    code_root: Path,
    rel_paths: list[str],
    *,
    source_root: Path,
    unlink_paths: list[str] = (),
    written_rels: list[str] | None = None,
    run_cmd: Callable[..., Any] = _default_run_cmd,
) -> None:
    """Atomically sync modified/new files (or restore snapshot files) to one peer host via SSH."""
    ssh_base = _ssh_base_args(session_dir, peer)
    for rel in rel_paths:
        src = source_root / rel
        remote_target = f"{code_root.as_posix().rstrip('/')}/{rel}"
        remote_tmp = f"{remote_target}.ma-hotswap-tmp"
        remote_parent = str(Path(remote_target).parent)
        content = src.read_bytes()
        try:
            mode_oct = f"{stat.S_IMODE(src.stat().st_mode):04o}"
        except OSError:
            mode_oct = None
        chmod_part = f"chmod {mode_oct} {shlex.quote(remote_tmp)} && " if mode_oct else ""
        cmd = [
            *ssh_base,
            (
                f"mkdir -p {shlex.quote(remote_parent)} && "
                f"(cat > {shlex.quote(remote_tmp)} && {chmod_part}mv -f {shlex.quote(remote_tmp)} {shlex.quote(remote_target)}) || "
                f"(rm -f {shlex.quote(remote_tmp)}; exit 1)"
            ),
        ]
        # Fail-Closed: record path BEFORE issuing SSH write so a lost ack after
        # remote mv still forces rollback (or DIRTY if restore cannot be confirmed).
        if written_rels is not None and rel not in written_rels:
            written_rels.append(rel)
        res = subprocess.run(cmd, input=content, capture_output=True, timeout=60) if run_cmd is _default_run_cmd else run_cmd(cmd, input=content)
        if getattr(res, "returncode", 0) != 0:
            err = getattr(res, "stderr", "")
            raise HotswapClientError(f"Peer {peer} sync failed for {rel}: {err}")

    for rel in unlink_paths:
        remote_target = f"{code_root.as_posix().rstrip('/')}/{rel}"
        cmd = [*ssh_base, f"rm -f {shlex.quote(remote_target)}"]
        res = run_cmd(cmd, check=False)
        if getattr(res, "returncode", 0) != 0:
            raise HotswapClientError(f"Peer {peer} unlink failed for {rel}: {getattr(res, 'stderr', '')}")


def _cleanup_peer_host(
    session_dir: Path,
    peer: str,
    instance_id: str,
    *,
    run_cmd: Callable[..., Any] = _default_run_cmd,
) -> dict[str, Any]:
    """Terminate residual worker processes matching MA_INSTANCE_ID and clean /dev/shm on peer (T-17)."""
    ssh_base = _ssh_base_args(session_dir, peer)
    remote_script = (
        f'INST={shlex.quote(instance_id)}; '
        'for p in /proc/[0-9]*/environ; do '
        '  pid=$(basename "$(dirname "$p")"); '
        '  if grep -qa "MA_INSTANCE_ID=${INST}" "$p" 2>/dev/null; then '
        '    kill -TERM -"$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null || true; '
        '  fi; '
        'done; '
        'sleep 1; '
        'for p in /proc/[0-9]*/environ; do '
        '  pid=$(basename "$(dirname "$p")"); '
        '  if grep -qa "MA_INSTANCE_ID=${INST}" "$p" 2>/dev/null; then '
        '    kill -KILL -"$pid" 2>/dev/null || kill -KILL "$pid" 2>/dev/null || true; '
        '  fi; '
        'done; '
        'rm -rf "/dev/shm/ma-hotswap-${INST}"* 2>/dev/null || true'
    )
    res = run_cmd([*ssh_base, remote_script], check=False)
    rc = getattr(res, "returncode", 0)
    return {
        "peer": peer,
        "returncode": rc,
        "ok": rc == 0,
        "stderr": getattr(res, "stderr", ""),
    }


def _restore_local_workspace(
    code_root: Path,
    snapshot_dir: Path,
    changed_rels: list[str],
    created_rels: list[str],
) -> bool:
    try:
        for rel in created_rels:
            target = code_root / rel
            if target.exists():
                target.unlink()
        for rel in changed_rels:
            if rel in created_rels:
                continue
            snap_file = snapshot_dir / rel
            target = code_root / rel
            if snap_file.is_file():
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(snap_file, target)
                try:
                    snap_mode = stat.S_IMODE(snap_file.stat().st_mode)
                    # Ensure restored workspace file remains owner-writable even when snapshot blobs are read-only.
                    os.chmod(target, snap_mode | stat.S_IWUSR)
                except OSError:
                    pass
        return True
    except OSError:
        return False


def run_restart_hook(
    hook_cmd: str,
    *,
    timeout: float = DEFAULT_RESTART_TIMEOUT,
    env_extra: dict[str, str] | None = None,
    run_hook: Callable[..., Any] | None = None,
) -> tuple[bool, float, dict[str, Any]]:
    """Run an in-place restart hook inside an isolated process group with hard timeout killpg."""
    cmd = hook_cmd.strip()
    if not cmd:
        return False, 0.0, {"error": "empty_restart_hook"}

    env = dict(os.environ)
    if env_extra:
        env.update({str(k): str(v) for k, v in env_extra.items()})

    t0 = time.monotonic()
    if run_hook is not None:
        try:
            res = run_hook(cmd, timeout=timeout, env=env)
            elapsed = round(time.monotonic() - t0, 4)
            if isinstance(res, tuple) and len(res) == 3:
                return bool(res[0]), float(res[1]), dict(res[2])
            rc = int(getattr(res, "returncode", 0 if res else 1))
            stdout = str(getattr(res, "stdout", "") or "")
            stderr = str(getattr(res, "stderr", "") or "")
            return rc == 0, elapsed, {
                "returncode": rc,
                "stdout_tail": stdout[-400:],
                "stderr_tail": stderr[-400:],
            }
        except subprocess.TimeoutExpired as exc:
            elapsed = round(time.monotonic() - t0, 4)
            return False, elapsed, {
                "error": f"restart_hook_timeout(timeout={timeout}s)",
                "timed_out": True,
                "detail": str(exc),
            }
        except Exception as exc:
            elapsed = round(time.monotonic() - t0, 4)
            return False, elapsed, {"error": f"{type(exc).__name__}: {exc}"}

    proc = subprocess.Popen(
        ["bash", "-lc", cmd],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
        start_new_session=True,
    )
    try:
        stdout, stderr = proc.communicate(timeout=timeout)
        elapsed = round(time.monotonic() - t0, 4)
        return proc.returncode == 0, elapsed, {
            "returncode": proc.returncode,
            "stdout_tail": (stdout or "")[-400:],
            "stderr_tail": (stderr or "")[-400:],
        }
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        except OSError:
            try:
                proc.kill()
            except OSError:
                pass
        try:
            stdout, stderr = proc.communicate(timeout=5)
        except Exception:
            stdout, stderr = "", ""
        elapsed = round(time.monotonic() - t0, 4)
        return False, elapsed, {
            "error": f"restart_hook_timeout(timeout={timeout}s)",
            "timed_out": True,
            "killed_pgid": proc.pid,
            "stdout_tail": (stdout or "")[-400:],
            "stderr_tail": (stderr or "")[-400:],
        }
