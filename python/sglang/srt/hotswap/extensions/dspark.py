"""Optional DSpark / Ascend speculative simulation hot-config extension for SGLang.

Isolated from core ``sglang.srt.hotswap.plugin_worker`` so standard/upstream SGLang
deployments stay decoupled from DSpark/DFlash/DFly private runtime fields.
"""

from __future__ import annotations

import os
import sys
from typing import Any

DSPARK_CONFIG_KEYS: frozenset[str] = frozenset({
    "scheduler.dspark_force_budget_frac",
    "env.SGLANG_SIMULATE_ACC_LEN",
    "env.SGLANG_SIMULATE_ROUND_ROBIN_EXPERTS",
})


def read_env_bool(env_name: str, default: bool = False) -> bool:
    try:
        from sglang.srt import environ as srt_environ

        env_obj = getattr(srt_environ.envs, env_name, None)
        if env_obj is not None and callable(getattr(env_obj, "get", None)):
            return bool(env_obj.get())
    except Exception:
        pass
    raw = os.environ.get(env_name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in {"1", "true", "yes", "y", "on"}


def read_env_float(env_name: str, default: float = -1.0) -> float:
    try:
        from sglang.srt import environ as srt_environ

        env_obj = getattr(srt_environ.envs, env_name, None)
        if env_obj is not None and callable(getattr(env_obj, "get", None)):
            val = env_obj.get()
            if isinstance(val, (int, float)):
                return float(val)
    except Exception:
        pass
    raw = os.environ.get(env_name)
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw.strip())
    except ValueError:
        return default


def set_sglang_env(env_name: str, val: Any, *, clear_if_nonpositive_float: bool = False) -> None:
    """Update ``os.environ`` and ``sglang.srt.environ.envs.<env_name>`` (dropping frozen memo)."""
    should_clear = val is None or (
        clear_if_nonpositive_float
        and isinstance(val, (int, float))
        and not isinstance(val, bool)
        and float(val) <= 0.0
    )
    if should_clear:
        os.environ.pop(env_name, None)
        try:
            from sglang.srt import environ as srt_environ

            env_obj = getattr(srt_environ.envs, env_name, None)
            if env_obj is not None:
                if callable(getattr(env_obj, "clear", None)):
                    env_obj.clear()
                elif callable(getattr(env_obj, "set", None)) and clear_if_nonpositive_float:
                    env_obj.set(-1.0)
        except Exception:
            pass
        return

    if isinstance(val, bool):
        wire_val: Any = "1" if val else "0"
        os.environ[env_name] = wire_val
    else:
        wire_val = val
        os.environ[env_name] = str(val)
    try:
        from sglang.srt import environ as srt_environ

        env_obj = getattr(srt_environ.envs, env_name, None)
        if env_obj is not None and callable(getattr(env_obj, "set", None)):
            env_obj.set(wire_val)
    except Exception:
        pass


def read_live_simulate_acc_len(scheduler: Any) -> float:
    draft_worker = getattr(scheduler, "draft_worker", None)
    if draft_worker is not None:
        live = getattr(draft_worker, "_simulate_acc_len", None)
        if isinstance(live, (int, float)):
            return float(live) if float(live) > 0.0 else -1.0
    val = read_env_float("SGLANG_SIMULATE_ACC_LEN", -1.0)
    return val if val > 0.0 else -1.0


def _make_simulated_acc_len_rng(seed: int) -> Any:
    try:
        from sglang.srt.speculative.spec_utils import simulated_acc_len_generator

        return simulated_acc_len_generator(seed)
    except Exception:
        pass
    try:
        import torch

        return torch.Generator().manual_seed((int(seed) ^ 0x0F3D6B8C2A915E47) & 0x7FFFFFFFFFFFFFFF)
    except Exception:
        return None


def _has_writable_attr(obj: Any, attr: str) -> bool:
    """Return True if ``obj`` has ``attr`` and it is not a read-only ``property``."""
    if not hasattr(obj, attr):
        return False
    for cls in type(obj).__mro__:
        if attr in cls.__dict__:
            desc = cls.__dict__[attr]
            if isinstance(desc, property):
                return desc.fset is not None
            return True
    return True


def _alloc_or_reuse_sim_correct_tensor(existing: Any, device: Any) -> Any:
    if existing is not None:
        return existing
    import torch

    return torch.zeros((1,), dtype=torch.int64, device=device)


def sync_simulate_acc_len_runtime(scheduler: Any, raw_val: Any) -> float:
    """Validate and synchronize ``SGLANG_SIMULATE_ACC_LEN`` across envs, spec modules, and live draft workers."""
    fval = -1.0 if raw_val is None or raw_val is False else float(raw_val)
    enabled = fval > 0.0
    norm_val = fval if enabled else -1.0

    draft_worker = getattr(scheduler, "draft_worker", None)
    if draft_worker is not None and enabled:
        verify_planner = getattr(draft_worker, "_verify_planner", None)
        if (
            norm_val != 1.0
            and verify_planner is not None
            and not getattr(verify_planner, "is_verify_all", True)
        ):
            raise ValueError(
                "SGLANG_SIMULATE_ACC_LEN>1.0 with DSpark requires a verify-all schedule "
                f"(got mode={getattr(verify_planner, 'mode_value', None)!r}, simulate_acc_len={norm_val})."
            )
        observers = getattr(draft_worker, "_observers", None)
        if observers is not None and getattr(observers, "_block_accept_recorder", None) is not None:
            raise ValueError(
                "Cannot enable SGLANG_SIMULATE_ACC_LEN while DSpark block_accept_recorder is active."
            )

    set_sglang_env("SGLANG_SIMULATE_ACC_LEN", norm_val, clear_if_nonpositive_float=True)

    for mod_name, mod in list(sys.modules.items()):
        if mod is None:
            continue
        if not (
            mod_name == "sglang.srt.speculative"
            or mod_name.startswith("sglang.srt.speculative.")
            or mod_name.startswith("sglang.srt.kernel_plugins.")
        ):
            continue
        mod_dict = getattr(mod, "__dict__", None)
        if isinstance(mod_dict, dict) and "SIMULATE_ACC_LEN" in mod_dict:
            setattr(mod, "SIMULATE_ACC_LEN", norm_val)

    spec_utils_mod = sys.modules.get("sglang.srt.speculative.spec_utils")
    if spec_utils_mod is not None:
        gen_fn = getattr(spec_utils_mod, "generate_simulated_accept_index", None)
        defaults = getattr(gen_fn, "__defaults__", None)
        if (
            callable(gen_fn)
            and isinstance(defaults, tuple)
            and len(defaults) >= 1
            and isinstance(defaults[0], (int, float))
            and not isinstance(defaults[0], bool)
        ):
            try:
                gen_fn.__defaults__ = (norm_val, *defaults[1:])
            except Exception:
                pass

    if draft_worker is not None:
        server_args = getattr(scheduler, "server_args", None)
        target_worker = getattr(draft_worker, "target_worker", None)
        random_seed = getattr(target_worker, "random_seed", None)
        if random_seed is None and server_args is not None:
            random_seed = getattr(server_args, "random_seed", 0)
        if random_seed is None:
            random_seed = 0
        device = getattr(draft_worker, "device", None)
        if device is None:
            mr = getattr(draft_worker, "model_runner", None)
            device = getattr(mr, "device", "cpu")

        sim_tensor: Any = None
        if _has_writable_attr(draft_worker, "_simulate_acc_len"):
            draft_worker._simulate_acc_len = norm_val
        if _has_writable_attr(draft_worker, "_simulated_num_correct_drafts"):
            if enabled:
                sim_tensor = _alloc_or_reuse_sim_correct_tensor(
                    draft_worker._simulated_num_correct_drafts, device
                )
            draft_worker._simulated_num_correct_drafts = sim_tensor
        if _has_writable_attr(draft_worker, "_simulate_acc_greedy"):
            draft_worker._simulate_acc_greedy = bool(
                enabled and read_env_bool("SGLANG_SIMULATE_ACC_GREEDY", False)
            )
        if _has_writable_attr(draft_worker, "_simulated_acc_len_rng"):
            draft_worker._simulated_acc_len_rng = (
                (draft_worker._simulated_acc_len_rng or _make_simulated_acc_len_rng(int(random_seed)))
                if enabled
                else None
            )

        verify_executor = getattr(draft_worker, "_verify_executor", None)
        if verify_executor is not None:
            if _has_writable_attr(verify_executor, "_simulate_acc_len"):
                verify_executor._simulate_acc_len = norm_val
            if _has_writable_attr(verify_executor, "_simulated_num_correct_drafts"):
                if enabled and sim_tensor is None:
                    sim_tensor = _alloc_or_reuse_sim_correct_tensor(
                        verify_executor._simulated_num_correct_drafts, device
                    )
                verify_executor._simulated_num_correct_drafts = sim_tensor if enabled else None
            if _has_writable_attr(verify_executor, "_simulated_acc_len_rng"):
                verify_executor._simulated_acc_len_rng = (
                    (
                        verify_executor._simulated_acc_len_rng
                        or _make_simulated_acc_len_rng(int(random_seed))
                    )
                    if enabled
                    else None
                )
            if not enabled and _has_writable_attr(verify_executor, "_simulated_bonus_seed"):
                verify_executor._simulated_bonus_seed = None

        verify_epilogue = getattr(draft_worker, "_verify_epilogue", None)
        if verify_epilogue is None and verify_executor is not None:
            verify_epilogue = getattr(verify_executor, "verify_epilogue", None)
        if verify_epilogue is not None:
            if enabled and sim_tensor is None:
                sim_tensor = _alloc_or_reuse_sim_correct_tensor(
                    getattr(verify_epilogue, "simulated_num_correct_drafts", None), device
                )
            if _has_writable_attr(verify_epilogue, "simulated_num_correct_drafts"):
                verify_epilogue.simulated_num_correct_drafts = sim_tensor if enabled else None
            if _has_writable_attr(verify_epilogue, "simulate_fold"):
                verify_epilogue.simulate_fold = bool(
                    enabled and read_env_bool("SGLANG_DSPARK_SIMULATE_FOLD", False)
                )

        observers = getattr(draft_worker, "_observers", None)
        if observers is not None and _has_writable_attr(observers, "_simulate_acc_len"):
            observers._simulate_acc_len = norm_val

    return norm_val
