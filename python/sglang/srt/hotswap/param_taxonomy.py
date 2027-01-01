"""Fail-Closed parameter whitelist taxonomy for SGLang + Ascend NPU hot config updates.

Pure Python standard library at top level so CPU-only containers and offline L1
unit tests can classify launch/runtime parameter patches before touching any NPU.

Covers:
- Phase 1 (Worker / NPU Graph / FusedOp / Runtime Env):
  - ``cuda_graph_config.decode.bs`` / ``disable_cuda_graph`` (triggers NPU Graph recapture)
  - ``fused_op_backend`` (``sglang.kernels.fused_op.set_fused_op_backend``)
  - Dynamic runtime ``env.SGLANG_*`` / ``env.SGLANG_NPU_*`` switches read inside forward
- Phase 2 (Scheduler / InternalState / Logging):
  - Native ``SchedulerInternalStateController`` fields: ``max_running_requests_cap``,
    ``pp_max_micro_batch_size``, ``speculative_accept_threshold_single``,
    ``speculative_accept_threshold_acc``, ``dspark_force_budget_frac``
  - Dynamic Scheduler knobs (with ``runtime_context.override()`` sync):
    ``schedule_conservativeness``, ``chunked_prefill_size``, ``max_prefill_tokens``,
    ``prefill_round_robin_balance``
  - Lightweight logging toggles: ``log_requests``, ``log_requests_level``

Default rule: Fail-Closed — any unregistered parameter returns ``cold_restart``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from typing import Any

TIER_HOT_CONFIG_FAST = "hot_config_fast"
TIER_HOT_CONFIG_SCHEDULER = "hot_config_scheduler"
TIER_HOT_CONFIG_GRAPH = "hot_config_graph"
TIER_COLD_RESTART = "cold_restart"

VALID_FUSED_OP_BACKENDS = frozenset({
    "auto",
    "native",
    "npu",
    "torch_npu",
    "triton",
    "oot",
})

# Parameters that alter compiled graph artifacts / structural memory / topology
# and therefore always require cold_restart.
# Note: boot-cached NPU env switches (such as SGLANG_NPU_USE_FIAS_V2_BSND,
# SGLANG_NPU_USE_TRITON_PREFIX_KV_CACHE_STORE, SGLANG_NPU_USE_FLASH_MLA,
# and SGLANG_ENABLE_OVERLAP_PLAN_STREAM) are read once in backend/memory-pool
# __init__ and are intentionally kept out of PARAM_REGISTRY (Fail-Closed ->
# cold_restart). Conversely, SGLANG_SIMULATE_ACC_LEN and
# SGLANG_SIMULATE_ROUND_ROBIN_EXPERTS are hot-updatable in eager/npu_graph/
# aclgraph modes via runtime state synchronization, Radix KV cache flush, and
# NPU Graph recapture.
COMPILE_CACHE_INVALIDATING_KEYS = frozenset({
    "enable_torch_compile",
    "torch_compile_max_bs",
    "cuda_graph_backend_decode",
    "cuda_graph_backend_prefill",
    "attention_backend",
    "moe_a2a_backend",
})


@dataclass(frozen=True)
class ParamSpec:
    key: str
    scope: str  # "worker" | "scheduler" | "internal_state" | "api_server"
    value_type: str  # "bool" | "int" | "float" | "int_or_none" | "simulate_acc_len" | "str" | "capture_sizes" | "fused_op_backend"
    modes_allowed: dict[str, str]
    requires_recapture_in_graph: bool = False
    invalidate_compile_cache_on_cold: bool = False
    description: str = ""


PARAM_REGISTRY: dict[str, ParamSpec] = {
    # --- Native SchedulerInternalStateController (/set_internal_state) ---
    "scheduler.max_running_requests_cap": ParamSpec(
        key="scheduler.max_running_requests_cap",
        scope="internal_state",
        value_type="int_or_none",
        modes_allowed={
            "eager": TIER_HOT_CONFIG_SCHEDULER,
            "npu_graph": TIER_HOT_CONFIG_SCHEDULER,
            "aclgraph": TIER_HOT_CONFIG_SCHEDULER,
            "npugraph_ex": TIER_HOT_CONFIG_SCHEDULER,
            "torch_compile": TIER_HOT_CONFIG_SCHEDULER,
        },
        description="Dynamically cap max concurrent running requests (<= boot max_running_requests).",
    ),
    "scheduler.pp_max_micro_batch_size": ParamSpec(
        key="scheduler.pp_max_micro_batch_size",
        scope="internal_state",
        value_type="int",
        modes_allowed={
            "eager": TIER_HOT_CONFIG_SCHEDULER,
            "npu_graph": TIER_HOT_CONFIG_SCHEDULER,
            "aclgraph": TIER_HOT_CONFIG_SCHEDULER,
            "npugraph_ex": TIER_HOT_CONFIG_SCHEDULER,
            "torch_compile": TIER_HOT_CONFIG_SCHEDULER,
        },
        description="Dynamically adjust PP micro-batch size cap.",
    ),
    "scheduler.speculative_accept_threshold_single": ParamSpec(
        key="scheduler.speculative_accept_threshold_single",
        scope="internal_state",
        value_type="float",
        modes_allowed={
            "eager": TIER_HOT_CONFIG_SCHEDULER,
            "npu_graph": TIER_HOT_CONFIG_SCHEDULER,
            "aclgraph": TIER_HOT_CONFIG_SCHEDULER,
            "npugraph_ex": TIER_HOT_CONFIG_SCHEDULER,
            "torch_compile": TIER_HOT_CONFIG_SCHEDULER,
        },
        description="Adjust speculative decoding single-token acceptance threshold.",
    ),
    "scheduler.speculative_accept_threshold_acc": ParamSpec(
        key="scheduler.speculative_accept_threshold_acc",
        scope="internal_state",
        value_type="float",
        modes_allowed={
            "eager": TIER_HOT_CONFIG_SCHEDULER,
            "npu_graph": TIER_HOT_CONFIG_SCHEDULER,
            "aclgraph": TIER_HOT_CONFIG_SCHEDULER,
            "npugraph_ex": TIER_HOT_CONFIG_SCHEDULER,
            "torch_compile": TIER_HOT_CONFIG_SCHEDULER,
        },
        description="Adjust speculative decoding accumulated acceptance threshold.",
    ),
    "scheduler.dspark_force_budget_frac": ParamSpec(
        key="scheduler.dspark_force_budget_frac",
        scope="internal_state",
        value_type="float",
        modes_allowed={
            "eager": TIER_HOT_CONFIG_SCHEDULER,
            "npu_graph": TIER_HOT_CONFIG_SCHEDULER,
            "aclgraph": TIER_HOT_CONFIG_SCHEDULER,
            "npugraph_ex": TIER_HOT_CONFIG_SCHEDULER,
            "torch_compile": TIER_HOT_CONFIG_SCHEDULER,
        },
        description="Adjust DSpark force budget fraction.",
    ),
    # --- Dynamic Scheduler knobs (runtime_context.override + Scheduler attrs) ---
    "scheduler.chunked_prefill_size": ParamSpec(
        key="scheduler.chunked_prefill_size",
        scope="scheduler",
        value_type="int",
        modes_allowed={
            "eager": TIER_HOT_CONFIG_SCHEDULER,
            "npu_graph": TIER_HOT_CONFIG_SCHEDULER,
            "aclgraph": TIER_HOT_CONFIG_SCHEDULER,
            "npugraph_ex": TIER_HOT_CONFIG_SCHEDULER,
            "torch_compile": TIER_HOT_CONFIG_SCHEDULER,
        },
        description="Dynamically tune chunked prefill token budget (e.g. 2048 vs 4096).",
    ),
    "scheduler.max_prefill_tokens": ParamSpec(
        key="scheduler.max_prefill_tokens",
        scope="scheduler",
        value_type="int",
        modes_allowed={
            "eager": TIER_HOT_CONFIG_SCHEDULER,
            "npu_graph": TIER_HOT_CONFIG_SCHEDULER,
            "aclgraph": TIER_HOT_CONFIG_SCHEDULER,
            "npugraph_ex": TIER_HOT_CONFIG_SCHEDULER,
            "torch_compile": TIER_HOT_CONFIG_SCHEDULER,
        },
        description="Dynamically tune max_prefill_tokens budget.",
    ),
    "scheduler.schedule_conservativeness": ParamSpec(
        key="scheduler.schedule_conservativeness",
        scope="scheduler",
        value_type="float",
        modes_allowed={
            "eager": TIER_HOT_CONFIG_SCHEDULER,
            "npu_graph": TIER_HOT_CONFIG_SCHEDULER,
            "aclgraph": TIER_HOT_CONFIG_SCHEDULER,
            "npugraph_ex": TIER_HOT_CONFIG_SCHEDULER,
            "torch_compile": TIER_HOT_CONFIG_SCHEDULER,
        },
        description="Dynamically tune schedule_conservativeness (0.01..10.0).",
    ),
    "scheduler.prefill_round_robin_balance": ParamSpec(
        key="scheduler.prefill_round_robin_balance",
        scope="scheduler",
        value_type="bool",
        modes_allowed={
            "eager": TIER_HOT_CONFIG_SCHEDULER,
            "npu_graph": TIER_HOT_CONFIG_SCHEDULER,
            "aclgraph": TIER_HOT_CONFIG_SCHEDULER,
            "npugraph_ex": TIER_HOT_CONFIG_SCHEDULER,
            "torch_compile": TIER_HOT_CONFIG_SCHEDULER,
        },
        description="Toggle prefill round-robin balancing across requests.",
    ),
    # --- Worker / NPU Graph & FusedOp runtime switches ---
    "worker.cuda_graph_bs_decode": ParamSpec(
        key="worker.cuda_graph_bs_decode",
        scope="worker",
        value_type="capture_sizes",
        modes_allowed={
            "eager": TIER_HOT_CONFIG_GRAPH,
            "npu_graph": TIER_HOT_CONFIG_GRAPH,
            "aclgraph": TIER_HOT_CONFIG_GRAPH,
            "npugraph_ex": TIER_HOT_CONFIG_GRAPH,
            "torch_compile": TIER_HOT_CONFIG_GRAPH,
        },
        requires_recapture_in_graph=True,
        description="Adjust captured decode NPU graph batch sizes and trigger graph recapture.",
    ),
    "worker.disable_cuda_graph": ParamSpec(
        key="worker.disable_cuda_graph",
        scope="worker",
        value_type="bool",
        modes_allowed={
            "eager": TIER_HOT_CONFIG_GRAPH,
            "npu_graph": TIER_HOT_CONFIG_GRAPH,
            "aclgraph": TIER_HOT_CONFIG_GRAPH,
            "npugraph_ex": TIER_HOT_CONFIG_GRAPH,
            "torch_compile": TIER_HOT_CONFIG_GRAPH,
        },
        requires_recapture_in_graph=True,
        description="Toggle decode NPU graph enable/disable (releases or captures decode graphs).",
    ),
    "worker.fused_op_backend": ParamSpec(
        key="worker.fused_op_backend",
        scope="worker",
        value_type="fused_op_backend",
        modes_allowed={
            "eager": TIER_HOT_CONFIG_FAST,
            "npu_graph": TIER_HOT_CONFIG_GRAPH,
            "aclgraph": TIER_HOT_CONFIG_GRAPH,
            "npugraph_ex": TIER_HOT_CONFIG_GRAPH,
            "torch_compile": TIER_HOT_CONFIG_GRAPH,
        },
        requires_recapture_in_graph=True,
        description="Switch global BaseFusedOp backend via set_fused_op_backend(...).",
    ),
    # --- Dynamic SGLang Ascend NPU runtime environment switches ---
    "env.SGLANG_NPU_USE_MULTI_STREAM": ParamSpec(
        key="env.SGLANG_NPU_USE_MULTI_STREAM",
        scope="worker",
        value_type="bool",
        modes_allowed={
            "eager": TIER_HOT_CONFIG_FAST,
            "npu_graph": TIER_HOT_CONFIG_GRAPH,
            "aclgraph": TIER_HOT_CONFIG_GRAPH,
            "npugraph_ex": TIER_COLD_RESTART,
            "torch_compile": TIER_COLD_RESTART,
        },
        requires_recapture_in_graph=True,
        invalidate_compile_cache_on_cold=True,
        description="Toggle SGLANG_NPU_USE_MULTI_STREAM runtime env switch.",
    ),
    "env.SGLANG_ENABLE_SHARED_EXPERT_OVERLAP": ParamSpec(
        key="env.SGLANG_ENABLE_SHARED_EXPERT_OVERLAP",
        scope="worker",
        value_type="bool",
        modes_allowed={
            "eager": TIER_HOT_CONFIG_FAST,
            "npu_graph": TIER_HOT_CONFIG_GRAPH,
            "aclgraph": TIER_HOT_CONFIG_GRAPH,
            "npugraph_ex": TIER_COLD_RESTART,
            "torch_compile": TIER_COLD_RESTART,
        },
        requires_recapture_in_graph=True,
        invalidate_compile_cache_on_cold=True,
        description="Toggle shared-expert multi-stream overlap on NPU.",
    ),
    "env.SGLANG_SIMULATE_ACC_LEN": ParamSpec(
        key="env.SGLANG_SIMULATE_ACC_LEN",
        scope="worker",
        value_type="simulate_acc_len",
        modes_allowed={
            "eager": TIER_HOT_CONFIG_FAST,
            "npu_graph": TIER_HOT_CONFIG_GRAPH,
            "aclgraph": TIER_HOT_CONFIG_GRAPH,
            "npugraph_ex": TIER_COLD_RESTART,
            "torch_compile": TIER_COLD_RESTART,
        },
        requires_recapture_in_graph=True,
        invalidate_compile_cache_on_cold=True,
        description=(
            "Hot-toggle SGLANG_SIMULATE_ACC_LEN (>0 sets fixed simulated acceptance length; "
            "<=0/null/off disables simulation), syncing spec_utils & DSpark/DFlash runtime "
            "state, flushing Radix KV cache, and recapturing NPU graphs."
        ),
    ),
    "env.SGLANG_SIMULATE_ROUND_ROBIN_EXPERTS": ParamSpec(
        key="env.SGLANG_SIMULATE_ROUND_ROBIN_EXPERTS",
        scope="worker",
        value_type="bool",
        modes_allowed={
            "eager": TIER_HOT_CONFIG_FAST,
            "npu_graph": TIER_HOT_CONFIG_GRAPH,
            "aclgraph": TIER_HOT_CONFIG_GRAPH,
            "npugraph_ex": TIER_COLD_RESTART,
            "torch_compile": TIER_COLD_RESTART,
        },
        requires_recapture_in_graph=True,
        invalidate_compile_cache_on_cold=True,
        description=(
            "Hot-toggle SGLANG_SIMULATE_ROUND_ROBIN_EXPERTS MoE fake round-robin routing "
            "(flushes Radix KV cache and recaptures NPU graphs)."
        ),
    ),
    # --- Lightweight HTTP / Logging toggles ---
    "api_server.log_requests": ParamSpec(
        key="api_server.log_requests",
        scope="api_server",
        value_type="bool",
        modes_allowed={
            "eager": TIER_HOT_CONFIG_FAST,
            "npu_graph": TIER_HOT_CONFIG_FAST,
            "aclgraph": TIER_HOT_CONFIG_FAST,
            "npugraph_ex": TIER_HOT_CONFIG_FAST,
            "torch_compile": TIER_HOT_CONFIG_FAST,
        },
        description="Toggle HTTP request logging on TokenizerManager / server.",
    ),
    "api_server.log_requests_level": ParamSpec(
        key="api_server.log_requests_level",
        scope="api_server",
        value_type="int",
        modes_allowed={
            "eager": TIER_HOT_CONFIG_FAST,
            "npu_graph": TIER_HOT_CONFIG_FAST,
            "aclgraph": TIER_HOT_CONFIG_FAST,
            "npugraph_ex": TIER_HOT_CONFIG_FAST,
            "torch_compile": TIER_HOT_CONFIG_FAST,
        },
        description="Adjust SGLang request logging verbosity level (0..3).",
    ),
}

# Short CLI aliases for ergonomics (all normalized into canonical keys).
KEY_ALIASES: dict[str, str] = {
    "max_running_requests": "scheduler.max_running_requests_cap",
    "max_running_requests_cap": "scheduler.max_running_requests_cap",
    "chunked_prefill_size": "scheduler.chunked_prefill_size",
    "max_prefill_tokens": "scheduler.max_prefill_tokens",
    "schedule_conservativeness": "scheduler.schedule_conservativeness",
    "prefill_round_robin_balance": "scheduler.prefill_round_robin_balance",
    "pp_max_micro_batch_size": "scheduler.pp_max_micro_batch_size",
    "speculative_accept_threshold_single": "scheduler.speculative_accept_threshold_single",
    "speculative_accept_threshold_acc": "scheduler.speculative_accept_threshold_acc",
    "dspark_force_budget_frac": "scheduler.dspark_force_budget_frac",
    "cuda_graph_bs_decode": "worker.cuda_graph_bs_decode",
    "cuda_graph_config.decode.bs": "worker.cuda_graph_bs_decode",
    "disable_cuda_graph": "worker.disable_cuda_graph",
    "fused_op_backend": "worker.fused_op_backend",
    "simulate_acc_len": "env.SGLANG_SIMULATE_ACC_LEN",
    "SGLANG_SIMULATE_ACC_LEN": "env.SGLANG_SIMULATE_ACC_LEN",
    "simulate_round_robin_experts": "env.SGLANG_SIMULATE_ROUND_ROBIN_EXPERTS",
    "SGLANG_SIMULATE_ROUND_ROBIN_EXPERTS": "env.SGLANG_SIMULATE_ROUND_ROBIN_EXPERTS",
    "log_requests": "api_server.log_requests",
    "log_requests_level": "api_server.log_requests_level",
}


@dataclass
class ConfigClassifyResult:
    tier: str
    recapture_decode_graph: bool
    invalidate_compile_cache: bool
    requires_quiesce: bool = False
    normalized_updates: dict[str, Any] = field(default_factory=dict)
    worker_updates: dict[str, Any] = field(default_factory=dict)
    scheduler_updates: dict[str, Any] = field(default_factory=dict)
    internal_state_updates: dict[str, Any] = field(default_factory=dict)
    api_server_updates: dict[str, Any] = field(default_factory=dict)
    blocked_keys: list[str] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "tier": self.tier,
            "recapture_decode_graph": self.recapture_decode_graph,
            "invalidate_compile_cache": self.invalidate_compile_cache,
            "requires_quiesce": self.requires_quiesce,
            "normalized_updates": self.normalized_updates,
            "worker_updates": self.worker_updates,
            "scheduler_updates": self.scheduler_updates,
            "internal_state_updates": self.internal_state_updates,
            "api_server_updates": self.api_server_updates,
            "blocked_keys": self.blocked_keys,
            "reasons": self.reasons,
        }


def _parse_scalar(raw: str) -> Any:
    s = raw.strip()
    low = s.lower()
    if low in {"true", "yes", "on"}:
        return True
    if low in {"false", "no", "off"}:
        return False
    if low in {"null", "none"}:
        return None
    if (s.startswith("[") and s.endswith("]")) or (s.startswith("{") and s.endswith("}")):
        return json.loads(s)
    try:
        return int(s)
    except ValueError:
        pass
    try:
        return float(s)
    except ValueError:
        pass
    return s


def parse_set_assignments(set_items: list[str]) -> dict[str, Any]:
    """Parse repeatable ``--set key=value`` CLI assignments."""
    parsed: dict[str, Any] = {}
    for item in set_items:
        if "=" not in item:
            raise ValueError(f"Invalid --set assignment (expected key=value): {item!r}")
        key, raw_val = item.split("=", 1)
        key = key.strip()
        if not key:
            raise ValueError(f"Empty key in --set assignment: {item!r}")
        parsed[key] = _parse_scalar(raw_val)
    return parsed


def _coerce_value(spec: ParamSpec, raw: Any) -> tuple[bool, Any, str]:
    vt = spec.value_type
    if vt == "bool":
        if isinstance(raw, bool):
            return True, raw, ""
        if isinstance(raw, int) and raw in (0, 1):
            return True, bool(raw), ""
        if isinstance(raw, str) and raw.strip().lower() in {"true", "false", "1", "0", "yes", "no"}:
            return True, raw.strip().lower() in {"true", "1", "yes"}, ""
        return False, raw, f"{spec.key} expects bool, got {raw!r}"
    if vt == "int":
        if isinstance(raw, bool) or not isinstance(raw, int) or raw <= 0:
            if spec.key == "api_server.log_requests_level" and isinstance(raw, int) and not isinstance(raw, bool) and 0 <= raw <= 3:
                return True, raw, ""
            return False, raw, f"{spec.key} expects positive int, got {raw!r}"
        return True, int(raw), ""
    if vt == "int_or_none":
        if raw is None:
            return True, None, ""
        if isinstance(raw, bool) or not isinstance(raw, int) or raw <= 0:
            return False, raw, f"{spec.key} expects positive int or null, got {raw!r}"
        return True, int(raw), ""
    if vt == "float":
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            return False, raw, f"{spec.key} expects float, got {raw!r}"
        val = float(raw)
        if not math.isfinite(val) or val <= 0.0:
            return False, raw, f"{spec.key} expects positive float, got {raw!r}"
        return True, val, ""
    if vt == "simulate_acc_len":
        if raw is None or raw is False:
            return True, -1.0, ""
        if raw is True:
            return False, raw, f"{spec.key} expects positive float or <=0/null/off to disable, got True"
        if isinstance(raw, str):
            low = raw.strip().lower()
            if low in {"", "none", "null", "off", "false"}:
                return True, -1.0, ""
            try:
                val = float(low)
            except ValueError:
                return False, raw, f"{spec.key} expects float or <=0/null/off, got {raw!r}"
        elif isinstance(raw, (int, float)):
            val = float(raw)
        else:
            return False, raw, f"{spec.key} expects float or <=0/null/off, got {raw!r}"
        if not math.isfinite(val):
            return False, raw, f"{spec.key} expects finite float, got {raw!r}"
        return True, (val if val > 0.0 else -1.0), ""
    if vt == "capture_sizes":
        if isinstance(raw, int) and not isinstance(raw, bool) and raw > 0:
            return True, [raw], ""
        if isinstance(raw, list) and raw and all(isinstance(x, int) and not isinstance(x, bool) and x > 0 for x in raw):
            return True, sorted(set(int(x) for x in raw)), ""
        if isinstance(raw, str):
            parts = [p.strip() for p in raw.split(",") if p.strip()]
            if parts and all(p.isdigit() and int(p) > 0 for p in parts):
                return True, sorted(set(int(p) for p in parts)), ""
        return False, raw, f"{spec.key} expects list of positive ints (e.g. [1,2,4,8]), got {raw!r}"
    if vt == "fused_op_backend":
        val = str(raw).strip().lower()
        if val not in VALID_FUSED_OP_BACKENDS:
            return False, raw, f"{spec.key} must be one of {sorted(VALID_FUSED_OP_BACKENDS)}, got {raw!r}"
        return True, val, ""
    return True, str(raw), ""


def classify_config_patch(
    updates: dict[str, Any],
    *,
    mode: str | None = None,
    execution_mode: str | None = None,
    boot_limits: dict[str, Any] | None = None,
) -> ConfigClassifyResult:
    """Fail-Closed classification of SGLang runtime parameter updates."""
    norm_mode = (execution_mode or mode or "eager").strip().lower()
    if norm_mode not in {"eager", "npu_graph", "aclgraph", "npugraph_ex", "torch_compile"}:
        norm_mode = "npu_graph" if "graph" in norm_mode else "eager"

    limits = boot_limits or {}
    normalized: dict[str, Any] = {}
    worker_updates: dict[str, Any] = {}
    scheduler_updates: dict[str, Any] = {}
    internal_state_updates: dict[str, Any] = {}
    api_server_updates: dict[str, Any] = {}
    blocked_keys: list[str] = []
    reasons: list[str] = []

    needs_cold = False
    needs_recapture = False
    invalidate_compile_cache = False
    highest_hot_tier = TIER_HOT_CONFIG_FAST

    if not updates:
        return ConfigClassifyResult(
            tier=TIER_HOT_CONFIG_FAST,
            recapture_decode_graph=False,
            invalidate_compile_cache=False,
        )

    for raw_key, raw_val in sorted(updates.items()):
        key = KEY_ALIASES.get(raw_key.strip(), raw_key.strip())
        if key in COMPILE_CACHE_INVALIDATING_KEYS:
            needs_cold = True
            invalidate_compile_cache = True
            blocked_keys.append(key)
            reasons.append(f"Compile/backend parameter {key} requires cold_restart with cache isolation.")
            continue

        spec = PARAM_REGISTRY.get(key)
        if spec is None:
            needs_cold = True
            blocked_keys.append(key)
            reasons.append(f"Unregistered parameter {key!r} blocked by Fail-Closed whitelist (cold_restart).")
            continue

        ok, coerced, err = _coerce_value(spec, raw_val)
        if not ok:
            needs_cold = True
            blocked_keys.append(key)
            reasons.append(err)
            continue

        # Bounded boot-limit guardrails (e.g., max_running_requests_cap <= boot max_running_requests).
        if key == "scheduler.max_running_requests_cap" and coerced is not None:
            boot_max = limits.get("max_running_requests")
            if isinstance(boot_max, int) and boot_max > 0 and coerced > boot_max:
                needs_cold = True
                blocked_keys.append(key)
                reasons.append(
                    f"{key}={coerced} exceeds boot max_running_requests={boot_max}; cold_restart required."
                )
                continue

        if key == "worker.cuda_graph_bs_decode":
            boot_max_bs = limits.get("max_cuda_graph_bs") or limits.get("max_running_requests")
            if isinstance(boot_max_bs, int) and boot_max_bs > 0 and max(coerced) > boot_max_bs:
                needs_cold = True
                blocked_keys.append(key)
                reasons.append(
                    f"{key} max={max(coerced)} exceeds boot capture buffer limit={boot_max_bs}; cold_restart required."
                )
                continue

        allowed_tier = spec.modes_allowed.get(norm_mode, TIER_COLD_RESTART)
        if allowed_tier == TIER_COLD_RESTART:
            needs_cold = True
            if spec.invalidate_compile_cache_on_cold:
                invalidate_compile_cache = True
            blocked_keys.append(key)
            reasons.append(f"{key} is not hot-updatable in execution mode {norm_mode!r}; cold_restart required.")
            continue

        normalized[key] = coerced
        if spec.scope == "worker":
            worker_updates[key] = coerced
        elif spec.scope == "scheduler":
            scheduler_updates[key] = coerced
        elif spec.scope == "internal_state":
            internal_state_updates[key] = coerced
            scheduler_updates[key] = coerced
        elif spec.scope == "api_server":
            api_server_updates[key] = coerced

        if allowed_tier == TIER_HOT_CONFIG_GRAPH:
            highest_hot_tier = TIER_HOT_CONFIG_GRAPH
            if spec.requires_recapture_in_graph:
                needs_recapture = True
        elif allowed_tier == TIER_HOT_CONFIG_SCHEDULER and highest_hot_tier == TIER_HOT_CONFIG_FAST:
            highest_hot_tier = TIER_HOT_CONFIG_SCHEDULER

    if needs_cold:
        return ConfigClassifyResult(
            tier=TIER_COLD_RESTART,
            recapture_decode_graph=False,
            invalidate_compile_cache=invalidate_compile_cache,
            normalized_updates=normalized,
            worker_updates=worker_updates,
            scheduler_updates=scheduler_updates,
            internal_state_updates=internal_state_updates,
            api_server_updates=api_server_updates,
            blocked_keys=blocked_keys,
            reasons=reasons,
        )

    return ConfigClassifyResult(
        tier=highest_hot_tier,
        recapture_decode_graph=needs_recapture,
        invalidate_compile_cache=False,
        requires_quiesce=bool(needs_recapture or worker_updates or scheduler_updates),
        normalized_updates=normalized,
        worker_updates=worker_updates,
        scheduler_updates=scheduler_updates,
        internal_state_updates=internal_state_updates,
        api_server_updates=api_server_updates,
        blocked_keys=[],
        reasons=reasons,
    )
