"""Self-contained opt-in HotSwap runtime & /ma/control v1 CLI for sglang."""

from sglang.srt.hotswap.adapter import get_adapter
from sglang.srt.hotswap.control_protocol import (
    CONTROL_ACTIONS,
    PROTOCOL_VERSION,
    GraphCapabilityError,
    validate_control_request,
    validate_control_response,
)

__all__ = [
    "CONTROL_ACTIONS",
    "GraphCapabilityError",
    "PROTOCOL_VERSION",
    "get_adapter",
    "validate_control_request",
    "validate_control_response",
]
