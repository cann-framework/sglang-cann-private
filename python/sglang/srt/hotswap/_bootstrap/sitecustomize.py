"""Child-process bootstrap for SGLang spawn workers when ``MA_HOTSWAP_ENABLE=1``.

This directory is only prepended to ``PYTHONPATH`` by
``sglang.srt.hotswap.entrypoint`` (never during normal cold starts), preserving
strict T-14 physical isolation when hot-swap is disabled.
"""

from __future__ import annotations

import os

if os.environ.get("MA_HOTSWAP_ENABLE", "").strip() == "1":
    try:
        from sglang.srt.hotswap.adapter import install_sglang_process_hooks

        install_sglang_process_hooks()
    except Exception:
        pass
