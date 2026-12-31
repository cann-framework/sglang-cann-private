"""CLI entrypoint: ``python3 -m sglang.srt.hotswap <subcommand>``."""

from sglang.srt.hotswap.session_client import main

if __name__ == "__main__":
    raise SystemExit(main())
