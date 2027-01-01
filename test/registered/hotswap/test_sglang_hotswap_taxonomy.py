"""Unit tests for sglang.srt.hotswap taxonomy, fused-op rebinder, NPU graph errors, and launcher."""

from __future__ import annotations

import importlib
from pathlib import Path
import sys
import tempfile
import types
import unittest


def _bootstrap_sglang_hotswap() -> None:
    here = Path(__file__).resolve()
    repo_root = next(p for p in here.parents if (p / "python" / "sglang" / "srt" / "hotswap" / "__init__.py").is_file())
    py_root = repo_root / "python"
    if str(py_root) not in sys.path:
        sys.path.insert(0, str(py_root))
    expected_srt = str((py_root / "sglang" / "srt").resolve())
    need_stub = False
    try:
        mod = importlib.import_module("sglang.srt")
        if expected_srt not in [str(Path(p).resolve()) for p in getattr(mod, "__path__", [])]:
            need_stub = True
    except Exception:
        need_stub = True
    if need_stub:
        cur = py_root
        parent_obj = None
        for idx, part in enumerate(("sglang", "srt")):
            name = ".".join(("sglang", "srt")[: idx + 1])
            cur = cur / part
            existing = sys.modules.get(name)
            if existing is not None and hasattr(existing, "__path__"):
                paths = list(existing.__path__)
                if str(cur) not in paths:
                    existing.__path__ = [str(cur)] + paths
                mod_obj = existing
            else:
                mod_obj = types.ModuleType(name)
                mod_obj.__path__ = [str(cur)]
                mod_obj.__package__ = name
                sys.modules[name] = mod_obj
            if parent_obj is not None:
                setattr(parent_obj, part, mod_obj)
            parent_obj = mod_obj


_bootstrap_sglang_hotswap()

from sglang.srt.hotswap.adapter import get_adapter, sglang_fused_op_rebinder  # noqa: E402
from sglang.srt.hotswap.control_protocol import GraphCapabilityError  # noqa: E402
from sglang.srt.hotswap.entrypoint import _ensure_bootstrap_pythonpath  # noqa: E402
from sglang.srt.hotswap.local_launcher import render_launch_script  # noqa: E402
from sglang.srt.hotswap.npu_graph import SGLangGraphCapabilityError  # noqa: E402
from sglang.srt.hotswap.param_taxonomy import classify_config_patch, parse_set_assignments  # noqa: E402
from sglang.srt.hotswap.session_store import HotswapClientError  # noqa: E402
from sglang.srt.hotswap.taxonomy import classify_changes  # noqa: E402


class SglangHotswapTaxonomyTest(unittest.TestCase):
    def test_code_taxonomy_tiers_and_self_protection(self) -> None:
        # 1. Pure helper change in eager -> hot_fast
        r_fast = classify_changes(
            {"sglang/srt/layers/helper.py": ("def f(x):\n    return x + 1\n", "def f(x):\n    return x + 2\n")},
            execution_mode="eager",
            policy_mode="fast_iter",
        )
        self.assertEqual(r_fast.tier, "hot_fast")

        # 2. Model forward change in npugraph -> hot_graph
        r_graph = classify_changes(
            {
                "sglang/srt/models/deepseek_v2.py": (
                    "class M:\n    def forward(self, x):\n        return x + 1\n",
                    "class M:\n    def forward(self, x):\n        return x + 2\n",
                )
            },
            execution_mode="npu_graph",
            policy_mode="fast_iter",
        )
        self.assertEqual(r_graph.tier, "hot_graph")

        # 3. Editing sglang/srt/hotswap itself -> cold_restart
        r_self = classify_changes(
            {"sglang/srt/hotswap/plugin_worker.py": ("X = 1\n", "X = 2\n")},
            execution_mode="eager",
            policy_mode="fast_iter",
        )
        self.assertEqual(r_self.tier, "cold_restart")

        # 4. Native C++/CUDA source file -> cold_restart
        r_cpp = classify_changes(
            {"sgl-kernel/csrc/op.cu": ("int a = 1;\n", "int a = 2;\n")},
            execution_mode="eager",
            policy_mode="fast_iter",
        )
        self.assertEqual(r_cpp.tier, "cold_restart")

    def test_param_taxonomy_and_graph_error_hierarchy(self) -> None:
        self.assertTrue(issubclass(SGLangGraphCapabilityError, GraphCapabilityError))
        patch = parse_set_assignments(["scheduler.max_running_requests_cap=32"])
        res = classify_config_patch(patch, execution_mode="eager")
        self.assertEqual(res.tier, "hot_config_scheduler")
        cold_res = classify_config_patch({"unknown_boot_only_flag": 99}, execution_mode="eager")
        self.assertEqual(cold_res.tier, "cold_restart")

    def test_sglang_fused_op_rebinder_clears_cache_and_restores(self) -> None:
        class _FakeFusedOp:
            def forward(self, x):
                return x + 1

        def _new_forward(self, x):
            return x + 10

        inst = _FakeFusedOp()
        inst._compiled_native = object()
        inst._original_forward_method = types.MethodType(_FakeFusedOp.forward, inst)
        orig_native = inst._compiled_native
        restorers = []

        touched = sglang_fused_op_rebinder(
            model_roots=[inst],
            old_cls=_FakeFusedOp,
            attr_name="forward",
            prev_fn=_FakeFusedOp.forward,
            new_wrapped_fn=_new_forward,
            raw_new_fn=_new_forward,
            restorers=restorers,
        )
        self.assertEqual(touched, 1)
        self.assertIsNone(inst._compiled_native)
        self.assertEqual(inst._original_forward_method(5), 15)

        for r in reversed(restorers):
            r()
        self.assertIs(inst._compiled_native, orig_native)
        self.assertEqual(inst._original_forward_method(5), 6)

    def test_render_launch_script_env_handling(self) -> None:
        eng = get_adapter()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            code_root = tmp_path / "repo"
            (code_root / "python" / "sglang").mkdir(parents=True)
            session_dir = tmp_path / "sessions" / "s1"

            launch_sh = render_launch_script(
                session_dir=session_dir,
                code_root=code_root,
                model_path="/models/test-model",
                port=18081,
                instance_id="inst-sg",
                control_token="tok-sg",
                extra_env=[
                    "EXTRA_PYTHONPATH=/opt/extra-sgl",
                    "PYTHONNOUSERSITE=0",
                    "SGLANG_LOG_LEVEL=INFO",
                ],
                adapter=eng,
            )
            body = launch_sh.read_text(encoding="utf-8")
            self.assertIn("/opt/extra-sgl", body)
            self.assertIn("unset PYTHONNOUSERSITE", body)
            self.assertIn("export SGLANG_LOG_LEVEL=INFO", body)
            self.assertIn("exec python3 -m sglang.srt.hotswap.entrypoint", body)

            with self.assertRaises(HotswapClientError):
                render_launch_script(
                    session_dir=session_dir,
                    code_root=code_root,
                    model_path="/models/test-model",
                    port=18081,
                    instance_id="inst-sg",
                    control_token="tok-sg",
                    extra_env=["MA_CONTROL_TOKEN=override"],
                    adapter=eng,
                )

    def test_spawn_worker_bootstrap_pythonpath(self) -> None:
        import os

        orig_pp = os.environ.get("PYTHONPATH")
        try:
            os.environ["PYTHONPATH"] = "/opt/existing"
            bdir = _ensure_bootstrap_pythonpath()
            self.assertTrue((Path(bdir) / "sitecustomize.py").is_file())
            self.assertTrue(os.environ["PYTHONPATH"].startswith(bdir + os.pathsep))
            # Idempotent second call
            before = os.environ["PYTHONPATH"]
            _ensure_bootstrap_pythonpath()
            self.assertEqual(os.environ["PYTHONPATH"], before)
        finally:
            if orig_pp is None:
                os.environ.pop("PYTHONPATH", None)
            else:
                os.environ["PYTHONPATH"] = orig_pp


if __name__ == "__main__":
    unittest.main()
