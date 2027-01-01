"""Shared /ma/control v1 protocol & CLI contract test.

This exact test suite runs in BOTH ``vllm-ascend`` (``tests/ut/hotswap/``) and
``sglang`` (``test/registered/hotswap/``) to guarantee identical ``/ma/control``
v1 request/response formats, receipt normalization, fail-closed guards, and CLI
semantics across both inference frameworks.
"""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, HTTPServer
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import types
import unittest


def _detect_and_bootstrap_hotswap_pkg() -> tuple[str, Path]:
    here = Path(__file__).resolve()
    pkg_name = (os.environ.get("HOTSWAP_TEST_PKG") or "").strip()
    py_root: Path | None = None
    pkg_dir: Path | None = None
    for parent in here.parents:
        if (parent / "vllm_ascend" / "hotswap" / "__init__.py").is_file():
            py_root = parent
            pkg_dir = parent / "vllm_ascend" / "hotswap"
            pkg_name = pkg_name or "vllm_ascend.hotswap"
            break
        if (parent / "python" / "sglang" / "srt" / "hotswap" / "__init__.py").is_file():
            py_root = parent / "python"
            pkg_dir = py_root / "sglang" / "srt" / "hotswap"
            pkg_name = pkg_name or "sglang.srt.hotswap"
            break
    if py_root is None or pkg_dir is None:
        raise RuntimeError("Could not locate vllm_ascend.hotswap or sglang.srt.hotswap")

    if str(py_root) not in sys.path:
        sys.path.insert(0, str(py_root))

    parts = pkg_name.split(".")
    parent_pkg = ".".join(parts[:-1])
    expected_parent_dir = str(pkg_dir.parent.resolve())
    need_stub = False
    try:
        mod = importlib.import_module(parent_pkg)
        paths = [str(Path(p).resolve()) for p in getattr(mod, "__path__", [])]
        if expected_parent_dir not in paths:
            need_stub = True
    except Exception:
        need_stub = True

    if need_stub:
        cur = py_root
        parent_obj = None
        for idx in range(len(parts) - 1):
            name = ".".join(parts[: idx + 1])
            cur = cur / parts[idx]
            existing = sys.modules.get(name)
            if existing is not None and hasattr(existing, "__path__"):
                existing_paths = list(existing.__path__)
                if str(cur) not in existing_paths:
                    existing.__path__ = [str(cur)] + existing_paths
                mod_obj = existing
            else:
                mod_obj = types.ModuleType(name)
                mod_obj.__path__ = [str(cur)]
                mod_obj.__package__ = name
                sys.modules[name] = mod_obj
            if parent_obj is not None:
                setattr(parent_obj, parts[idx], mod_obj)
            parent_obj = mod_obj

    return pkg_name, pkg_dir / "session_client.py"


PKG_NAME, SESSION_CLIENT_PATH = _detect_and_bootstrap_hotswap_pkg()


def _import_sub(sub: str):
    return importlib.import_module(f"{PKG_NAME}.{sub}")


class ControlProtocolContractTest(unittest.TestCase):
    def setUp(self) -> None:
        self.proto = _import_sub("control_protocol")
        self.ast_rebind = _import_sub("ast_rebind")
        self.store = _import_sub("session_store")
        self.client = _import_sub("session_client")
        self.adapter_mod = _import_sub("adapter")
        self.adapter = self.adapter_mod.get_adapter()
        self.store.set_active_adapter(self.adapter)

    def test_protocol_version_and_action_schema(self) -> None:
        self.assertEqual(self.proto.PROTOCOL_VERSION, "1")
        required_actions = {
            "ping",
            "hot_code",
            "update_config",
            "get_config",
            "get_stats",
            "freeze_stats",
            "reset_stats",
            "operator_probe",
            "revert",
            "commit",
            "flush_cache",
            "profile_start",
            "profile_stop",
        }
        self.assertEqual(self.proto.CONTROL_ACTIONS, required_actions)

        # Valid requests
        self.assertEqual(self.proto.validate_control_request({"action": "ping"}), [])
        self.assertEqual(
            self.proto.validate_control_request({
                "action": "hot_code",
                "modules": [{"module": "m", "filename": "/tmp/m.py", "new_source": "x=1\n"}],
            }),
            [],
        )
        self.assertEqual(
            self.proto.validate_control_request({"action": "update_config", "worker": {"k": 1}}),
            [],
        )
        self.assertEqual(self.proto.validate_control_request({"action": "revert"}), [])
        self.assertEqual(self.proto.validate_control_request({"action": "commit"}), [])

        # Invalid requests
        self.assertTrue(self.proto.validate_control_request({"action": "unknown_op"}))
        self.assertTrue(self.proto.validate_control_request({"action": "hot_code", "modules": []}))
        self.assertTrue(self.proto.validate_control_request({"action": "update_config"}))

        # Response validation
        self.assertEqual(
            self.proto.validate_control_response("ping", {"ok": True, "protocol_version": "1"}),
            [],
        )
        self.assertEqual(
            self.proto.validate_control_response(
                "hot_code",
                {"ok": True, "rank_results": [{"rank": 0, "ok": True, "generation": 1}]},
            ),
            [],
        )
        self.assertTrue(self.proto.validate_control_response("hot_code", {"ok": True, "rank_results": []}))

    def test_bearer_auth_and_rollback_receipt_contract(self) -> None:
        self.assertEqual(self.proto.verify_bearer_token("Bearer tok-123", "tok-123")[0:2], (True, 200))
        self.assertEqual(self.proto.verify_bearer_token("Bearer wrong", "tok-123")[0:2], (False, 403))
        self.assertEqual(self.proto.verify_bearer_token("", "tok-123")[0:2], (False, 401))
        self.assertEqual(self.proto.verify_bearer_token("Bearer tok-123", "")[0:2], (False, 401))

        clean = self.proto.build_rollback_receipt(
            probe_verdict=None,
            needs_cold_restart=False,
            rank_results=[{"rank": 0, "ok": True, "code_restored": True, "graph_restored": "not_touched"}],
        )
        self.assertTrue(clean["ok"])
        self.assertFalse(clean["dirty"])
        self.assertEqual(clean["session_health"], "clean")
        self.assertNotIn("server_untouched", clean)

        dirty = self.proto.build_rollback_receipt(
            probe_verdict=None,
            needs_cold_restart=False,
            rank_results=[{"rank": 0, "ok": False, "code_restored": False, "graph_restored": "failed"}],
        )
        self.assertFalse(dirty["ok"])
        self.assertTrue(dirty["dirty"])
        self.assertEqual(dirty["session_health"], "dirty")

    def test_two_phase_probe_and_graph_capability_error(self) -> None:
        verdict = self.proto.evaluate_two_phase_probe(
            {"execution_mode": "aclgraph", "compiled_graph_active": True},
            ["mod:fn"],
            ["mod:fn"],
            [{"mod:fn": 0}],
            [{"mod:fn": 0}],
        )
        self.assertEqual(verdict["verdict"], "fx_inlined_bypass")
        self.assertTrue(verdict["needs_cold_restart"])

        hit = self.proto.evaluate_two_phase_probe(
            {"execution_mode": "eager"},
            ["mod:fn"],
            [],
            [{"mod:fn": 2}],
            [{"mod:fn": 3}],
        )
        self.assertEqual(hit["verdict"], "verified_hit")
        self.assertFalse(hit["blocked"])

        domain = self.proto.classify_error_domain(
            self.proto.GraphCapabilityError("missing aclgraph recapture API"),
            default=self.proto.DOMAIN_HOTSWAP_BOUNDARY,
        )
        self.assertEqual(domain, self.proto.DOMAIN_HOTSWAP_BOUNDARY)
        dirty_domain = self.proto.classify_error_domain("rollback_failed: device_dirty")
        self.assertEqual(dirty_domain, self.proto.DOMAIN_AMBIGUOUS_DEVICE_DIRTY)

    def test_engine_package_has_zero_cluster_scheduler_leaks_and_self_protects(self) -> None:
        pkg_dir = Path(self.proto.__file__).resolve().parent
        banned = ("qrun-next", "npu-queue", "serving-agent", "hotswap_core", "engines.vllm", "engines.sglang")
        for py in pkg_dir.rglob("*.py"):
            txt = py.read_text(encoding="utf-8")
            for tok in banned:
                self.assertNotIn(tok, txt, f"{py.name} leaked forbidden reference {tok!r}")

        # Self-protection: editing files inside <engine>/hotswap/ must require cold_restart
        self_rel = f"{PKG_NAME.replace('.', '/')}/ast_rebind.py"
        res = self.adapter.classify_code_diff(
            {self_rel: ("x = 1\n", "x = 2\n")},
            execution_mode="eager",
            policy_mode="fast_iter",
        )
        self.assertEqual(res.tier, "cold_restart")

        # Adapter path_to_module_name must accept 2 arguments (rel_path, code_root)
        if self.adapter.path_to_module_name is not None:
            self.assertEqual(self.adapter.path_to_module_name("pkg/foo.py", None), "pkg.foo")

    def test_ast_rebind_apply_and_rollback(self) -> None:
        self.ast_rebind.reset_runtime_state()
        self.adapter.activate_rebind_hooks()
        mod_name = f"{self.adapter.package_names[0]}._contract_dummy_mod"
        with tempfile.TemporaryDirectory() as tmp:
            src_path = Path(tmp) / "_contract_dummy_mod.py"
            orig_src = "def add_val(x):\n    return x + 1\n"
            src_path.write_text(orig_src, encoding="utf-8")
            mod = types.ModuleType(mod_name)
            mod.__file__ = str(src_path)
            exec(compile(orig_src, str(src_path), "exec"), mod.__dict__)
            sys.modules[mod_name] = mod
            try:
                self.assertEqual(mod.add_val(5), 6)
                new_src = "def add_val(x):\n    return x + 10\n"
                src_path.write_text(new_src, encoding="utf-8")
                res = self.ast_rebind.apply_hot_code_batch(
                    [{"module": mod_name, "filename": str(src_path), "original_source": orig_src, "new_source": new_src}],
                    model_roots=[],
                )
                self.assertEqual(res["generation"], 1)
                self.assertEqual(mod.add_val(5), 15)
                self.assertGreaterEqual(sum(self.ast_rebind.get_stats().values()), 1)
                self.ast_rebind.revert_active_patches()
                self.assertEqual(mod.add_val(5), 6)
            finally:
                sys.modules.pop(mod_name, None)
                self.ast_rebind.reset_runtime_state()

    def test_cli_external_attach_apply_receipt_and_revert_loopback(self) -> None:
        seen_actions: list[str] = []
        pkg_root_name = self.adapter.package_names[0]
        proto = self.proto

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            code_root = tmp_path / "src"
            (code_root / pkg_root_name).mkdir(parents=True)
            (code_root / pkg_root_name / "__init__.py").write_text("", encoding="utf-8")
            helper = code_root / pkg_root_name / "fast_helper.py"
            helper.write_text("def score(x):\n    return x + 1\n", encoding="utf-8")
            sessions_root = tmp_path / "sessions"
            receipt_out = tmp_path / "hotswap-receipt.json"
            module_roots = {pkg_root_name: str((code_root / pkg_root_name).resolve())}

            class _MockHandler(BaseHTTPRequestHandler):
                def log_message(self, format: str, *args: object) -> None:
                    return

                def do_POST(self) -> None:
                    length = int(self.headers.get("Content-Length", "0"))
                    body = json.loads(self.rfile.read(length).decode("utf-8"))
                    action = str(body.get("action", ""))
                    req_errs = proto.validate_control_request(body)
                    assert not req_errs, f"invalid request: {req_errs}"
                    seen_actions.append(action)
                    if action == "ping":
                        resp = {
                            "ok": True,
                            "protocol_version": "1",
                            "instance_id": "inst-contract",
                            "execution_mode": "eager",
                            "rank_results": [
                                {
                                    "rank": 0,
                                    "ok": True,
                                    "instance_id": "inst-contract",
                                    "generation": 0,
                                    "execution_mode": "eager",
                                    "capabilities": {"compatible": True, "missing": []},
                                    "module_roots": module_roots,
                                }
                            ],
                        }
                    elif action == "hot_code":
                        resp = {
                            "ok": True,
                            "generation": 1,
                            "rank_results": [{"rank": 0, "ok": True, "generation": 1, "rebound_count": 1}],
                        }
                    elif action == "revert":
                        resp = {
                            "ok": True,
                            "generation": 0,
                            "rank_results": [
                                {
                                    "rank": 0,
                                    "ok": True,
                                    "generation": 0,
                                    "code_restored": True,
                                    "graph_restored": "not_touched",
                                }
                            ],
                        }
                    else:
                        resp = {"ok": True}
                    resp_errs = proto.validate_control_response(action, resp)
                    assert not resp_errs, f"invalid response: {resp_errs}"
                    raw = json.dumps(resp).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)

            server = HTTPServer(("127.0.0.1", 0), _MockHandler)
            port = server.server_address[1]
            th = threading.Thread(target=server.serve_forever, daemon=True)
            th.start()
            try:
                env = dict(os.environ)
                py_path_root = str(Path(self.proto.__file__).resolve().parents[len(PKG_NAME.split("."))])
                env["PYTHONPATH"] = py_path_root + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")

                # 1. Attach to externally running server via standard CLI
                p_att = subprocess.run(
                    [
                        sys.executable, str(SESSION_CLIENT_PATH),
                        "--sessions-root", str(sessions_root),
                        "attach",
                        "--session", "s1",
                        "--control-url", f"http://127.0.0.1:{port}/ma/control",
                        "--control-token", "tok-secret",
                        "--code-root", str(code_root),
                    ],
                    env=env, capture_output=True, text=True, check=True,
                )
                att_out = json.loads(p_att.stdout)
                self.assertTrue(att_out["ok"])

                # 2. Mutate helper and run apply --auto --receipt-out
                helper.write_text("def score(x):\n    return x + 42\n", encoding="utf-8")
                p_app = subprocess.run(
                    [
                        sys.executable, str(SESSION_CLIENT_PATH),
                        "--sessions-root", str(sessions_root),
                        "apply",
                        "--session", "s1",
                        "--auto",
                        "--receipt-out", str(receipt_out),
                    ],
                    env=env, capture_output=True, text=True, check=True,
                )
                app_out = json.loads(p_app.stdout)
                self.assertTrue(app_out["ok"])
                self.assertTrue(receipt_out.is_file())
                saved = json.loads(receipt_out.read_text(encoding="utf-8"))
                self.assertEqual(saved["apply_mode"], "hot_fast")
                self.assertNotIn("control_token", saved)

                # 3. Revert and verify disk restoration + IDLE state
                p_rev = subprocess.run(
                    [
                        sys.executable, str(SESSION_CLIENT_PATH),
                        "--sessions-root", str(sessions_root),
                        "revert",
                        "--session", "s1",
                    ],
                    env=env, capture_output=True, text=True, check=True,
                )
                rev_out = json.loads(p_rev.stdout)
                self.assertTrue(rev_out["ok"])
                self.assertIn("return x + 1", helper.read_text(encoding="utf-8"))
                self.assertEqual(seen_actions, ["ping", "hot_code", "revert"])
            finally:
                server.shutdown()
                server.server_close()


if __name__ == "__main__":
    unittest.main()
