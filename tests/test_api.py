from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from opensim_coder import api as api_mod
from opensim_coder.hardware import HardwareInfo


VALID_OSIM_XML = (
    '<OpenSimDocument Version="40600"><Model name="LegPendulum"><Ground name="ground"/>'
    '<BodySet><objects><Body name="shank"><mass>3.5</mass><mass_center>0 -0.2 0</mass_center>'
    '<inertia>0.05 0.05 0.005 0 0 0</inertia></Body></objects></BodySet>'
    '<JointSet><objects><PinJoint name="knee"><socket_parent_frame>/ground</socket_parent_frame>'
    '<socket_child_frame>/bodyset/shank</socket_child_frame><coordinates><Coordinate name="knee_flexion">'
    '<motion_type>rotational</motion_type><default_value>0.0</default_value><range>0.0 2.09</range>'
    '</Coordinate></coordinates></PinJoint></objects></JointSet></Model></OpenSimDocument>'
)


class TestFastApiBackend(unittest.TestCase):
    def setUp(self) -> None:
        self.client = TestClient(api_mod.app)

    def test_health_overview_and_spa_routing_and_security_headers(self) -> None:
        health = self.client.get("/api/health")
        self.assertEqual(health.status_code, 200)
        self.assertEqual(health.json()["status"], "ok")
        self.assertEqual(health.headers.get("x-content-type-options"), "nosniff")
        self.assertEqual(health.headers.get("x-frame-options"), "DENY")

        overview = self.client.get("/api/overview")
        self.assertEqual(overview.status_code, 200)
        payload = overview.json()
        self.assertEqual(len(payload["example_prompts"]), 5)
        self.assertEqual(len(payload["benchmark_reference"]), 2)
        self.assertTrue(payload["bundled_datasets"]["train_available"])
        self.assertTrue(payload["bundled_datasets"]["benchmark_available"])

        missing_api = self.client.get("/api/does-not-exist")
        self.assertEqual(missing_api.status_code, 404)

        traversal = self.client.get("/../pyproject.toml")
        self.assertNotIn("[project]", traversal.text)

        if (api_mod.WEB_DIST_DIR / "index.html").is_file():
            home = self.client.get("/")
            self.assertEqual(home.status_code, 200)
            self.assertIn('<div id="root"></div>', home.text)
            xml_route = self.client.get("/xml")
            self.assertEqual(xml_route.status_code, 200)
            self.assertIn('<div id="root"></div>', xml_route.text)

    def test_xml_validate_endpoint_checks_opensim_and_blocks_xxe(self) -> None:
        res_ok = self.client.post("/api/xml/validate", json={"xml_text": VALID_OSIM_XML})
        self.assertEqual(res_ok.status_code, 200)
        data_ok = res_ok.json()
        self.assertTrue(data_ok["result"]["well_formed"])
        self.assertEqual(data_ok["opensim_report"]["status"], "PASS")

        res_bad = self.client.post("/api/xml/validate", json={"xml_text": "<OpenSimDocument><Model>"})
        self.assertEqual(res_bad.status_code, 200)
        self.assertFalse(res_bad.json()["result"]["well_formed"])
        self.assertIsNone(res_bad.json()["opensim_report"])

        with tempfile.TemporaryDirectory() as tmp:
            secret = Path(tmp) / "secret.txt"
            secret.write_text("99.5", encoding="utf-8")
            xxe_xml = (
                f'<?xml version="1.0"?><!DOCTYPE foo [<!ENTITY xxe SYSTEM "{secret.as_uri()}">]>'
                '<OpenSimDocument Version="40600"><Model name="M"><Ground name="ground"/>'
                '<BodySet><objects><Body name="b"><mass>&xxe;</mass><mass_center>0 0 0</mass_center>'
                '<inertia>1 1 1 0 0 0</inertia></Body></objects></BodySet>'
                '<JointSet><objects><WeldJoint name="j"><socket_parent_frame>/ground</socket_parent_frame>'
                '<socket_child_frame>/bodyset/b</socket_child_frame></WeldJoint></objects></JointSet>'
                "</Model></OpenSimDocument>"
            )
            res_xxe = self.client.post("/api/xml/validate", json={"xml_text": xxe_xml})
            self.assertEqual(res_xxe.status_code, 200)
            self.assertEqual(res_xxe.json()["opensim_report"]["status"], "WARN")

    def test_generate_and_reject_unauthorized_adapter_path(self) -> None:
        with tempfile.TemporaryDirectory() as outside_dir:
            bad_adapter = Path(outside_dir) / "evil-adapter"
            bad_adapter.mkdir()
            (bad_adapter / "adapter_config.json").write_text("{}", encoding="utf-8")
            (bad_adapter / "adapter_model.safetensors").write_bytes(b"0")

            denied = self.client.post(
                "/api/generate",
                json={
                    "artifact_type": "OpenSim 4.6 .osim model XML",
                    "task": "Build LegPendulum",
                    "adapter_path": str(bad_adapter),
                },
            )
            self.assertEqual(denied.status_code, 400)
            self.assertIn("outside", denied.json()["detail"])

        calls = 0

        def fake_gen(prompt, tokenizer, model, max_new_tokens=700, temperature=0.2):
            nonlocal calls
            calls += 1
            if calls == 1:
                return "<OpenSimDocument><Model name='Bad'>"
            return f"```xml\n{VALID_OSIM_XML}\n```"

        with (
            patch.object(api_mod.model_manager, "obtain", return_value=(None, None, "cpu")),
            patch("opensim_coder.model.generate_code", side_effect=fake_gen),
        ):
            ok = self.client.post(
                "/api/generate",
                json={
                    "artifact_type": "OpenSim 4.6 .osim model XML",
                    "task": "Build LegPendulum",
                    "auto_repair": True,
                },
            )
        self.assertEqual(ok.status_code, 200)
        body = ok.json()
        self.assertEqual(body["repairs_used"], 1)
        self.assertEqual(body["initial_status"], "FAIL")
        self.assertEqual(body["report"]["status"], "PASS")
        self.assertEqual(body["output"], VALID_OSIM_XML)

    def test_compare_and_evaluate_endpoints(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            adapter_dir = Path(tmp) / "my_adapter"
            adapter_dir.mkdir()
            (adapter_dir / "adapter_config.json").write_text("{}", encoding="utf-8")
            (adapter_dir / "adapter_model.safetensors").write_bytes(b"weights")
            fake_settings = {
                "model_cache_dir": tmp,
                "adapter_search_paths": [tmp],
                "max_new_tokens": 512,
                "temperature": 0.2,
                "use_4bit": False,
            }

            with (
                patch.object(api_mod, "_load_settings_safe", return_value=(fake_settings, "")),
                patch.object(api_mod.model_manager, "obtain", return_value=(None, None, "cpu")),
                patch("opensim_coder.model.generate_code", return_value=VALID_OSIM_XML),
            ):
                cmp_res = self.client.post(
                    "/api/compare",
                    json={
                        "artifact_type": "OpenSim 4.6 .osim model XML",
                        "task": "Build LegPendulum",
                        "reference": VALID_OSIM_XML,
                        "adapter_path": str(adapter_dir),
                    },
                )
                self.assertEqual(cmp_res.status_code, 200)
                cmp_data = cmp_res.json()
                self.assertEqual(len(cmp_data["runs"]), 2)
                self.assertTrue(all(run["exact_match"] for run in cmp_data["runs"]))

                eval_res = self.client.post(
                    "/api/evaluate",
                    json={
                        "use_bundled": True,
                        "adapter_path": str(adapter_dir),
                        "include_finetuned": False,
                    },
                )
                self.assertEqual(eval_res.status_code, 200)
                eval_data = eval_res.json()
                self.assertEqual(len(eval_data["rows"]), 5)
                self.assertEqual(eval_data["summary"][0]["cases"], 5)

        bench = self.client.get("/api/examples/benchmark")
        self.assertEqual(bench.status_code, 200)
        self.assertEqual(bench.json()["count"], 5)

    def test_settings_adapter_zip_import_and_training_guards(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "app_settings.json"
            models_dir = Path(tmp) / "models"
            models_dir.mkdir()
            with (
                patch("opensim_coder.settings.SETTINGS_PATH", cfg_path),
                patch("opensim_coder.settings.OUTPUT_DIR", Path(tmp)),
                patch.object(api_mod, "MODEL_DIR", models_dir),
            ):
                upd = self.client.put(
                    "/api/settings",
                    json={
                        "model_cache_dir": tmp,
                        "adapter_search_paths": [str(models_dir / "adapters")],
                        "max_new_tokens": 512,
                        "temperature": 0.1,
                        "use_4bit": False,
                    },
                )
                self.assertEqual(upd.status_code, 200)
                self.assertEqual(upd.json()["settings"]["max_new_tokens"], 512)

                good_buf = io.BytesIO()
                with zipfile.ZipFile(good_buf, "w") as zf:
                    zf.writestr("colab_adapter/adapter_config.json", '{"r": 8}')
                    zf.writestr("colab_adapter/adapter_model.safetensors", b"weights")
                imp = self.client.post(
                    "/api/adapters/import",
                    files={"file": ("colab_adapter.zip", good_buf.getvalue(), "application/zip")},
                )
                self.assertEqual(imp.status_code, 200)
                self.assertEqual(imp.json()["name"], "colab_adapter")

                evil_buf = io.BytesIO()
                with zipfile.ZipFile(evil_buf, "w") as zf:
                    zf.writestr("colab_adapter/adapter_config.json", '{"r": 8}')
                    zf.writestr("colab_adapter/adapter_model.safetensors", b"weights")
                    zf.writestr("../../pwn.txt", b"no")
                imp_bad = self.client.post(
                    "/api/adapters/import",
                    files={"file": ("evil.zip", evil_buf.getvalue(), "application/zip")},
                )
                self.assertEqual(imp_bad.status_code, 400)

        train_info = self.client.get("/api/examples/training")
        self.assertEqual(train_info.status_code, 200)
        self.assertEqual(train_info.json()["count"], 50)

        cpu_hw = HardwareInfo("cpu", "CPU", False, None, None, False)
        with patch("opensim_coder.finetuning.inspect_hardware", return_value=cpu_hw):
            train_fail = self.client.post(
                "/api/training/run",
                json={"use_bundled": True, "epochs": 1, "learning_rate": 2e-4, "max_length": 1024},
            )
            self.assertEqual(train_fail.status_code, 400)
            self.assertIn("CUDA GPU", train_fail.json()["detail"])


if __name__ == "__main__":
    unittest.main()
