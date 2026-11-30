from __future__ import annotations

import ast
import io
import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from opensim_coder import model as model_mod
from opensim_coder.config import EXAMPLES_DIR
from opensim_coder.evaluation import normalized_exact_match, parse_benchmark_jsonl
from opensim_coder.finetuning import CausalConversationDataset, CausalPaddingCollator, _extract_token_ids
from opensim_coder.settings import import_adapter_zip, load_app_settings, save_app_settings, validate_settings
from opensim_coder.training_data import parse_training_jsonl
from opensim_coder.validation import validate_generated_output, validate_opensim_xml, validate_python_script
from opensim_coder.xml_validation import validate_xml


VALID_OSIM_XML = (
    '<OpenSimDocument Version="40600"><Model name="LegPendulum"><Ground name="ground"/>'
    '<BodySet><objects><Body name="shank"><mass>3.5</mass><mass_center>0 -0.2 0</mass_center>'
    '<inertia>0.05 0.05 0.005 0 0 0</inertia></Body></objects></BodySet>'
    '<JointSet><objects><PinJoint name="knee"><socket_parent_frame>/ground</socket_parent_frame>'
    '<socket_child_frame>/bodyset/shank</socket_child_frame><coordinates><Coordinate name="knee_flexion">'
    '<motion_type>rotational</motion_type><default_value>0.0</default_value><range>0.0 2.09</range>'
    '</Coordinate></coordinates></PinJoint></objects></JointSet></Model></OpenSimDocument>'
)


class FakeBatchEncoding(dict):
    pass


class FakeTokenizer:
    pad_token_id = 0
    eos_token_id = 2

    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=False):
        ids = [10 + idx for idx, _ in enumerate(messages)]
        if not add_generation_prompt:
            ids.extend([99, 2])
        return FakeBatchEncoding({"input_ids": [ids]})


class TestValidationAndExtraction(unittest.TestCase):
    def test_extract_code_block_handles_fences_and_nested_opensim_document(self) -> None:
        fenced_xml = f"Here is the model:\n```xml\n{VALID_OSIM_XML}\n```\nDone."
        self.assertEqual(model_mod.extract_code_block(fenced_xml, "OpenSim 4.6 .osim model XML"), VALID_OSIM_XML)
        prose_xml = f"Output:\n{VALID_OSIM_XML}\nExtra text"
        self.assertEqual(model_mod.extract_code_block(prose_xml, "OpenSim 4.6 .osim model XML"), VALID_OSIM_XML)
        fenced_py = "```python\nimport opensim as osim\nmodel = osim.Model('a.osim')\n```"
        self.assertEqual(
            model_mod.extract_code_block(fenced_py, "OpenSim 4.6 Python API script"),
            "import opensim as osim\nmodel = osim.Model('a.osim')",
        )

    def test_opensim_xml_validation_accepts_valid_and_rejects_broken_models(self) -> None:
        self.assertEqual(validate_opensim_xml(VALID_OSIM_XML).status, "PASS")
        self.assertEqual(validate_opensim_xml("<OpenSimDocument><Model>").status, "FAIL")

        attr_xml = (
            '<OpenSimDocument Version="40600"><Model Name="LegPendulum"><Ground Name="ground"/>'
            '<BodySet><Body Name="shank" Mass="3.5"/></BodySet>'
            '<JointSet><PinJoint Name="knee"/></JointSet></Model></OpenSimDocument>'
        )
        self.assertEqual(validate_opensim_xml(attr_xml).status, "WARN")

        deg_xml = VALID_OSIM_XML.replace("<range>0.0 2.09</range>", "<range>0.0 120.0</range>")
        self.assertEqual(validate_opensim_xml(deg_xml).status, "WARN")

    def test_hardened_xml_blocks_entities_and_checks_xsd(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            secret = Path(tmp) / "mass.txt"
            secret.write_text("42.0", encoding="utf-8")
            xxe_xml = (
                f'<?xml version="1.0"?><!DOCTYPE foo [<!ENTITY xxe SYSTEM "{secret.as_uri()}">]>'
                '<OpenSimDocument Version="40600"><Model name="M"><Ground name="ground"/>'
                '<BodySet><objects><Body name="b"><mass>&xxe;</mass><mass_center>0 0 0</mass_center>'
                '<inertia>1 1 1 0 0 0</inertia></Body></objects></BodySet>'
                '<JointSet><objects><WeldJoint name="j"><socket_parent_frame>/ground</socket_parent_frame>'
                '<socket_child_frame>/bodyset/b</socket_child_frame></WeldJoint></objects></JointSet>'
                "</Model></OpenSimDocument>"
            )
            # If XXE resolved 42.0, mass would be valid; blocked XXE leaves mass unresolved (WARN)
            rep = validate_opensim_xml(xxe_xml)
            self.assertEqual(rep.status, "WARN")
            self.assertIn("b.mass", "\n".join(c.details[0] for c in rep.checks if c.details))

        xsd = b'''<?xml version="1.0"?>
        <xs:schema xmlns:xs="http://www.w3.org/2001/XMLSchema">
          <xs:element name="OpenSimDocument"><xs:complexType><xs:sequence>
            <xs:element name="Model" type="xs:string"/>
          </xs:sequence></xs:complexType></xs:element>
        </xs:schema>'''
        valid = b'<OpenSimDocument><Model>ok</Model></OpenSimDocument>'
        self.assertTrue(validate_xml(valid, xsd).schema_valid)
        self.assertFalse(validate_xml(b'<OpenSimDocument><Other/></OpenSimDocument>', xsd).schema_valid)

    def test_python_validation_flags_syntax_and_hallucinated_opensim_calls(self) -> None:
        self.assertEqual(validate_python_script("def broken(:", api_script=True).status, "FAIL")
        bad_ik = "import opensim as osim\nik = osim.InverseKinematicsTool()\nik.setPathPoints([])\n"
        rep = validate_python_script(bad_ik, api_script=True)
        self.assertEqual(rep.checks[0].status, "PASS")
        self.assertIn("Unrecognized", rep.checks[1].details[0])


class TestDatasetsRepairAndAdapters(unittest.TestCase):
    def test_bundled_train_and_benchmark_datasets_are_valid_and_disjoint(self) -> None:
        train_path = EXAMPLES_DIR / "opensim_train_50.jsonl"
        bench_path = EXAMPLES_DIR / "opensim_benchmark_5.jsonl"
        self.assertTrue(train_path.is_file())
        self.assertTrue(bench_path.is_file())

        train_rows = [json.loads(line) for line in train_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        convs, _ = parse_training_jsonl(train_path.read_bytes())
        bench_cases = parse_benchmark_jsonl(bench_path.read_bytes())

        self.assertEqual(len(convs), 50)
        self.assertEqual(len(bench_cases), 5)
        train_prompts = {row["instruction"].strip() for row in train_rows}
        for case in bench_cases:
            self.assertNotIn(case["prompt"], train_prompts)
            rep = validate_generated_output(case["reference"], case["artifact_type"])
            if case["artifact_type"] == "OpenSim 4.6 .osim model XML":
                self.assertEqual(rep.status, "PASS")
            else:
                self.assertEqual(rep.checks[0].status, "PASS")

    def test_generate_with_repair_retries_once_using_diagnostics(self) -> None:
        prompts_seen: list[str] = []

        def fake_generate(prompt, tokenizer, model, max_new_tokens=700, temperature=0.2):
            prompts_seen.append(prompt)
            if len(prompts_seen) == 1:
                return "<OpenSimDocument Version='40600'><Model name='Broken'>"
            return f"```xml\n{VALID_OSIM_XML}\n```"

        with patch.object(model_mod, "generate_code", side_effect=fake_generate):
            cleaned, report, latency, repairs, init_status = model_mod.generate_with_repair(
                "Build LegPendulum",
                "OpenSim 4.6 .osim model XML",
                None,
                None,
                max_repairs=1,
            )
        self.assertEqual(init_status, "FAIL")
        self.assertEqual(repairs, 1)
        self.assertEqual(report.status, "PASS")
        self.assertEqual(cleaned, VALID_OSIM_XML)
        self.assertGreaterEqual(latency, 0.0)
        self.assertIn("Static validation diagnostics", prompts_seen[1])

    def test_qlora_dataset_handles_transformers_v4_and_v5_chat_templates(self) -> None:
        self.assertEqual(_extract_token_ids([1, 2, 3]), [1, 2, 3])
        self.assertEqual(_extract_token_ids(FakeBatchEncoding({"input_ids": [[4, 5, 6]]})), [4, 5, 6])

        tok = FakeTokenizer()
        convs = [
            [{"role": "user", "content": "q1"}, {"role": "assistant", "content": "a1"}],
            [{"role": "system", "content": "s"}, {"role": "user", "content": "q2"}, {"role": "assistant", "content": "a2"}],
        ]
        ds = CausalConversationDataset(convs, tok, max_length=128)
        batch = CausalPaddingCollator(tok)([ds[0], ds[1]])
        self.assertEqual(batch["input_ids"].shape[0], 2)
        self.assertEqual(batch["attention_mask"].shape, batch["labels"].shape)

    def test_import_adapter_zip_extracts_valid_and_blocks_zip_slip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dest_root = Path(tmp) / "adapters"
            good_buf = io.BytesIO()
            with zipfile.ZipFile(good_buf, "w") as zf:
                zf.writestr("qwen-test-adapter/adapter_config.json", '{"r": 8}')
                zf.writestr("qwen-test-adapter/adapter_model.safetensors", b"weights")
            out_dir = import_adapter_zip(good_buf.getvalue(), dest_root)
            self.assertEqual(out_dir.name, "qwen-test-adapter")
            self.assertTrue((out_dir / "adapter_config.json").is_file())
            self.assertTrue((out_dir / "adapter_model.safetensors").is_file())

            bad_buf = io.BytesIO()
            with zipfile.ZipFile(bad_buf, "w") as zf:
                zf.writestr("qwen-test-adapter/adapter_config.json", '{"r": 8}')
                zf.writestr("qwen-test-adapter/adapter_model.safetensors", b"weights")
                zf.writestr("../../evil.txt", b"nope")
            with self.assertRaises(ValueError):
                import_adapter_zip(bad_buf.getvalue(), dest_root)

    def test_settings_and_normalized_exact_match(self) -> None:
        self.assertTrue(normalized_exact_match("a   b\nc", "a b c"))
        validated = validate_settings({
            "model_cache_dir": "models/huggingface",
            "adapter_search_paths": ["outputs/adapters"],
            "max_new_tokens": 512,
            "temperature": 0.0,
            "use_4bit": True,
        })
        self.assertEqual(validated["max_new_tokens"], 512)
        self.assertEqual(validated["temperature"], 0.0)
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "app_settings.json"
            with patch("opensim_coder.settings.SETTINGS_PATH", cfg_path), patch("opensim_coder.settings.OUTPUT_DIR", Path(tmp)):
                save_app_settings(validated)
                loaded = load_app_settings()
                self.assertEqual(loaded["max_new_tokens"], 512)

    def test_web_and_colab_notebook_syntax(self) -> None:
        ast.parse((ROOT / "src" / "opensim_coder" / "api.py").read_text(encoding="utf-8"), filename="src/opensim_coder/api.py")
        self.assertTrue((ROOT / "web" / "package.json").is_file())
        self.assertTrue((ROOT / "web" / "src" / "App.tsx").is_file())
        nb = json.loads((ROOT / "OpenSim_Coder_Colab.ipynb").read_text(encoding="utf-8"))
        self.assertEqual(len(nb["cells"]), 16)
        for idx, cell in enumerate(nb["cells"]):
            if cell["cell_type"] == "code":
                py_lines = [line for line in "".join(cell["source"]).splitlines() if not line.lstrip().startswith(("%", "!"))]
                ast.parse("\n".join(py_lines), filename=f"colab_cell_{idx}")


if __name__ == "__main__":
    unittest.main()
