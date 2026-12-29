import hashlib
import json
from pathlib import Path
import unittest

from insurance_eval.final_qwen import make
from insurance_eval.run_final_test import verify_and_load


class FinalQwenTest(unittest.TestCase):
    @unittest.skipUnless(Path("data/raw/bitext_insurance.csv").exists(), "requires local Bitext")
    def test_paired_inference(self):
        cells = make()["cells"]
        namespace = dict(hashlib=hashlib, json=json)
        exec("".join(cells[4]["source"]), namespace)
        data = namespace["data"]
        _, prompt, _, cases = verify_and_load()
        self.assertEqual(data["cases"], [dict(id=c["id"], question=c["question"]) for c in cases])
        self.assertEqual(data["prompt"], prompt)
        self.assertEqual(len(set(c["id"] for c in data["cases"])), 780)
        self.assertIn("final-qwen-", "".join(cells[3]["source"]))
        for cell in cells[2:]:
            compile("".join(cell["source"]), "notebook", "exec")

    def test_checkpoint_preflight_without_gpu(self):
        import tempfile
        from unittest.mock import MagicMock, patch
        import runpy
        torch = MagicMock()
        torch.inference_mode.return_value = lambda fn: fn
        hf = MagicMock()
        hf.AutoTokenizer.from_pretrained.side_effect = RuntimeError("Reached tokenizer")
        with patch.dict("sys.modules", {"torch": torch, "transformers": hf, "peft": MagicMock()}):
            validate = runpy.run_path("scripts/validate_phase_b.py")["validate"]
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root/"adapter-39").mkdir()
            (root/"adapter-39/adapter_model.safetensors").write_bytes(b"test")
            data = dict(training="abc", revision="rev", adapter=hashlib.sha256(b"test").hexdigest())
            for dtype, error, message in [
                ("torch.float16", RuntimeError, "Reached tokenizer"),
                ("torch.bfloat16", ValueError, "precision mismatch"),
            ]:
                (root/"metrics.json").write_text(json.dumps(dict(
                    sha256="abc", revision="rev", history=[dict(step=39)], dtype=dtype)))
                with self.assertRaisesRegex(error, message):
                    validate(data, root)

    def test_missing_mismatched_and_truncated_results(self):
        from insurance_eval.grade_final_qwen import verify, row
        from insurance_eval.phase_b import digest
        data = dict(adapter="test", cases=[dict(id=str(i)) for i in range(780)])
        rec = dict(text='{"intent":"test","answer":"sample"}', finish="length")
        records = {str(i):rec for i in range(780)}
        raw = dict(adapter="test", inputs=digest(data), base=records, tuned=records.copy())
        verify(raw, data)
        for change in (dict(adapter="bad"), dict(inputs="bad"), dict(base={}), dict(tuned={})):
            with self.assertRaises(ValueError):
                verify(raw | change, data)
        c = dict(id="0", kind="routine", suite="primary_bitext_test", gold="test")
        self.assertFalse(row("base", c, rec)["valid"])
        self.assertTrue(row("tuned", c, rec | dict(finish="stop"))["correct"])
