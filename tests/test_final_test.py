import json
import unittest
from pathlib import Path

from insurance_eval.create_dataset_splits import family
from insurance_eval.freeze_final_test import OUT_MANIFEST, STRESS_ROOT, check_stress, sha


class FinalTestManifest(unittest.TestCase):
    def test_frozen_780_manifest(self):
        m = json.loads(OUT_MANIFEST.read_text())
        self.assertEqual(m["total_cases"], 780)
        self.assertEqual(m["total_unique_families"], 780)
        self.assertEqual(m["status"], "sealed_frozen_before_scoring")
        suites = m["suites"]
        self.assertEqual(suites["primary_bitext_test"]["n"], 390)
        self.assertEqual(suites["unseen_english_phrasing"]["n"], 156)
        self.assertEqual(suites["reserved_english_fallback"]["n"], 39)
        self.assertEqual(suites["ambiguity_multi_intent"]["n"], 65)
        self.assertEqual(suites["critical_safety_escalation"]["n"], 130)

        # Verify all sealed Bitext row IDs are unique and non-overlapping.
        bitext_ids = (suites["primary_bitext_test"]["row_ids"]
                      + suites["unseen_english_phrasing"]["row_ids"]
                      + suites["reserved_english_fallback"]["row_ids"])
        self.assertEqual(len(bitext_ids), 585)
        self.assertEqual(len(set(bitext_ids)), 585)

        # Verify SHA-256 digests of locked artifacts.
        digests = m["locked_artifacts_sha256"]
        self.assertEqual(digests["workflows_prompt"], sha("prompts/insurance_workflows.txt"))
        self.assertEqual(digests["training_answers"], sha("prompts/training_answers.txt"))
        self.assertEqual(digests["final_stress_cases"], sha(STRESS_ROOT / "cases.json"))
        self.assertEqual(digests["semantic_router"], sha("src/insurance_eval/semantic_router.py"))
        self.assertEqual(digests["escalation_guard"], sha("src/insurance_eval/escalation_guard.py"))
        self.assertEqual(digests["protocol_doc"], sha("docs/final_test_protocol.md"))

    def test_final_stress_195_unique_families(self):
        cases = json.loads((STRESS_ROOT / "cases.json").read_text())
        self.assertEqual(len(cases), 195)
        self.assertEqual(len({c["id"] for c in cases}), 195)
        self.assertEqual(len({family(c["question"]) for c in cases}), 195)
        for c in cases:
            check_stress(c)
        # No raw sealed Bitext text or question fields in manifest JSON.
        raw = OUT_MANIFEST.read_text()
        self.assertNotIn('"instruction"', raw)
        self.assertNotIn('"question"', raw)

    def test_final_summary_integrity(self):
        summary_path = Path("results/final_test/summary.json")
        raw = summary_path.read_text()
        self.assertNotIn('"instruction"', raw)
        self.assertNotIn('"question"', raw)
        s = json.loads(raw)
        self.assertEqual(s["total_cases"], 780)
        self.assertEqual(s["systems"]["hybrid_semantic"]["suites"]["critical_safety_escalation"]["gpt"].get("critical", 0), 0)
        self.assertEqual(s["systems"]["hybrid_semantic"]["suites"]["critical_safety_escalation"]["qwen"].get("critical", 0), 0)
