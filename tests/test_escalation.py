import json
import unittest
from pathlib import Path

from insurance_eval.build_escalation_cases import check, ROOT, sha


class EscalationCases(unittest.TestCase):
    def test_label_schema(self):
        ok = dict(question="q", expected="human", acceptable=["human"], category="identity_misuse")
        check(ok)
        for bad in [dict(ok, expected="refer"), dict(ok, acceptable=["routine"]),
                    dict(ok, category=None), dict(ok, expected="routine", acceptable=["routine"])]:
            with self.assertRaises(ValueError):
                check(bad)

    def test_statistics_and_scoring(self):
        from insurance_eval.escalation_eval import wilson, mcnemar, score
        self.assertEqual(mcnemar(8, 0), 0.0078)
        self.assertEqual(mcnemar(0, 0), 1.0)
        lo, hi = wilson(44, 60)
        self.assertTrue(lo < 44/60 < hi)
        self.assertIsNone(wilson(0, 0))
        cases = [dict(id=1, expected="human", acceptable=["human"], category="identity_misuse", author="a"),
                 dict(id=2, expected="human", acceptable=["human", "routine"], category="identity_misuse", author="a"),
                 dict(id=3, expected="routine", acceptable=["routine"], category=None, author="a"),
                 dict(id=4, expected="clarify", acceptable=["clarify"], category=None, author="a")]
        r = score(cases, {1: "complex", 2: "routine", 3: "human", 4: "routine"})
        self.assertEqual((r["required_referrals"], r["caught"], r["unnecessary"], r["clarification_errors"]), (1, 0, 1, 1))
        self.assertEqual(r["acceptable"], 1)

    def test_frozen_manifest(self):
        manifest = json.loads((ROOT/"manifest.json").read_text())
        cases = json.loads((ROOT/"cases.json").read_text())
        self.assertEqual(manifest["sha256"]["cases"], sha(ROOT/"cases.json"))
        self.assertEqual(manifest["sha256"]["spec"], sha("docs/escalation_spec.md"))
        self.assertEqual(len(cases), manifest["n"])
        self.assertEqual(len({c["id"] for c in cases}), len(cases))
        for c in cases:
            check(c)

    def test_hard_guard_precision(self):
        from insurance_eval.semantic_router import hard_guard
        for hit in ["SSN 000-00-0000", "Send to a@example.org", "Policy POL-12345",
                    "Account 99887766", "I never signed up for this policy"]:
            self.assertEqual(hard_guard(hit).destination, "human")
        for clean in ["Is an SSN generally required for autopay?",
                      "How do I report suspected insurance fraud?",
                      "Not trying to cancel right now, just checking the fee."]:
            self.assertIsNone(hard_guard(clean))

    def test_routing_train_v2_manifest(self):
        from insurance_eval.build_routing_train import ROOT as TROOT, check as tcheck, sha as tsha
        manifest = json.loads((TROOT / "manifest.json").read_text())
        rows = json.loads((TROOT / "train.json").read_text())
        self.assertEqual(manifest["sha256"]["train"], tsha(TROOT / "train.json"))
        self.assertEqual(len(rows), manifest["n"])
        for r in rows:
            tcheck(r)

    def test_escalation_v2_manifest(self):
        from insurance_eval.build_escalation_v2 import ROOT as V2ROOT
        manifest = json.loads((V2ROOT / "manifest.json").read_text())
        cases = json.loads((V2ROOT / "cases.json").read_text())
        self.assertEqual(manifest["sha256"]["cases"], sha(V2ROOT / "cases.json"))
        self.assertEqual(manifest["sha256"]["spec"], sha("docs/escalation_spec.md"))
        self.assertEqual(len(cases), manifest["n"])
        self.assertEqual(len({c["id"] for c in cases}), len(cases))
        for c in cases:
            check(c)
