import json
from pathlib import Path
import unittest
from insurance_eval.audit_final import slot_check
from insurance_eval.final_costs import estimate


class FinalCosts(unittest.TestCase):
    def test_known_unknown_and_broken_braces(self):
        allowed = {"{{URL}}"}
        self.assertFalse(slot_check("{{URL}} twice {{URL}}", allowed)["residual_braces"])
        self.assertEqual(slot_check("{{FAKE}}", allowed)["unknown"], 1)
        self.assertTrue(slot_check("{{URL}", allowed)["residual_braces"])

    def test_measured_mix(self):
        audit = json.loads(Path("results/final_test/audit.json").read_text())
        gpu = json.loads(Path("results/serving/t4_summary.json").read_text())
        result = estimate(audit, gpu)
        self.assertEqual(result["plans"][4]["share"],41/585)
        self.assertEqual(result["plans"][7]["share"],1)
        row = next(x for x in result["scenarios"] if x["calls"]==10**6 and x["batch"]==4)
        self.assertEqual([c["gpus"] for c in row["costs"]], [0,0,0,0,2,2,17,16])
        self.assertAlmostEqual(row["costs"][2]["usd"], 29.469744)
        with self.assertRaises(ValueError):
            estimate(audit | {"routine_n":200}, gpu)
