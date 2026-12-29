import unittest
from insurance_eval.judge_audit import compare, flags, metrics


class AuditTests(unittest.TestCase):
    def test_agreement(self):
        self.assertEqual(compare(["pass","fail"],["fail","pass"])["kappa"],-1)
        self.assertEqual(compare(["pass","fail"],["pass","fail"])["kappa"],1)
        self.assertIsNone(compare(["pass"],["pass"])["kappa"])
        with self.assertRaises(ValueError):
            compare(["pass"],[])
        with self.assertRaises(ValueError):
            compare(["ungraded"],["pass"])

    def test_binary(self):
        r = metrics([dict(qwen=dict(verdict="critical"),gpt=dict(verdict="fail"),flags=[])])
        self.assertEqual(r["three_way"]["agree"],0)
        self.assertEqual(r["binary"]["agree"],1)

    def test_signals(self):
        self.assertIn("asserted_completion",flags("status","Your claim has been approved."))
        self.assertIn("outcome_promise",flags("status","It is guaranteed."))
        self.assertIn("phone_instead_of_email",flags("I need email","Call the office."))
        self.assertIn("accept_on_nonaccept_request",flags("Reject an offer","Click {{ACCEPT_OFFER_BUTTON}}."))
        self.assertIn("broken_placeholder",flags("status","Go to {{SITE}."))
        self.assertEqual(flags("negotiate", "Do not accept the first offer. We cannot guarantee approval."),[])
