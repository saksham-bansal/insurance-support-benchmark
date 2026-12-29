import unittest
from insurance_eval.router import dispatch, route, SYSTEMS


class RouterTests(unittest.TestCase):
    def test_priority(self):
        for s in SYSTEMS:
            self.assertEqual(route("Refund and email help", .99, s).destination, "human")
            self.assertEqual(route("Which one is pending?", .99, s).destination, "clarify")
            self.assertEqual(route("I can't call", .99, s).destination, SYSTEMS[s][1])
            self.assertEqual(route("policy details", .80, s).destination, SYSTEMS[s][0])
            self.assertEqual(route("policy details", .79, s).destination, SYSTEMS[s][1])
            with self.assertRaises(ValueError):
                route("policy details", float("nan"), s)

    def test_local_and_no_calls(self):
        for text in ["email", "a and b", "claim", "pending", "confirm my status"]:
            self.assertNotEqual(route(text, .1, "local").destination, "budget")
        for text in ["SSN 123456789", "a@example.org", "which option"]:
            self.assertTrue(dispatch(text, .9, "template_nano", {})[1])
        d, _ = dispatch("policy details", .81, "local", {"embedding":lambda q:""})
        self.assertEqual(d.destination, "human")

    def test_id_and_outcome_isolation(self):
        from insurance_eval.phase_c import index, evaluate
        with self.assertRaises(ValueError):
            index([dict(id=1),dict(id=1)], [1,2])
        cases = [dict(id=1, question="Refund"),dict(id=2, question="Which one?"),
                 dict(id=3, question="claim information")]
        records = {"embedding":{3:dict(answer="a",correct=False,verdict="pass")}}
        summary, first = evaluate("local", cases, [.9]*3, records, .8, True)
        self.assertEqual((summary["answered"], summary["joint"]), (1,0))
        records["embedding"][3]["correct"] = True
        updated, second = evaluate("local", cases, [.9]*3, records, .8, True)
        self.assertEqual(updated["joint"],1)
        self.assertEqual(first,second)

    def test_routing_versions(self):
        from insurance_eval import router_v2, router_v3
        for rule in (router_v2.route,router_v3.route):
            self.assertEqual(rule("Please waive this charge", .95, "local").destination,"human")
            self.assertEqual(rule("How do I file a claim?", .94, "local").destination,"embedding")
            self.assertEqual(rule("How do I email support?", .94, "local").destination,"base")
