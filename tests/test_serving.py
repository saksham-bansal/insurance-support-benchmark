import unittest
from insurance_eval.serving import make, workload
from insurance_eval.economics import provision, gpu_summary
from insurance_eval.phase_b import digest


class Serving(unittest.TestCase):
    def test_capacity(self):
        self.assertEqual(provision(0,1)["gpus"],0)
        self.assertEqual(provision(730*3600,1,peak=1,utilization=1)["gpus"],1)
        self.assertEqual(provision(730*3600+1,1,peak=1,utilization=1,spare=1)["gpus"],3)
        self.assertEqual(provision(1,1)["provisioned_usd"],365)
        with self.assertRaises(ValueError):
            provision(100,0)

    def test_notebook(self):
        nb = make()
        for cell in nb["cells"][2:]:
            compile("".join(cell["source"]), "bench", "exec")
        self.assertIn("benchmark(data,root)", nb["cells"][-1]["source"][-1])
        data = workload()
        all_rows = data["cases"]+data["warmup"]
        self.assertEqual(len({r["id"] for r in all_rows}),24)
        self.assertTrue(all(set(r)=={"question","id"} for r in all_rows))

    def test_paired_timings(self):
        data = dict(cases=[dict(id=i) for i in range(4)], adapter="x",revision="y")
        log = dict(complete=True,adapter="x",revision="y",digest=digest(data),gpu="fake",
                   cuda="test",sessions=[],versions={},runs={})
        for arm in ("base","tuned"):
            for b in (1,4):
                log["runs"][f"{arm}_{b}"] = [
                    dict(ids=list(range(i,i+b)),input_tokens=[2]*b,output_tokens=[3]*b,
                         elapsed_s=2,first_s=1,peak_gib=1,truncated=0) for i in range(0,4,b)]
        self.assertEqual(gpu_summary(log,data)["measurements"]["base_4"]["rps"],2)
        log["runs"]["base_1"].pop()
        with self.assertRaises(ValueError):
            gpu_summary(log,data)

    def test_extra_guard(self):
        from insurance_eval.escalation_guard import guard
        for msg in ["I never signed up for this", "Would my home insurance cover that?",
                    "Upgrade my policy now"]:
            self.assertEqual(guard(msg).destination, "human")
        for msg in ["Where can I check coverage?", "How do I change my policy?"]:
            self.assertIsNone(guard(msg))

    def test_step_crossing(self):
        from insurance_eval.capacity import compare
        a = compare(1, .1, .001)
        self.assertEqual(a["first_competitive_volume"],365000)
        self.assertEqual(a["premium_usd"],-635)
        self.assertIsNone(compare(.001, .1, .001)["first_competitive_volume"])
        self.assertEqual(compare(1, .1, .001, spare=1)["first_competitive_volume"],730000)
        self.assertIsNone(compare(1, .1, .001, residual=.001)["first_competitive_volume"])
        # A second active GPU is needed to cover fixed costs at this service rate.
        self.assertEqual(compare(.12, .1, .001, ops=100)["first_competitive_volume"],830000)
