import unittest

from insurance_eval.stress_probe import inputs, make_notebook, PROBES
from insurance_eval.validation_report import interval


class Comparison(unittest.TestCase):
    def test_probe_isolation(self):
        data = inputs()
        self.assertEqual(len(set(c["id"] for c in data["cases"])), 12)
        self.assertTrue(all(set(c) == {"id","question"} for c in data["cases"]))
        notebook = make_notebook()
        cells = notebook["cells"]
        for cell in cells[2:]:
            compile("".join(cell["source"]), "probe", "exec")
        self.assertNotIn("validation-39.json", str(notebook))
        self.assertIn("probe-{step}.json", str(notebook))
        for _,_,expected,forbidden in PROBES:
            self.assertNotIn(expected, str(notebook))
            self.assertNotIn(forbidden, str(notebook))

    def test_paired_interval(self):
        ok = dict(correct=True, verdict="pass")
        bad = dict(correct=False, verdict="pass")
        self.assertEqual(interval([ok,bad], [ok,bad], ["a","b"]), [0,0])
        self.assertEqual(interval([bad,bad], [ok,ok], ["a","b"]), [-100,-100])
