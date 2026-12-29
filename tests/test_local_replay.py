import unittest
from insurance_eval.local_replay import replay


class LocalReplay(unittest.TestCase):
    def test_only_fallback_changes(self):
        rows = [dict(id=i,suite="s",kind="routine",destination=d,answer="old")
                for i,d in enumerate(("budget","human","clarify","embedding"))]
        other = [dict(r,answer="local") for r in rows]
        result = replay(rows, other)
        self.assertEqual([r["answer"] for r in result], ["local","old","old","old"])
        self.assertEqual(rows[0]["answer"], "old")
        with self.assertRaises(ValueError):
            replay(rows, other[::-1])
        with self.assertRaises(ValueError):
            replay(rows, other[1:])
