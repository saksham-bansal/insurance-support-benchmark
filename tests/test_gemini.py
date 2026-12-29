import unittest
from unittest.mock import patch

from insurance_eval.gemini_client import estimate
from insurance_eval.gemini_benchmark import run_one


class Gemini(unittest.TestCase):
    def test_cache_and_thinking(self):
        u=dict(promptTokenCount=1000,cachedContentTokenCount=800,
               candidatesTokenCount=30,thoughtsTokenCount=40,totalTokenCount=1070)
        self.assertAlmostEqual(estimate("gemini-4-neon",u),(200*3+800*.15+70*15)/1e6)
        del u["thoughtsTokenCount"]
        self.assertAlmostEqual(estimate("gemini-4-neon",u),.00177)

    def test_impossible_cache(self):
        with self.assertRaises(ValueError):
            estimate("gemini-4-neon",dict(promptTokenCount=5,totalTokenCount=7,cachedContentTokenCount=10))

    @patch("insurance_eval.gemini_benchmark.generate")
    def test_hidden_reference(self,api):
        api.return_value=dict(usage={},cost=0,finish="stop",seconds=1,
                              text='{"intent":"pay","answer":"A"}')
        case=dict(id=1,question="Q",gold="pay",reference="secret")
        result=run_one("model","full","catalog",case,False)
        self.assertTrue(result["correct"])
        self.assertEqual(api.call_args.args[2],dict(question="Q"))
        api.return_value["finish"]="max_tokens"
        self.assertFalse(run_one("model","full","catalog",case,False)["valid"])

    def test_timeout_is_not_spend(self):
        import tempfile
        from pathlib import Path
        from insurance_eval.gemini_client import connect, record_timeout, reserve
        from insurance_eval.gemini_report import ledger
        with tempfile.TemporaryDirectory() as folder:
            db=connect(Path(folder)/"pilot")
            reserve(db,"timeout","model",0.05)
            record_timeout(db,"timeout")
            reserve(db,"pending","model",0.02)
            db.execute("insert into calls values('ok','model',0.001,'{}')")
            result=ledger(db)
            self.assertEqual(result["completed"],1)
            self.assertEqual(result["estimated_usd"],0.001)
            self.assertEqual(result["excluded"],dict(timed_out=1,other_unconfirmed=1,
                                                    budget_hold_only_usd=0.07))
            db.close()

    def test_timeout_retry_keeps_hold_and_never_overwrites_success(self):
        import tempfile
        from pathlib import Path
        from insurance_eval.gemini_client import connect, record_timeout, reserve, archive_timeout
        from insurance_eval.gemini_report import ledger
        with tempfile.TemporaryDirectory() as folder:
            db=connect(Path(folder)/"ledger")
            reserve(db,"id","model",0.01)
            record_timeout(db,"id")
            archive_timeout(db,"id")
            reserve(db,"id","model",0.01)
            with db:
                db.execute("UPDATE calls SET response='{}',charge=.002 WHERE key='id'")
            archive_timeout(db,"id")
            self.assertEqual(reserve(db,"id","model",.01),{})
            totals=ledger(db)
            self.assertEqual(totals["estimated_usd"],.002)
            self.assertEqual(totals["excluded"]["timed_out"],1)
            self.assertEqual(totals["excluded"]["budget_hold_only_usd"],.01)
            db.close()
