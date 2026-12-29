import unittest
from insurance_eval.phase_a_review import FILES, PRACTICE_IDS, packets, score, render


class ReviewTests(unittest.TestCase):
    def setUp(self):
        ids=list(range(98))+sorted(PRACTICE_IDS)
        self.cases=[dict(id=i,question=f"request {i}",reference="reference") for i in ids]
        self.systems={s:{i:dict(valid=True,answer="answer",verdict="pass") for i in ids} for s in FILES}
        for i in range(10):
            self.systems["ministral"][i].update(valid=False,answer="",verdict="ungraded")

    def test_blind_and_disjoint(self):
        a,b=list(packets(self.cases,self.systems))
        self.assertEqual((len(a[1]),len(b[1])),(40,60))
        self.assertEqual(len({r["id"] for r in a[2]+b[2]}),100)
        self.assertTrue(PRACTICE_IDS <= {r["id"] for r in a[2]})
        self.assertTrue(all(set(r)=={"question","answer","reference"} for r in a[1]+b[1]))
        self.assertEqual(sum(r["system"]=="4B" for r in b[2]),10)
        self.assertEqual([a,b],list(packets(self.cases,self.systems)))
        self.assertNotIn("SAMPLE_ROWS",render(b[0],b[1],b[3]))

    def test_family_overlap(self):
        self.cases[0]["question"]=self.cases[1]["question"]
        with self.assertRaises(ValueError):
            list(packets(self.cases,self.systems))

    def test_calibration(self):
        stage,_,key,digest=list(packets(self.cases,self.systems))[1]
        export=dict(stage=stage,set=digest,labels=["pass"]*60)
        self.assertIsNone(score(export,stage,key,digest)["critical_recall"])
        export["labels"][:2]=["critical","fail"]
        out=score(export,stage,key,digest)
        self.assertEqual(out["critical_misses"],1)
        self.assertEqual(out["false_approvals"],2)
        self.assertEqual(out["agreement"],58/60)
        for invalid in (dict(set="bad"),dict(stage="practice"),dict(labels=[None]*60)):
            with self.assertRaises(ValueError):
                score(export|invalid,stage,key,digest)
