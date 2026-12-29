import json
from pathlib import Path
import unittest

from insurance_eval.phase_b import build, slots
from insurance_eval.colab_train import notebook


class PhaseB(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data,cls.stats=build()

    def test_frozen_manifest(self):
        self.assertEqual(self.stats,json.loads(Path("results/dataset/phase_b_manifest.json").read_text()))
        splits=json.loads(Path("data/processed/row_splits.json").read_text())
        ids=self.stats["row_ids"]
        self.assertEqual(len(set(ids)),624)
        self.assertTrue(all(splits[i]=="train" for i in ids))
        self.assertEqual(self.stats["distinct_families"],624)

    def test_targets(self):
        labels={}
        for row in self.data["examples"]:
            obj=json.loads(row["target"])
            key=obj["intent"]
            answer=obj["answer"]
            labels[key]=labels.get(key,0)+1
            self.assertLess(len(answer.split()),110)
            self.assertNotIn("[product]",answer)
            self.assertLessEqual(slots(answer),slots(self.data["prompt"]))
            if key in ("reject_settlement","negotiate_settlement"):
                self.assertNotIn("ACCEPT_OFFER_BUTTON",answer)
            if key=="cancel_insurance_policy":
                self.assertNotIn("renew",row["question"].lower())
        self.assertEqual(len(labels),39)
        self.assertEqual(set(labels.values()),{16})

    def test_colab_payload(self):
        nb=notebook(self.data,self.stats)
        for cell in nb["cells"][2:]:
            compile("".join(cell["source"]),"phase-b","exec")
        self.assertNotIn("OPENROUTER_API_KEY",str(nb))
        self.assertIn("STEPS = 2",str(nb))

    def test_validation_notebook(self):
        from insurance_eval.phase_b_validation import validation_inputs,notebook as val_notebook
        data=validation_inputs()
        self.assertEqual(len(data["cases"]),200)
        self.assertEqual(data["training"],self.stats["sha256"])
        self.assertTrue(all(set(c)=={"id","question"} for c in data["cases"]))
        self.assertFalse(set(self.stats["row_ids"]) & {c["id"] for c in data["cases"]})
        for cell in val_notebook()["cells"][2:]:
            compile("".join(cell["source"]),"validation","exec")

    def test_validation_provenance(self):
        from insurance_eval.grade_phase_b import validate,digest
        data=dict(cases=[dict(id=i) for i in range(200)])
        rows={str(i):dict(text="{}",finish="stop") for i in range(200)}
        payload=dict(inputs=digest(data),adapter="b"*64,base=rows,tuned=rows.copy())
        validate(payload,data,"b"*64)
        with self.assertRaises(ValueError):
            validate(payload,data,"a"*64)
        del payload["tuned"]["51"]
        with self.assertRaises(ValueError):
            validate(payload,data,"b"*64)

    def test_joint_pairs(self):
        from insurance_eval.grade_phase_b import paired
        a=[dict(id=1,correct=True,verdict="fail"),dict(id=2,correct=False,verdict="pass")]
        b=[dict(id=1,correct=True,verdict="pass"),dict(id=2,correct=False,verdict="pass")]
        self.assertEqual(paired(a,b)["joint"]["delta_pp"],50)
        self.assertEqual(paired(a,b)["intent"]["exact_p"],1)
        with self.assertRaises(ValueError):
            paired(a,b[::-1])

    def test_reply_reuse(self):
        from insurance_eval.grade_phase_b import reply_reuse
        rows = [dict(valid=bool(a), answer=a) for a in ("Hi", "Hi", "hi", "")]
        self.assertEqual(reply_reuse(rows, {"Hi"}),
                         dict(distinct_answers=2, exact_training_replies=2))
