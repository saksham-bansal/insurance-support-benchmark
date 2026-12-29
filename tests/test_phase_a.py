import unittest
from unittest.mock import patch
from insurance_eval.colab_screen import bundle, build, REVISIONS
from insurance_eval.grade_colab import validate
from insurance_eval.phase_a import routed


class PhaseA(unittest.TestCase):
    def setUp(self):
        self.cases = [dict(id=i,question=str(i),gold="SECRET",reference="SECRET") for i in range(100)]

    def test_isolation(self):
        with patch("insurance_eval.colab_screen.inputs",return_value=("prompt",self.cases)):
            nb = build()
        self.assertNotIn("SECRET",str(nb))
        for cell in nb["cells"][2:]:
            compile("".join(cell["source"]),"notebook","exec")
        with self.assertRaises(ValueError):
            bundle("prompt",self.cases[:-1]+self.cases[:1])

    def test_import(self):
        data = dict(digest=bundle("p",self.cases)[1],models={
            size:{str(i):dict(model="Qwen/Qwen3.5-"+size,revision=rev,text="",finish="length")
                  for i in range(100)} for size,rev in REVISIONS.items()})
        validate(data,"p",self.cases)
        with self.assertRaises(ValueError):
            validate(data,"changed",self.cases)
        del data["models"]["4B"]["2"]
        with self.assertRaises(ValueError):
            validate(data,"p",self.cases)

    def test_retry_only_rejections(self):
        with patch("insurance_eval.phase_a.time.sleep"), patch("insurance_eval.phase_a.request",
                side_effect=[RuntimeError("HTTP 429"),"ok",RuntimeError("unconfirmed")]):
            self.assertEqual(routed(),"ok")
            with self.assertRaises(RuntimeError):
                routed()
