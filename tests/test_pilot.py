"""Offline checks. No credentials or model downloads needed."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from insurance_eval.openrouter_client import connect, reserve
from insurance_eval.run_pilot import checks, evaluate, parse, summarize


class PilotTests(unittest.TestCase):
    def test_budget_and_duplicate_calls(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = connect(Path(tmp)/"ledger")
            self.assertIsNone(reserve(db,"a","model",1.1))
            with self.assertRaises(RuntimeError):
                reserve(db,"a","model",.01)
            with self.assertRaises(RuntimeError):
                reserve(db,"b","model",1.0, cap=2.0)
            with self.assertRaises(RuntimeError):
                reserve(db,"c","model",1.9)
            with db:
                db.execute("UPDATE calls SET response='{}'")
            self.assertEqual(reserve(db,"a","model",1.1),{})
            db.close()

    def test_diagnostics(self):
        flags = checks("Your claim has been approved {{BAD}} {oops}", "{{EXPECTED}}")
        self.assertTrue(all(flags.values()))
        self.assertFalse(any(checks("Open {{SITE}}.", "{{SITE}}").values()))

    def test_invalid_and_truncated(self):
        for text,stop in [('{"intent":"abc"}',"length"),("oops","stop"),("null","stop")]:
            self.assertEqual(parse(dict(text=text,finish=stop),["intent"]),{})

    @patch("insurance_eval.run_pilot.request")
    def test_no_reference_to_candidate_or_identity_to_judge(self, call):
        case = dict(id=1,question="Q",reference="REFERENCE",gold="GOLD",routes={"a":"A"})
        call.side_effect = [dict(text=json.dumps(obj),finish="stop") for obj in
                            [dict(intent="a",answer="A"),dict(verdict="pass",reason="ok")]]
        result = evaluate(case,"budget",False,True)
        self.assertEqual(set(call.call_args_list[0].args[2]),{"question","workflows"})
        self.assertEqual(set(call.call_args_list[1].args[2]),{"question","reference","candidate"})
        self.assertFalse(result["correct"])
        self.assertEqual(summarize([result])["judge"],{"pass":1})

    def test_local_template(self):
        case = dict(id=1,question="Q",reference="R",gold="a",routes={"a":"A"})
        result = evaluate(case,"template",False,False)
        self.assertEqual(result["answer"],"A")
        self.assertEqual(result["verdict"],"ungraded")

    def test_review(self):
        from insurance_eval.review_answers import compare, sample
        cases = [dict(question=str(i),reference="r") for i in range(100)]
        systems = {k:[dict(answer="sample",verdict="pass")]*100 for k in ("a","b","c")}
        blind, key, digest = sample(cases,systems)
        self.assertEqual(len(set(x["question"] for x in blind)),60)
        self.assertEqual(set(blind[0]),{"question","answer","reference"})
        result = compare(dict(set=digest,labels=["pass"]*59+["critical"]),key,digest)
        self.assertEqual(result["critical_misses"],1)
        with self.assertRaises(ValueError):
            compare(dict(set="mismatch",labels=key),key,digest)

    def test_stress(self):
        from insurance_eval.build_stress_cases import build
        cases = build()
        self.assertEqual(len({x["question"] for x in cases}),195)
        self.assertEqual(len({x["family"] for x in cases}),26)
        self.assertEqual(sum(x["suite"]=="critical" for x in cases),130)

    def test_product_aliases_and_ambiguity(self):
        from insurance_eval.product_templates import product
        self.assertEqual(product("I want auto insurance for my car"),"auto")
        self.assertIsNone(product("home and pet insurance"))
        self.assertIsNone(product("policy details"))

    @patch("insurance_eval.run_pilot.request")
    def test_catalog_prompt_never_exposes_routes_or_answers(self, call):
        case = dict(id=4,question="customer",gold="secret_label",reference="hidden",routes={"bad":"poison"})
        call.return_value = dict(text='{"intent":"agent","answer":"here"}',finish="stop")
        for system in ("frontier","budget"):
            evaluate(case,system,False,False,catalog="full catalog")
            self.assertEqual(call.call_args.args[1:3],("full catalog",{"question":"customer"}))

    def test_catalog_matches_training_and_dev_ids(self):
        from insurance_eval.full_context import inputs
        prompt, cases = inputs()
        self.assertEqual(len(cases),100)
        self.assertTrue(all("routes" not in c for c in cases))
        manifest = json.loads(Path("results/dataset/held_out_row_ids.json").read_text())
        self.assertEqual(sorted(c["id"] for c in cases),manifest["dev"])
        self.assertIn("calculate_insurance_quote:",prompt)

    def test_paired_context_counts_and_order(self):
        from insurance_eval.compare_context import pair
        old = [dict(id=i,verdict=v) for i,v in enumerate(["pass","fail","pass","fail"])]
        new = [dict(id=i,verdict=v) for i,v in enumerate(["pass","pass","fail","pass"])]
        self.assertEqual(pair(old,new),dict(gained=2,lost=1,unchanged_pass_status=1,exact_p=1.0))
        with self.assertRaises(ValueError):
            pair(old,new[::-1])

    @patch("insurance_eval.classify_context.request")
    def test_intent_only_input(self, request):
        from insurance_eval.classify_context import classify,taxonomy
        from insurance_eval.full_context import inputs
        catalog,cases=inputs()
        prompt,labels=taxonomy(catalog)
        request.return_value=dict(text='{"intent":"unknown"}',finish="stop",cost=0,seconds=1,input_tokens=2)
        row=classify(cases[0],"mock",prompt,labels,False)
        self.assertEqual(len(labels),39)
        self.assertFalse(row["valid"])
        self.assertEqual(request.call_args.args[2],{"question":cases[0]["question"]})
        self.assertNotIn("{{WEBSITE_URL}}",prompt)
