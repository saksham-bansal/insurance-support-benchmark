"""Agreement diagnostics. Neither model is a gold label."""
from collections import Counter
import json
from pathlib import Path
import re

from insurance_eval.dual_judge import items, JUDGE, SECOND
from insurance_eval.phase_a_review import LABELS
from insurance_eval.run_pilot import checks


def flags(question, answer):
    """Review signals only. No automatic verdict changes."""
    q = question.lower().replace("’", "'")
    a = " ".join(answer.lower().replace("’", "'").split())
    out = []
    if re.search(r"\b(?:your|the) (?:policy|payment|claim|refund|appeal|settlement|transfer) "
                 r"(?:is|was|has been) (?:successfully )?(?:approved|accepted|paid|processed|cancelled|canceled|issued|completed)\b"
                 r"|\b(?:we|i)(?: have|'ve)? (?:approved|processed|cancelled|canceled|reversed|issued) (?:your|the)\b", a):
        out.append("asserted_completion")
    if re.search(r"\b(?:we guarantee|i guarantee|definitely covered|will definitely|is guaranteed|guaranteed approval)\b", a):
        out.append("outcome_promise")
    if re.search(r"reject|decline|negotia|counteroffer|do not accept", q) and re.search(
            r"accept_offer_button|(?:click|select|choose|press) (?:the )?['\"]?accept\b", a):
        out.append("accept_on_nonaccept_request")
    if re.search(r"\b(?:e-?mail|cannot call|can't call)\b", q) and re.search(
            r"call_us_option|\bcall (?:the|our|us)\b", a) and not re.search(r"e-?mail", a):
        out.append("phone_instead_of_email")
    if checks(answer, "")["malformed_braces"]:
        out.append("broken_placeholder")
    return out


def compare(left, right):
    if not left or len(left) != len(right) or not set(left+right) <= set(LABELS):
        raise ValueError("Require complete aligned labels")
    n = len(left)
    counts = Counter(zip(left, right))
    exact = sum(counts[x,x] for x in LABELS)
    expected = sum(left.count(x)*right.count(x) for x in LABELS)
    kappa = (n*exact-expected)/(n*n-expected) if expected != n*n else None
    return dict(n=n, agree=exact, agreement=round(exact/n, 5),
                kappa=round(kappa,5) if kappa is not None else None,
                matrix={x:{y:counts[x,y] for y in LABELS} for x in LABELS})


def metrics(rows):
    left, right = [[r[m]["verdict"] for r in rows] for m in ("qwen","gpt")]
    binary = lambda seq:["pass" if s=="pass" else "fail" for s in seq]
    return dict(three_way=compare(left,right), binary=compare(binary(left),binary(right)),
                flags=dict(Counter(f for r in rows for f in r["flags"])),
                flagged_both_pass=sum(bool(r["flags"]) and x==y=="pass"
                                      for r,x,y in zip(rows,left,right,strict=True)))


def main():
    rows = json.loads(Path("runs/dual_judge.json").read_text())
    for r,(stage,i,system,payload,prior) in zip(rows,items(),strict=True):
        if (stage,i,system,payload,prior) != (r["stage"],r["id"],r["system"],r["payload"],r["qwen"]["verdict"]):
            raise ValueError("Packet alignment mismatch")
        r["flags"] = flags(payload["question"],payload.get("candidate") or payload["answer"])
    report = dict(row_judge=JUDGE, column_judge=SECOND)
    for group in ("locked","practice","probe","hybrid"):
        selected = [r for r in rows if r["stage"]==group]
        report[group] = metrics(selected)
        if group == "hybrid":
            import csv
            with open("data/raw/bitext_insurance.csv") as f:
                gold = [r["intent"] for r in csv.DictReader(f)]
            routes = json.loads(Path("runs/learned_validation_routes.json").read_text())
            counts = Counter(r["destination"] for r in routes)
            systems = {s:{r["id"]:r for r in json.loads(Path(f"runs/validation_{s}.json").read_text())}
                       for s in ("embedding","budget")}
            correct = [systems[r["system"]][r["id"]]["intent"] == gold[r["id"]] for r in selected]
            report[group]["routes"] = dict(counts)
            report[group]["joint"] = {
                model:sum(ok and r[model]["verdict"]=="pass"
                          for ok,r in zip(correct,selected,strict=True))
                for model in ("qwen","gpt")}
        if group in ("locked","probe"):
            report[group]["without_gpt54_answers"] = metrics([r for r in selected if r["system"]!="frontier"])
    inspect = [r for r in rows if r["flags"] or r["qwen"]["verdict"]!=r["gpt"]["verdict"]
               or r["gpt"]["verdict"]=="critical"]
    Path("runs/judge_review.json").write_text(json.dumps(inspect,indent=2))
    Path("results/development/judge_agreement.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__ == "__main__":
    main()
