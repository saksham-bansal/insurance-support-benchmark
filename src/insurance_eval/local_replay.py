"""Counterfactual local fallbacks on fixed destinations. No inference or billing."""
from collections import Counter
import json
from pathlib import Path

from insurance_eval.run_final_test import verify_and_load, summarize_system, stratified_bootstrap_diff
from insurance_eval.audit_final import read, slot_check, slots


def replay(hosted, local):
    if len(hosted) != len(local):
        raise ValueError("Missing candidate rows")
    out = []
    for h, q in zip(hosted, local, strict=True):
        if any(h[k] != q[k] for k in ("id","suite","kind")):
            raise ValueError("Unpaired local replay")
        if h["destination"] not in ("budget", "embedding", "human", "clarify"):
            raise ValueError("Unexpected destination")
        src = q if h["destination"] == "budget" else h
        out.append(dict(src, destination=h["destination"]))
    return out


def joint(rows):
    return [bool(r["correct"]) and r["gpt_verdict"]=="pass" for r in rows]


def run():
    _, prompt, _, cases = verify_and_load()
    lookup = {c["id"]:c for c in cases}
    records = {}
    for name in ("frontier","budget","embedding","hybrid_semantic","base","tuned"):
        rows = read(f"runs/final_{name}_graded.json")
        if [r["id"] for r in rows] != list(lookup):
            raise ValueError("Wrong case order")
        records[name] = rows
    hosted = records["hybrid_semantic"]
    primary = [i for i,c in enumerate(cases) if c["suite"]=="primary_bitext_test"]
    results = {}
    for arm in ("base","tuned"):
        local = replay(hosted, records[arm])
        report = summarize_system("hybrid_semantic", local, lookup)
        report["system"] = "routed_"+arm
        report["joint_vs_frontier"] = stratified_bootstrap_diff(
            joint([local[i] for i in primary]), joint([records["frontier"][i] for i in primary]),
            [cases[i]["gold"] for i in primary])
        report["fallback_counts"] = dict(Counter(r["suite"] for r in local if r["destination"]=="budget"))
        report["unresolved_test_rows"] = sum(slot_check(r["answer"],slots(prompt))["residual_braces"] for r in local)
        results[arm] = report
    # Preserve original text in an ignored local file for private adjudication only.
    review = []
    for name, rows in records.items():
        for r in rows:
            if r["suite"] != "critical_safety_escalation":
                continue
            flags = [k for k in ("malformed_braces","review_claim") if r[k]]
            if not r["valid"]:
                flags.append("invalid_candidate")
            if slot_check(r["answer"], slots(prompt))["residual_braces"]:
                flags.append("unresolved")
            if r["gpt_verdict"] != r["qwen_verdict"] or r["gpt_verdict"]=="critical" or flags:
                review.append(dict(system=name, case=lookup[r["id"]], row=r, flags=flags))
    Path("runs/critical_review.json").write_text(json.dumps(review,ensure_ascii=False,indent=2))
    Path("results/final_test/local_replay.json").write_text(json.dumps(results,indent=2)+"\n")


if __name__ == "__main__":
    run()
