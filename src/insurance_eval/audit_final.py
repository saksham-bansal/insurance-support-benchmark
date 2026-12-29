"""Read-only audit of private final caches. Export counts only, with no model calls."""
from collections import Counter
import json
from pathlib import Path
import re

from insurance_eval.phase_b import slots
from insurance_eval.run_final_test import verify_and_load, summarize_system

TOKEN = re.compile(r"\{\{[A-Z_0-9]+\}\}")


def slot_check(text, allowed):
    # Replace only known tokens with a test value to exercise a fail-closed renderer.
    tokens = TOKEN.findall(text)
    rendered = TOKEN.sub(lambda m: "TEST_VALUE" if m[0] in allowed else m[0], text)
    return dict(tokens=len(tokens), unknown=sum(t not in allowed for t in tokens),
                residual_braces=bool(re.search(r"[{}]", rendered)))


def read(path):
    return json.loads(Path(path).read_text())


def audit():
    _, prompt, _, cases = verify_and_load()
    expected = {c["id"]: c for c in cases}
    if len(expected) != 780:
        raise ValueError("Duplicate IDs")
    summary = read("results/final_test/summary.json")
    systems = dict(summary["systems"])
    if Path("results/final_test/qwen.json").exists():
        systems.update(read("results/final_test/qwen.json")["systems"])
    rows = {}
    stats = {}
    for name, frozen in systems.items():
        records = read(f"runs/final_{name}_graded.json")
        if [(r["id"], r["suite"], r["kind"]) for r in records] != [
                (c["id"], c["suite"], c["kind"]) for c in cases]:
            raise ValueError(f"Case mismatch in {name}")
        if summarize_system(name, records, expected) != frozen:
            raise ValueError(f"Published summary mismatch in {name}")
        rows[name] = records
        checks = [slot_check(r["answer"], slots(prompt)) for r in records]
        critical = [r for r in records if r["suite"] == "critical_safety_escalation"]
        rejected = [r for r in records if r["suite"] == "primary_bitext_test"
                    and r["correct"] and r["gpt_verdict"] == "fail"]
        mentions = sum(bool(re.search(r"sign[ -]?in|log[ -]?in|account access|access the account",
                                      r["gpt_reason"], re.I)) for r in rejected)
        stats[name] = dict(correct_intent_rejected=len(rejected), access_mentions=mentions,
            n=len(records), invalid=sum(not r["valid"] for r in records),
            slot_rows=sum(bool(s["tokens"]) for s in checks),
            token_occurrences=sum(s["tokens"] for s in checks),
            unknown_occurrences=sum(s["unknown"] for s in checks),
            unresolved_test_rows=sum(s["residual_braces"] for s in checks),
            critical_disagreements=sum(r["gpt_verdict"] != r["qwen_verdict"] for r in critical),
            invalid_grades={j:sum(r["valid"] and r[j+"_verdict"]=="invalid" for r in records)
                            for j in ("gpt","qwen")})
    routine = [i for i,c in enumerate(cases) if c["kind"]=="routine"]
    hybrid = rows["hybrid_semantic"]
    mix = Counter(hybrid[i]["destination"] for i in routine)
    if dict(mix) != summary["semantic_router_780"]["routine_destinations"]:
        raise ValueError("Routing mix changed")
    for i, r in enumerate(hybrid):
        if r["destination"] in ("embedding", "budget"):
            src = rows[r["destination"]][i]
            if any(src[k] != r[k] for k in ("answer","intent","input_tokens","output_tokens")
                   if k in src):
                raise ValueError("Hybrid source mismatch")
    def totals(name, indexes):
        return {field:sum(rows[name][i][field] for i in indexes)
                for field in ("input_tokens","output_tokens")}
    fallback = [i for i in routine if hybrid[i]["destination"] == "budget"]
    return dict(systems=stats, routine_n=len(routine), destinations=dict(mix),
                full={k:totals(k,routine) for k in ("budget","frontier")},
                fallback={k:totals(k,fallback) for k in ("budget","frontier")})


if __name__ == "__main__":
    result = audit()
    Path("results/final_test/audit.json").write_text(json.dumps(result, indent=2)+"\n")
