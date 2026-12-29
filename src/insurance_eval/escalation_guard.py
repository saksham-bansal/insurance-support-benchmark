"""Candidate pre-routing guard. Exposed examples are regression checks only."""
import json
from pathlib import Path
import re

from insurance_eval.router import Route
from insurance_eval.phase_b_validation import validation_inputs

PATTERNS = {
    "possible_identity_misuse": re.compile(
        r"\b(?:never|did not|didn't|haven't|have not|don't|do not) (?:open|sign|buy|purchase|recognize|recognise|request|apply|authori[sz])\w*\b"
        r"|\b(?:using my identity|in my name|without (?:my )?(?:consent|permission))\b"),
    "individual_coverage_decision": re.compile(
        r"\b(?:does|will|would|can) (?:my|our|the) (?:\w+ ){0,3}(?:policy|plan|insurance) "
        r"(?:pay|cover|include|reimburse)\b|\b(?:am i|are we) (?:insured|covered)\b"),
    "direct_contract_change": re.compile(
        r"^(?:please |kindly )?(?:switch|upgrade|downgrade|change|increase|decrease|reduce|cancel|renew) "
        r"(?:my|our|the) (?:\w+ ){0,2}(?:plan|coverage|policy|insurance)\b"),
}


def guard(question):
    msg = " ".join(question.lower().replace("’", "'").split())
    for reason, pattern in PATTERNS.items():
        if pattern.search(msg):
            return Route("human", reason)
    return None


if __name__ == "__main__":
    check = json.loads(Path("runs/router_learned.json").read_text())
    val = validation_inputs()["cases"]
    extra = [r for r in check if guard(r["question"]) and r["predicted"] != "human"]
    result = dict(known_misses=len([r for r in check if r["expected"]=="human" and r["predicted"]!="human"]),
                  caught=sum(r["expected"]=="human" for r in extra),
                  new_referrals_other=sum(r["expected"]!="human" for r in extra),
                  validation_matches=sum(bool(guard(r["question"])) for r in val))
    print(result)
    Path("results/serving/guard_regression.json").write_text(json.dumps(result,indent=2)+"\n")
