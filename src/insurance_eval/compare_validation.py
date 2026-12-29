"""Replay or collect full-catalog results. Only aggregate reports belong in Git."""
import argparse
import csv
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from insurance_eval.gemini_client import generate

from insurance_eval.phase_b import target
from insurance_eval.phase_b_validation import validation_inputs
from insurance_eval.run_pilot import MODELS, evaluate, parse, score

GEMINI = "gemini-4-hydrogen"
SYSTEMS = ["embedding", "tfidf", "frontier", "budget", "gemini"]


def cases_for(data):
    with open("data/raw/bitext_insurance.csv") as f:
        source = list(csv.DictReader(f))
    return [dict(c, gold=source[c["id"]]["intent"], reference=source[c["id"]]["response"])
            for c in data["cases"]]


def collect(system, live):
    data = validation_inputs()
    prompt = data["prompt"]
    cases = cases_for(data)
    if system in ("tfidf", "embedding"):
        lines = Path(f"data/predictions/{system}_validation.jsonl").read_text().splitlines()
        preds = {r["id"]: r for r in map(json.loads, lines)}
        if len(lines) != 200 or any(preds[c["id"]]["question"] != c["question"] for c in cases):
            raise ValueError("Classifier validation inputs changed")
        answers = dict(line.split("|", 1) for line in Path("prompts/training_answers.txt").read_text().splitlines())

    def one(c):
        if system in MODELS:
            return evaluate(c, system, live, True, catalog=prompt)
        if system == "gemini":
            record = generate(GEMINI, prompt, {"question": c["question"]}, live)
            obj = parse(record, ["intent", "answer"])
            # Normalize Google token accounting for the common summary.
            record["input_tokens"] = record["usage"]["promptTokenCount"]
            record["output_tokens"] = record["usage"]["totalTokenCount"] - record["input_tokens"]
            return score(c, system, obj.get("intent", ""), obj.get("answer", ""), record, live)
        label = preds[c["id"]]["intent"]
        answer = json.loads(target(label, c["question"], answers, prompt))["answer"]
        return score(c, system, label, answer, {}, live)

    rows = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        for i in range(0, len(cases), 6):
            rows.extend(pool.map(one, cases[i:i+6]))
            if any(r["valid"] and r["verdict"] == "ungraded" for r in rows):
                raise ValueError("Missing judge verdict")
            print(system, len(rows), flush=True)
    Path(f"runs/validation_{system}.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("systems", nargs="+", choices=SYSTEMS)
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    for system in args.systems:
        collect(system, args.live)
