"""Time the warm local gate and template rendering, excluding any fallback service."""
from collections import Counter
import json
from pathlib import Path
import platform
from time import perf_counter
import numpy as np
from insurance_eval import routing_model
from insurance_eval.encode_questions import encode, load_encoder
from insurance_eval.phase_b import target
from insurance_eval.phase_b_validation import validation_inputs
from insurance_eval.train_intent_classifiers import fit_predict


def main():
    data = validation_inputs()
    answers = dict(line.split("|", 1) for line in Path("prompts/training_answers.txt").read_text().splitlines())
    _, _, clf, rows, train, _, _ = fit_predict("embedding")
    actions = routing_model.fit(rows, train)
    start = perf_counter()
    encoder = load_encoder()
    load_s = perf_counter()-start

    def decide(q):
        vector = encode([q], encoder)
        p = clf.predict_proba(vector)[0]
        kind = routing_model.action_label(actions, actions.predict_proba(vector)[0])
        dest = routing_model.combine(q, p.max(), "template_nano", kind).destination
        reply = target(clf.classes_[p.argmax()], q, answers, data["prompt"]) if dest=="embedding" else None
        return dest,reply,clf.classes_[p.argmax()]

    cases = data["cases"]
    for c in cases[:10]:
        decide(c["question"])
    expected = json.loads(Path("runs/learned_validation_routes.json").read_text())
    times, counts = [], Counter()
    replay = []
    changed = 0
    labels_changed = 0
    choices = {s:json.loads(Path(f"runs/validation_{s}.json").read_text())
               for s in ("embedding","budget","base","tuned")}
    correct = Counter()
    accepted = Counter()
    tokens = Counter()
    for c, e in zip(cases,expected,strict=True):
        start = perf_counter()
        dest, reply, label = decide(c["question"])
        times.append((perf_counter()-start)*1000)
        i = len(times)-1
        assert c["id"] == e["id"] == choices["embedding"][i]["id"]
        changed += int(dest != e["destination"])
        labels_changed += int(label != choices["embedding"][i]["intent"])
        replay.append(dict(id=c["id"],destination=dest,intent=label))
        if dest in choices:
            for scheme, arm in [("template_nano",dest), ("local","base" if dest=="budget" else dest),
                                ("tuned_nano","tuned" if dest=="embedding" else dest)]:
                r = choices[arm][i]
                assert r["id"] == c["id"]
                if arm=="embedding" and json.loads(reply)["answer"] != r["answer"]:
                    raise ValueError(f"Unscored template at {i}")
                ok = r["verdict"]=="pass"
                correct[scheme] += int(ok and r["correct"])
                accepted[scheme] += int(ok)
            if dest == "budget":
                for field in ("input_tokens","output_tokens"):
                    tokens[field] += choices["budget"][i][field]
        counts[dest] += 1
    Path("runs/cpu_routes.json").write_text(json.dumps(replay,indent=2))
    report = dict(changed_routes=changed,changed_labels=labels_changed, joint=correct,
                  accepted=accepted,nano_tokens=tokens, arch=platform.machine(), os=platform.system(), threads=3, warmup=10,
                  batch=1, n=len(times), destinations=counts, encoder_load_s=load_s,
                  p50_p95_ms=np.percentile(times,[50,95]).tolist(), requests_s=len(times)*1000/sum(times))
    print(report)
    Path("results/serving").mkdir(exist_ok=True)
    Path("results/serving/cpu.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    main()
