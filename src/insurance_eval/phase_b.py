"""Build a deterministic, training-only workflow supervision set."""
import csv
import hashlib
import json
from pathlib import Path
import random
import re
from collections import Counter, defaultdict

from insurance_eval.colab_screen import REVISIONS
from insurance_eval.create_dataset_splits import family
from insurance_eval.product_templates import product

OFFLINE = {"appeal_denied_insurance_claim", "negotiate_settlement", "reject_settlement"}
PUBLIC = {"agent","customer_service","human_agent","check_rates","calculate_insurance_quote",
          "compare_insurance_policies","general_information","buy_insurance_policy"}
SEED = 117
PER_INTENT = 16


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()


def slots(text):
    return set(re.findall(r"\{\{[A-Z_0-9]+\}\}", text))


def target(label, question, answers, catalog):
    kind = product(question)
    section = "{{"+kind.upper()+"_INSURANCE_SECTION}}" if kind else "the section for your insurance type"
    text = answers[label].replace("[product]",section)
    if label not in OFFLINE:
        prefix = "Go to {{WEBSITE_URL}}"
        if label not in PUBLIC:
            prefix += " and sign in"
        text = prefix+". "+text
    if len(text.split())>=110 or slots(text)-slots(catalog) or re.search(r"[{}]",re.sub(r"\{\{[A-Z_0-9]+\}\}","",text)):
        raise ValueError(label)
    return json.dumps(dict(intent=label,answer=text),ensure_ascii=False)


def build():
    source=Path("data/raw/bitext_insurance.csv")
    split=Path("data/processed/row_splits.json")
    if hashlib.sha256(source.read_bytes()).hexdigest()!="bab50241ddc3c4680757d791a0e64b3613d3443367d56e6c19f3ecdd063e6130":
        raise ValueError("Unexpected Bitext revision")
    if hashlib.sha256(split.read_bytes()).hexdigest()!="e06aa28db06a89476c0649a2811e984917621e0eb3f150c29a5a8586eb3c7759":
        raise ValueError("Unexpected split")
    prompt=Path("prompts/insurance_workflows.txt").read_text()
    if hashlib.sha256(prompt.encode()).hexdigest()!="237f78c1eaae2d55c7c81780440276c8f70620fdb21b28fd31736af483cf51e8":
        raise ValueError("Phase A prompt changed")
    catalog=dict(re.findall(r"^([a-z_]+): (.+)$",prompt,re.M))
    lines=Path("prompts/training_answers.txt").read_text().splitlines()
    answers=dict(line.split("|",1) for line in lines)
    if len(lines)!=39 or set(answers)!=set(catalog):
        raise ValueError("Missing or duplicate workflow")
    for label, text in answers.items():
        if slots(text)!=slots(catalog[label]):
            raise ValueError(f"Workflow placeholders differ for {label}")
    groups=defaultdict(list)
    owners=defaultdict(set)
    raw_ok=Counter()
    with source.open() as f:
        for i,(row,subset) in enumerate(zip(csv.DictReader(f),json.loads(split.read_text()),strict=True)):
            if subset!="train":
                continue
            label=row["intent"]
            if len(row["response"].split())<110 and slots(row["response"])<=slots(prompt):
                raw_ok[label]+=1
            q=row["instruction"]
            key=family(q)
            owners[key].add(label)
            if label=="cancel_insurance_policy" and "renew" in q.lower():
                continue
            if len(q.split())>=3 and "<|" not in q:
                groups[label].append((i,q,key))
    rng=random.Random(SEED)
    samples=[]
    used=set()
    for label in sorted(answers):
        rng.shuffle(groups[label])
        count=0
        for i,q,key in groups[label]:
            if len(owners[key])!=1 or key in used:
                continue
            used.add(key)
            samples.append(dict(id=i,question=q,target=target(label,q,answers,prompt)))
            count+=1
            if count==PER_INTENT:
                break
        if count!=PER_INTENT:
            raise ValueError(label)
    rng.shuffle(samples)
    payload=dict(prompt=prompt,examples=samples,revision=REVISIONS["4B"],seed=SEED)
    audit=dict(source="Bitext training questions with authored workflow answers",seed=SEED,
               raw_intents_with_short_known_slot_replies=len(raw_ok),examples=len(samples),
               intent_count=len(answers),per_intent=PER_INTENT,distinct_families=len(used),
               distinct_targets=len({s["target"] for s in samples}),sha256=digest(payload),
               row_ids=[s["id"] for s in samples])
    return payload,audit


if __name__=="__main__":
    data,stats=build()
    Path("runs").mkdir(exist_ok=True)
    Path("runs/phase_b_train.json").write_text(json.dumps(data))
    Path("results/dataset/phase_b_manifest.json").write_text(json.dumps(stats,indent=2)+"\n")
    print({k:v for k,v in stats.items() if k!="row_ids"})
