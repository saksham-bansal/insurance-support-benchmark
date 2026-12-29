"""Build an offline reader from the saved, matched validation predictions."""
import csv
import json
from html import escape as h
from pathlib import Path

from scipy.stats import binomtest
from sklearn.metrics import precision_recall_fscore_support as metrics
from sklearn.feature_extraction.text import TfidfVectorizer


def read(path):
    return json.loads(Path(path).read_text())


def row(values, tag="td"):
    return "<tr>" + "".join(f"<{tag}>{v}</{tag}>" for v in values) + "</tr>"


def table(headers, rows):
    return ('<div class="scroll"><table><thead>' + row(headers, "th") +
            "</thead><tbody>" + "".join(row(r) for r in rows) + "</tbody></table></div>")


def pct(x):
    return f"{100*x:.2f}%"


with open("data/raw/bitext_insurance.csv") as f:
    raw = list(csv.DictReader(f))
splits = read("data/processed/row_splits.json")
ids = [i for i, s in enumerate(splits) if s == "val"]
assert ids == read("results/dataset/held_out_row_ids.json")["val"]
actual = [raw[i]["intent"] for i in ids]
classes = sorted(set(actual))
names = ["TF-IDF", "MiniLM"]
outputs, measures, overall = [], [], []
for key, name in zip(["tfidf", "embedding"], names):
    path = Path(f"data/predictions/{key}_validation.jsonl")
    records = [json.loads(line) for line in path.read_text().splitlines()]
    assert [r["id"] for r in records] == ids
    assert all(r["question"] == raw[r["id"]]["instruction"] for r in records)
    outputs.append(records)
    pred = [r["intent"] for r in records]
    m = metrics(actual, pred, labels=classes, zero_division=0)
    measures.append(m)
    hits = sum(x == y for x, y in zip(actual, pred))
    stored = read(f"results/validation/{key}_intent_metrics.json")
    assert hits / len(ids) == stored["accuracy"] and abs(m[2].mean()-stored["macro_f1"]) < 1e-9
    ci = binomtest(hits, len(ids)).proportion_ci(method="wilson")
    overall.append([name, f"{hits} / {len(ids)}", pct(hits/len(ids)), pct(m[2].mean()),
                    f"{pct(ci.low)} – {pct(ci.high)}"])

# Inspect training vocabulary only. This does not fit another classifier.
vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
vec.fit(raw[i]["instruction"] for i, s in enumerate(splits) if s == "train")
analyze = vec.build_analyzer()
notes = {
    1741: "The missing space in ‘toaccept’ hides the action word. Negotiating would send this person down the wrong path.",
    3049: "The writer wants to negotiate. Rejection would end the discussion. The action verb is misspelled.",
    3663: "The strongest warning in this run. The user wants to negotiate, but TF-IDF returns steps for accepting the offer.",
    6473: "The customer wants to follow an existing claim. MiniLM routes to opening a claim. Both routes share the word ‘claim’.",
    23818: "A stray letter changes ‘health’. Neither model gives its winning class a score above 36%.",
    27937: "Both choose travel for a life insurance request. Agreement alone would let this through.",
    36858: "The specific request concerns rates. General pet insurance information could sound relevant yet miss the question."
}
counts = [0]*4
cases = []
dots = []
for j, i in enumerate(ids):
    truth = actual[j]
    pair = [model[j] for model in outputs]
    idx = int(pair[0]["intent"] != truth) + 2*int(pair[1]["intent"] != truth)
    counts[idx] += 1
    q = h(raw[i]["instruction"])
    label = ["Both right", "MiniLM only", "TF-IDF only", "Both wrong"][idx]
    dots.append(f'<a class="c{idx}" href="#case{i}" title="{i} · {label}" aria-label="Row {i}, {label}"></a>')
    features = analyze(raw[i]["instruction"])
    kept = ", ".join(h(t) for t in features if t in vec.vocabulary_)
    lost = ", ".join(h(t) for t in features if " " not in t and t not in vec.vocabulary_)
    cards = ""
    for name, r in zip(names, pair):
        mark = "hit" if r["intent"] == truth else "miss"
        cards += f"""<div><b>{name}</b> · {r['confidence']:.1%} score
        <div class="{mark}">{mark.upper()} · {h(r['intent'])}</div>
        <p class="reply">{h(r['response'])}</p></div>"""
    case = f"""<details class="case" id="case{i}" data-k="{idx}" data-a="{pair[0]['confidence']}" data-b="{pair[1]['confidence']}">
    <summary><small>#{i} · {label}</small> {q}</summary>
    <div class="inside"><b>Bitext intent · {truth}</b><p>{notes.get(i,'')}</p>
    <p>TF-IDF features present in the training vocabulary<br><code>{kept or 'None'}</code></p>
    <p>Missing single words after tokenization · <code>{lost or 'None'}</code></p>
    <div class="pair">{cards}</div>
    <details><summary>Original Bitext answer for comparison</summary><p class="reply">{h(raw[i]['response'])}</p></details></div></details>"""
    cases.append((idx == 0, i, case))
assert counts == [193, 4, 2, 1] and {i for ok,i,_ in cases if not ok} == set(notes)
per_class = []
for j, c in enumerate(classes):
    vals = [c.replace("_"," "), int(measures[0][3][j])]
    for m in measures:
        vals += [pct(m[k][j]) for k in range(3)]
    per_class.append(vals)
p = binomtest(counts[1], counts[1]+counts[2]).pvalue
values = {
    "overall": table(["Classifier", "Hits", "Accuracy", "Macro F1", "95% Wilson interval · accuracy"], overall),
    "classes": table(["Intent", "N", "TF precision", "TF recall", "TF F1", "Mini precision", "Mini recall", "Mini F1"], per_class),
    "dots": "".join(dots), "cases": "".join(case for _,_,case in sorted(cases)),
    "pvalue": f"{p:.4f}", "features": f"{len(vec.vocabulary_):,}",
}
html = Path("reports/validation_report.html").read_text()
for key, value in values.items():
    html = html.replace("@@"+key+"@@", value)
assert "@@" not in html
out = Path("data/reports/insurance-validation.html")
out.parent.mkdir(exist_ok=True, parents=True)
out.write_text(html)
print(out, counts, values["pvalue"], values["features"])
