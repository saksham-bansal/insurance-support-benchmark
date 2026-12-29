"""Create a validation-only notebook without answer keys or training targets."""
import csv
import json
from pathlib import Path
from insurance_eval.phase_b import build,digest


def validation_inputs():
    train,manifest=build()
    ids=json.loads(Path("results/dataset/held_out_row_ids.json").read_text())["val"]
    split=json.loads(Path("data/processed/row_splits.json").read_text())
    if len(set(ids))!=200 or sorted(ids)!=[i for i,s in enumerate(split) if s=="val"]:
        raise ValueError("Unexpected validation IDs")
    if set(ids).intersection(manifest["row_ids"]):
        raise ValueError("Training overlap")
    selected=set(ids)
    with open("data/raw/bitext_insurance.csv") as f:
        cases=[dict(id=i,question=r["instruction"]) for i,r in enumerate(csv.DictReader(f)) if i in selected]
    return dict(cases=cases,training=manifest["sha256"],prompt=train["prompt"],revision=train["revision"])


def notebook():
    data=validation_inputs()
    sources=["%pip -q install transformers==5.5.4 accelerate==1.13.0 peft==0.19.1 bitsandbytes==0.49.2",
             "from google.colab import drive\ndrive.mount('/content/drive')",
             Path("scripts/validate_phase_b.py").read_text(),
             "data = "+json.dumps(data,indent=1)+"\nassert hashlib.sha256(json.dumps(data,sort_keys=True).encode()).hexdigest()=="+repr(digest(data)),
             "root=Path('/content/drive/MyDrive/Insurance-Phase-B/native-v2')/data['training'][:16]\nprint(validate(data,root,step=39))"]
    cells=[dict(cell_type="markdown",id="intro",metadata={},source=[
        "# Phase B · Paired validation after 39 updates\n",
        "Run on a new T4 runtime after completing training. Loads a trusted adapter from Drive. "
        "The same 200 questions run twice with identical decoding and a shared 4-bit base. "
        "Saves validation-39.json in the checkpoint folder. Uses compute units."])]
    cells.extend(dict(cell_type="code",metadata={},execution_count=None,outputs=[],id=f"val-{i}",
                      source=s.splitlines(True)) for i,s in enumerate(sources))
    return dict(nbformat=4,nbformat_minor=5,metadata=dict(accelerator="GPU",
        colab=dict(gpuType="T4"),kernelspec=dict(name="python3",display_name="Python 3")),cells=cells)


if __name__=="__main__":
    Path("runs").mkdir(exist_ok=True)
    Path("runs/Insurance-Phase-B-Validation.ipynb").write_text(json.dumps(notebook(),indent=1))
