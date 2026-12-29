"""Paired final inference on Drive. Never embed gold labels or references."""
import json
from pathlib import Path
from insurance_eval.phase_b import digest
from insurance_eval.phase_b_validation import notebook, validation_inputs
from insurance_eval.run_final_test import verify_and_load


def inputs():
    _, prompt, _, cases = verify_and_load()
    data = validation_inputs()
    if prompt != data["prompt"] or len({c["id"] for c in cases}) != 780:
        raise ValueError("Unexpected prompt or IDs")
    data["cases"] = [dict(id=c["id"], question=c["question"]) for c in cases]
    data["adapter"] = json.loads(Path("results/validation/phase_b.json").read_text())["adapter"]
    return data


def make():
    data = inputs()
    nb = notebook()
    cells = nb["cells"]
    cells[0]["source"] = ["# Final benchmark · Qwen3.5 4B\n",
        "Run all on T4. Authorize Drive to load the verified step 39 adapter. ",
        "780 questions × two models, no training or API calls. ",
        "Resumes from final-qwen-39.json after every four pairs. Wait for Paired 780."]
    cells[4]["source"] = ["data = "+json.dumps(data, ensure_ascii=True, indent=1)+"\n",
        "assert hashlib.sha256(json.dumps(data,sort_keys=True).encode()).hexdigest()=="+repr(digest(data))]
    return nb


if __name__ == "__main__":
    Path("runs/Insurance-Final-Qwen.ipynb").write_text(json.dumps(make(), indent=1))
