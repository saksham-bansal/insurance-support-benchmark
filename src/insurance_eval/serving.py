"""Generate a resumable performance-only notebook with no reference answers."""
import json
import random
from pathlib import Path
from insurance_eval.phase_b_validation import notebook, validation_inputs
from insurance_eval.phase_b import digest


def workload():
    data = validation_inputs()
    chosen = random.Random(117).sample(data["cases"], 24)
    data.update(cases=chosen[:20], warmup=chosen[20:],
                adapter=json.loads(Path("results/validation/phase_b.json").read_text())["adapter"])
    return data


def make():
    data = workload()
    nb = notebook()
    cells = nb["cells"]
    cells[0]["source"] = ["# Serving benchmark · Qwen3.5 4B\n",
        "T4 GPU, Drive mount. Compares the original and step 39 adapter at batch sizes 1 and 4. ",
        "Saves timings after each batch to serving-v1.json. No training or final test questions."]
    cells[3]["source"] = Path("scripts/benchmark_qwen.py").read_text().splitlines(True)
    cells[4]["source"] = ["data = "+json.dumps(data,indent=1)+"\n",
                          "assert hashlib.sha256(json.dumps(data,sort_keys=True).encode()).hexdigest()=="+repr(digest(data))]
    cells[5]["source"] = [cells[5]["source"][0], "benchmark(data,root)"]
    return nb


if __name__ == "__main__":
    Path("runs/Insurance-Serving.ipynb").write_text(json.dumps(make(),indent=1))
