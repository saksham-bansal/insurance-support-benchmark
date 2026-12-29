"""Build the interactive calculator directly from checked-in aggregates."""
from pathlib import Path
import json

from insurance_eval.capacity import sensitivity
from insurance_eval.final_costs import estimate


def build():
    root = Path("results/serving")
    data = json.loads((root/"economics.json").read_text())
    if not data.get("gpu"):
        raise ValueError("Complete GPU results required")
    costs = sensitivity(data)
    (root/"sensitivity.json").write_text(json.dumps(costs,indent=2)+"\n")
    audit = json.loads(Path("results/final_test/audit.json").read_text())
    final = estimate(audit, data["gpu"])
    (root/"final_costs.json").write_text(json.dumps(final,indent=2)+"\n")
    data = dict(gpu=data["gpu"], plans=final["plans"])
    content = Path("reports/serving_template.html").read_text()
    assert content.count("__DATA__")==1
    out = content.replace("__DATA__",json.dumps(data,allow_nan=False).replace("</", "<\\/"))
    Path("reports/serving.html").write_text(out)


if __name__=="__main__":
    build()
