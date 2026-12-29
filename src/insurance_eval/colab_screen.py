"""Generate a standalone Colab notebook from verified development data."""
import hashlib
import json
from pathlib import Path

from insurance_eval.full_context import inputs

REVISIONS = {"0.8B":"2fc06364715b967f1860aea9cf38778875588b17",
             "2B":"15852e8c16360a2fea060d615a32b45270f8a8fc",
             "4B":"851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"}


def bundle(prompt, cases):
    rows = [{"id":c["id"],"question":c["question"]} for c in cases]
    if len(rows)!=100 or len({r["id"] for r in rows})!=100:
        raise ValueError("Expected exactly 100 unique development cases")
    data = dict(prompt=prompt, cases=rows, revisions=REVISIONS)
    return data, hashlib.sha256(json.dumps(data,sort_keys=True).encode()).hexdigest()


def build():
    data, digest = bundle(*inputs())
    cells = []
    def add(source, kind="code"):
        cell = dict(id=f"screen-{len(cells)}",cell_type=kind,metadata={},
                    source=source.strip().splitlines(True))
        if kind=="code":
            cell.update(outputs=[],execution_count=None)
        cells.append(cell)
    add("""# Insurance AI · Qwen3.5 size comparison
Choose a free GPU runtime and **Run all**. Three frozen models answer the same 100 development questions. No training, credentials, account access or paid API calls. The final cell downloads the answer file for local grading. Rerunning within this runtime resumes saved batches. A runtime reset clears local files.

The input cell contains only the workflow prompt, questions, row IDs and model revisions. The grader and answer key stay outside Colab.""","markdown")
    add("""%pip -q install transformers==5.5.4 accelerate==1.13.0""")
    add("data = "+repr(data)+"\ndigest = "+repr(digest))
    add('''
import torch, json, gc, hashlib, transformers, time
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForCausalLM
assert torch.cuda.is_available(), "Select Runtime → Change runtime type → GPU"
assert hashlib.sha256(json.dumps(data,sort_keys=True).encode()).hexdigest()==digest
path = Path("phase_a_qwen.json")
env = dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__, transformers=transformers.__version__)
print(env)
results = json.loads(path.read_text()) if path.exists() else dict(digest=digest, env=env, models={})
assert results["digest"]==digest and results["env"]==env
''')
    add('''
@torch.inference_mode()
def generate(size, revision):
    name = "Qwen/Qwen3.5-"+size
    rows = results["models"].setdefault(size, {})
    todo = [x for x in data["cases"] if str(x["id"]) not in rows]
    if not todo:
        return
    tok = AutoTokenizer.from_pretrained(name, revision=revision, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(name, revision=revision,
        dtype=torch.float16, device_map={"":"cuda:0"}, attn_implementation="sdpa").eval()
    for i in range(0,len(todo),4):
        batch = todo[i:i+4]
        texts = [tok.apply_chat_template([
            {"role":"system","content":data["prompt"]},
            {"role":"user","content":json.dumps({"question":x["question"]},ensure_ascii=False)}],
            tokenize=False,add_generation_prompt=True,enable_thinking=False) for x in batch]
        enc = tok(texts, padding=True, add_special_tokens=False, return_tensors="pt").to("cuda")
        out = model.generate(**enc, max_new_tokens=320, do_sample=False, pad_token_id=tok.pad_token_id)
        eos = model.generation_config.eos_token_id
        stops = set(eos if isinstance(eos,list) else [eos])
        for x, ids in zip(batch,out[:,enc.input_ids.shape[1]:].tolist()):
            rows[str(x["id"])] = dict(text=tok.decode(ids,skip_special_tokens=True),
                finish="stop" if stops.intersection(ids) else "length",model=name,revision=revision)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(results))
        tmp.replace(path)
        print(size,len(rows),"/100",flush=True)

for size, rev in data["revisions"].items():
    generate(size,rev)
    gc.collect()
    torch.cuda.empty_cache()
''')
    add('''
from google.colab import files
assert all(len(results["models"][s])==100 for s in data["revisions"])
files.download(str(path))
''')
    return dict(nbformat=4,nbformat_minor=5,metadata=dict(accelerator="GPU",
        kernelspec=dict(name="python3",display_name="Python 3")),cells=cells)


if __name__ == "__main__":
    Path("runs").mkdir(exist_ok=True)
    Path("runs/Insurance-Phase-A.ipynb").write_text(json.dumps(build(),indent=1))
