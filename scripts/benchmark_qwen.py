"""Standalone Colab benchmark with a pinned model and verified adapter."""
from time import perf_counter
from importlib.metadata import version
from transformers import StoppingCriteria, StoppingCriteriaList



import hashlib
import json
from pathlib import Path
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel
from contextlib import nullcontext


@torch.inference_mode()
def load_model(data,root,step=39):
    name="Qwen/Qwen3.5-4B"
    root=Path(root)
    directory=root/f"adapter-{step}"
    metrics=json.loads((root/"metrics.json").read_text())
    assert metrics["sha256"]==data["training"] and metrics["revision"]==data["revision"]
    assert metrics["history"][-1]["step"]>=step
    adapter_hash=hashlib.sha256((directory/"adapter_model.safetensors").read_bytes()).hexdigest()
    assert adapter_hash == data["adapter"] and metrics["dtype"] == "torch.float16"
    tok=AutoTokenizer.from_pretrained(name,revision=data["revision"],padding_side="left")
    dtype=getattr(torch,metrics["dtype"].split(".")[-1])
    quant=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=dtype)
    model=AutoModelForCausalLM.from_pretrained(name,revision=data["revision"],dtype=dtype,
        device_map={"":"cuda:0"},quantization_config=quant,attn_implementation="sdpa")
    model=PeftModel.from_pretrained(model,str(directory)).eval()
    eos=model.generation_config.eos_token_id
    stops=set(eos if isinstance(eos,list) else [eos])
    stops.add(tok.convert_tokens_to_ids("<|im_end|>"))
    return model,tok,stops


class FirstToken(StoppingCriteria):
    def __init__(self):
        self.at = None

    def __call__(self, input_ids, scores, **kwargs):
        if self.at is None:
            torch.cuda.synchronize()
            self.at = perf_counter()
        return torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)


def run_batch(model, tok, data, cases, stops):
    timer = FirstToken()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    texts = [tok.apply_chat_template([
        dict(role="system", content=data["prompt"]),
        dict(role="user", content=json.dumps({"question":c["question"]},ensure_ascii=False))],
        tokenize=False,add_generation_prompt=True,enable_thinking=False) for c in cases]
    enc = tok(texts,padding=True,add_special_tokens=False,return_tensors="pt").to("cuda")
    generated = model.generate(**enc, do_sample=False, max_new_tokens=320,
        eos_token_id=sorted(stops), pad_token_id=tok.pad_token_id,
        stopping_criteria=StoppingCriteriaList([timer]))
    ids = generated[:,enc.input_ids.shape[1]:].tolist()
    tok.batch_decode(ids,skip_special_tokens=True)
    torch.cuda.synchronize()
    elapsed = perf_counter()-start
    lengths = [next((i+1 for i,t in enumerate(row) if t in stops),len(row)) for row in ids]
    assert timer.at and 0 < timer.at-start <= elapsed
    return dict(ids=[r["id"] for r in cases], input_tokens=enc.attention_mask.sum(1).tolist(),
                output_tokens=lengths, truncated=sum(not stops.intersection(row) for row in ids),
                first_s=timer.at-start, elapsed_s=elapsed,
                peak_gib=torch.cuda.max_memory_allocated()/2**30)


@torch.inference_mode()
def benchmark(data, root):
    if not torch.cuda.is_available():
        raise RuntimeError("Select a GPU runtime")
    path = root/"serving-v1.json"
    digest = hashlib.sha256(json.dumps(data,sort_keys=True).encode()).hexdigest()
    hardware = torch.cuda.get_device_name()
    versions = {p:version(p) for p in ["torch","transformers","accelerate","peft","bitsandbytes"]}
    existing = json.loads(path.read_text()) if path.exists() else None
    if existing:
        assert existing["digest"] == digest and existing["gpu"] == hardware and existing["versions"] == versions
        if existing.get("complete"):
            print("Already complete",path)
            return
    t = perf_counter()
    model,tok,stops = load_model(data,root)
    torch.cuda.synchronize()
    log = existing or dict(digest=digest,gpu=hardware,versions=versions,
        cuda=torch.version.cuda,adapter=data["adapter"],revision=data["revision"],runs={},sessions=[])
    log["sessions"].append(dict(load_s=perf_counter()-t,warmup=[]))
    session = len(log["sessions"])-1
    def save():
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(log,indent=2))
        tmp.replace(path)
    for batch in (1,4):
        for arm in (("base","tuned") if batch==1 else ("tuned","base")):
            key = f"{arm}_{batch}"
            rows = log["runs"].setdefault(key,[])
            if len(rows)*batch == len(data["cases"]):
                continue
            with model.disable_adapter() if arm=="base" else nullcontext():
                warm = run_batch(model,tok,data,data["warmup"][:batch],stops)
                log["sessions"][session]["warmup"].append(dict(key=key,**warm))
                save()
                for i in range(len(rows)*batch,len(data["cases"]),batch):
                    row = run_batch(model,tok,data,data["cases"][i:i+batch],stops)
                    rows.append(dict(session=session,**row))
                    save()
                    print(key,i+batch,"of",len(data["cases"]),round(row["elapsed_s"],2),"s",flush=True)
    log["complete"] = True
    save()
    print("Saved",path)
