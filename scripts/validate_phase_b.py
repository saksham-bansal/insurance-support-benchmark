"""Matched validation in one process, toggling only the saved adapter."""
import hashlib
import json
from pathlib import Path
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel
from contextlib import nullcontext


@torch.inference_mode()
def validate(data,root,step=39):
    name="Qwen/Qwen3.5-4B"
    root=Path(root)
    directory=root/f"adapter-{step}"
    metrics=json.loads((root/"metrics.json").read_text())
    assert metrics["sha256"]==data["training"] and metrics["revision"]==data["revision"]
    assert metrics["history"][-1]["step"]>=step
    adapter_hash=hashlib.sha256((directory/"adapter_model.safetensors").read_bytes()).hexdigest()
    digest=hashlib.sha256(json.dumps(data,sort_keys=True).encode()).hexdigest()
    if "adapter" in data:
        if adapter_hash != data["adapter"] or metrics["dtype"] != "torch.float16":
            raise ValueError("Final checkpoint or precision mismatch")
        path=root/f"final-qwen-{step}.json"
    else:
        path=root/f"validation-{step}.json"
    result=json.loads(path.read_text()) if path.exists() else dict(
        inputs=digest,adapter=adapter_hash,base={},tuned={})
    assert result["inputs"]==digest and result["adapter"]==adapter_hash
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
    for i in range(0,len(data["cases"]),4):
        cases=data["cases"][i:i+4]
        keys=[str(c["id"]) for c in cases]
        if all(k in result["base"] and k in result["tuned"] for k in keys):
            continue
        texts=[tok.apply_chat_template([dict(role="system",content=data["prompt"]),
               dict(role="user",content=json.dumps({"question":c["question"]},ensure_ascii=False))],
               tokenize=False,add_generation_prompt=True,enable_thinking=False) for c in cases]
        enc=tok(texts,padding=True,add_special_tokens=False,return_tensors="pt").to("cuda")
        for arm in ("base","tuned"):
            with model.disable_adapter() if arm=="base" else nullcontext():
                out=model.generate(**enc,do_sample=False,max_new_tokens=320,
                    eos_token_id=sorted(stops),pad_token_id=tok.pad_token_id)
            for key,ids in zip(keys,out[:,enc.input_ids.shape[1]:].tolist(),strict=True):
                result[arm][key]=dict(text=tok.decode(ids,skip_special_tokens=True),
                    finish="stop" if stops.intersection(ids) else "length")
        tmp=path.with_suffix(".tmp")
        tmp.write_text(json.dumps(result))
        tmp.replace(path)
        print("Paired",len(result["base"]),flush=True)
    assert set(result["base"])==set(result["tuned"])=={str(r["id"]) for r in data["cases"]}
    return path
