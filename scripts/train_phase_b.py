"""Shared training loop for the Colab notebook and a tiny CPU integration test."""
import hashlib
import json
import math
from pathlib import Path
import random
import time

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoTokenizer, AutoModelForCausalLM, set_seed

NAME = "Qwen/Qwen3.5-4B"
MODULES = ["q_proj","k_proj","v_proj","o_proj","in_proj_qkv","out_proj"]
MAX_LENGTH = 2048
ACCUMULATION = 16


def encode(tok, prompt, example):
    messages = [{"role":"system","content":prompt},
                {"role":"user","content":json.dumps({"question":example["question"]},ensure_ascii=False)}]
    prefix = tok.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,enable_thinking=False)
    before = tok.encode(prefix,add_special_tokens=False)
    after = tok.encode(example["target"],add_special_tokens=False)
    end = tok.convert_tokens_to_ids("<|im_end|>")
    assert tok.convert_ids_to_tokens(end)=="<|im_end|>"
    after.append(end)
    if len(before)+len(after)>MAX_LENGTH or len(after)>320:
        raise ValueError(f"Refusing to truncate row {example['id']}")
    return before,after


def adapter(model):
    config = LoraConfig(task_type="CAUSAL_LM",r=16,lora_alpha=32,lora_dropout=0.0,
                        bias="none", target_modules=MODULES)
    model = get_peft_model(model,config)
    names=[n for n,p in model.named_parameters() if p.requires_grad]
    assert names and all("lora_" in n for n in names)
    assert all(any("."+m+"." in n for n in names) for m in MODULES)
    return model


def answer_loss(model, pair, device):
    before,after = pair
    # The last prefix token predicts the first answer token. The final
    # response token predicts the end-of-turn marker. No prefix labels.
    x=torch.tensor([before+after[:-1]],device=device)
    y=torch.tensor(after,device=device)
    logits=model(input_ids=x,use_cache=False,logits_to_keep=len(after)).logits[0]
    assert logits.shape[0]==len(after)
    return torch.nn.functional.cross_entropy(logits.float(),y)


def run(data, root, steps=2):
    from transformers import BitsAndBytesConfig
    from peft import prepare_model_for_kbit_training
    if not torch.cuda.is_available():
        raise RuntimeError("Select a GPU in Colab")
    set_seed(data["seed"])
    digest=hashlib.sha256(json.dumps(data,sort_keys=True).encode()).hexdigest()
    root=Path(root)/"native-v2"/digest[:16]
    root.mkdir(exist_ok=True,parents=True)
    tok=AutoTokenizer.from_pretrained(NAME,revision=data["revision"])
    pairs=[encode(tok,data["prompt"],r) for r in data["examples"]]
    assert len(pairs)==624 and 1<=steps<=len(pairs)//ACCUMULATION
    print("Longest example",max(len(a)+len(b) for a,b in pairs))
    device="cuda:0"
    dtype=torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
    quant=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=dtype)
    base=AutoModelForCausalLM.from_pretrained(NAME,revision=data["revision"],dtype=dtype,
        device_map={"":device},quantization_config=quant,attn_implementation="sdpa")
    base.config.use_cache=False
    base=prepare_model_for_kbit_training(base,gradient_checkpointing_kwargs={"use_reentrant":False})
    model=adapter(base)
    model.train()
    model.print_trainable_parameters()
    params=[p for p in model.parameters() if p.requires_grad]
    optim=torch.optim.AdamW(params,lr=1e-4,weight_decay=0.0)
    scaler=torch.amp.GradScaler("cuda",enabled=dtype==torch.float16,init_scale=128)
    state=root/"resume.pt"
    history=[]
    if state.exists():
        ck=torch.load(state,map_location="cpu",weights_only=True)
        if ck["digest"]!=digest or ck["dtype"]!=str(dtype):
            raise ValueError("Different training data or precision")
        with torch.no_grad():
            for n,p in model.named_parameters():
                if p.requires_grad:
                    p.copy_(ck["weights"][n])
        optim.load_state_dict(ck["optim"])
        scaler.load_state_dict(ck["scaler"])
        history=ck["history"]
        torch.set_rng_state(ck["cpu_rng"])
        torch.cuda.set_rng_state(ck["cuda_rng"])
        del ck
    for step in range(len(history),steps):
        start=time.monotonic()
        optim.zero_grad(set_to_none=True)
        losses=[]
        for pair in pairs[step*ACCUMULATION:(step+1)*ACCUMULATION]:
            with torch.autocast("cuda",dtype=dtype):
                loss=answer_loss(model,pair,device)
            if not torch.isfinite(loss):
                raise ValueError("Non-finite loss")
            scaler.scale(loss/ACCUMULATION).backward()
            losses.append(loss.item())
        scaler.unscale_(optim)
        norm=torch.nn.utils.clip_grad_norm_(params,1.0,error_if_nonfinite=True)
        if not norm.item()>0:
            raise RuntimeError("No adapter gradient")
        scaler.step(optim)
        scaler.update()
        torch.cuda.synchronize()
        record=dict(step=step+1,mean_loss=sum(losses)/len(losses),grad_norm=norm.item(),
                    seconds=time.monotonic()-start,peak_gib=torch.cuda.max_memory_allocated()/2**30)
        history.append(record)
        print(record,flush=True)
        if step==0 or (step+1)%5==0 or step+1==steps:
            tmp=root/"resume.tmp"
            torch.save(dict(digest=digest,dtype=str(dtype),weights={n:p.detach().cpu() for n,p in model.named_parameters()
                if p.requires_grad},optim=optim.state_dict(),scaler=scaler.state_dict(),history=history,
                cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state()),tmp)
            tmp.replace(state)
            out=root/f"adapter-{step+1}"
            model.save_pretrained(out,safe_serialization=True)
            (root/"metrics.json").write_text(json.dumps(dict(history=history,sha256=digest,
                revision=data["revision"],gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),
                dtype=str(dtype),batch=ACCUMULATION),indent=2))
    return root
