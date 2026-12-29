"""Verify that the saved PEFT adapter matches the resumable training weights."""
def check_checkpoint(root, steps):
    import hashlib, json, math, torch
    from safetensors.torch import load_file
    from peft import PeftConfig
    from pathlib import Path
    root=Path(root)
    info=json.loads((root/"metrics.json").read_text())
    folder=root/f"adapter-{steps}"
    assert PeftConfig.from_pretrained(str(folder)).r==16
    path=folder/"adapter_model.safetensors"
    weights=load_file(str(path),device="cpu")
    state=torch.load(root/"resume.pt",map_location="cpu",weights_only=True)
    assert len(info["history"])==steps and info["history"]==state["history"]
    assert info["sha256"]==state["digest"] and root.name==state["digest"][:16]
    for i,r in enumerate(info["history"],1):
        assert r["step"]==i and all(math.isfinite(r[k]) and r[k]>0 for k in
                                   ("mean_loss","grad_norm","seconds","peak_gib"))
    expected={k.replace(".default.","."):v for k,v in state["weights"].items()}
    assert weights.keys()==expected.keys()
    assert all(torch.isfinite(v).all() and torch.equal(v,expected[k]) for k,v in weights.items())
    assert any("lora_B" in k and v.count_nonzero() for k,v in weights.items())
    print("Verified",steps,"updates,",len(weights),"adapter tensors, SHA256",hashlib.sha256(path.read_bytes()).hexdigest())
