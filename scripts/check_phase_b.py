"""No model weights downloaded. Exercise tokenization, loss, LoRA updates and reload."""
from train_phase_b import *
from check_checkpoint import check_checkpoint
from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig
from peft import PeftModel
import tempfile


def check():
    set_seed(117)
    data=json.loads(Path("runs/phase_b_train.json").read_text())
    tok=AutoTokenizer.from_pretrained(NAME,revision=data["revision"])
    pairs=[encode(tok,data["prompt"],r) for r in data["examples"]]
    assert all(tok.decode(b[:-1])==r["target"] for (a,b),r in zip(pairs,data["examples"],strict=True))
    cfg=Qwen3_5TextConfig(vocab_size=128,hidden_size=32,intermediate_size=64,num_hidden_layers=2,
        num_attention_heads=2,num_key_value_heads=1,head_dim=16,linear_key_head_dim=16,
        linear_value_head_dim=16,linear_num_key_heads=2,linear_num_value_heads=2,
        layer_types=["linear_attention","full_attention"],pad_token_id=0,eos_token_id=1)
    model=adapter(Qwen3_5ForCausalLM(cfg))
    p=([2,3,4,5],[6,7,8,1])
    params=[w for w in model.parameters() if w.requires_grad]
    opt=torch.optim.AdamW(params,lr=1e-4)
    first=answer_loss(model,p,"cpu")
    direct=model(input_ids=torch.tensor([[2,3,4,5,6,7,8,1]]),
                 labels=torch.tensor([[-100,-100,-100,-100,6,7,8,1]]),use_cache=False).loss
    torch.testing.assert_close(first,direct)
    first.backward()
    opt.step()
    model.eval()
    second=answer_loss(model,p,"cpu")
    assert torch.isfinite(second) and first.item()!=second.item()
    with tempfile.TemporaryDirectory() as d:
        root=Path(d)/"0123456789abcdef"
        saved=root/"adapter-1"
        model.save_pretrained(saved)
        info=dict(sha256=root.name,history=[dict(step=1,mean_loss=first.item(),grad_norm=1,seconds=1,peak_gib=1)])
        (root/"metrics.json").write_text(json.dumps(info))
        torch.save(dict(digest=root.name,history=info["history"],
                        weights={n:p.detach() for n,p in model.named_parameters() if p.requires_grad}),root/"resume.pt")
        check_checkpoint(root,1)
        base=model.unload()
        loaded=PeftModel.from_pretrained(base,saved).eval()
        torch.testing.assert_close(second,answer_loss(loaded,p,"cpu"))
    print("tiny CPU adapter update, masking and reload passed")
    print("examples",len(pairs),"max length",max(len(a)+len(b) for a,b in pairs),
          "max answer",max(len(b) for a,b in pairs))
if __name__=="__main__":
    check()
