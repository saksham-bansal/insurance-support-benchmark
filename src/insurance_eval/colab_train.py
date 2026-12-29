"""Bundle only train IDs and trainer code. No secrets, development or test cases."""
import json
from pathlib import Path

from insurance_eval.phase_b import build


def notebook(data, audit):
    cells=[]
    def add(text, kind="code"):
        c=dict(cell_type=kind,id=f"phase-b-{len(cells)}",metadata={},source=text.strip().splitlines(True))
        if kind=="code":
            c.update(outputs=[],execution_count=None)
        cells.append(c)
    add("""# Insurance AI · Phase B · Qwen3.5 4B
Run on a T4 or larger GPU. The default pilot trains for two optimizer steps on 32 training questions. To continue the same experiment after inspecting the pilot, change STEPS to 39 and rerun the final cell. This consumes Colab compute units. No external grading calls.

The Google Drive mount requires authorization. It keeps private checkpoints under MyDrive/Insurance-Phase-B/native-v2. This starts a fresh run separate from the original BF16 pilot. Use only your own checkpoints. Close the runtime when finished. Training data includes profanity. Bitext insurance support dataset, CDLA Sharing 1.0. Targets are authored from the frozen workflow catalog.""","markdown")
    add("%pip -q install transformers==5.5.4 accelerate==1.13.0 peft==0.19.1 bitsandbytes==0.49.2")
    add("""from google.colab import drive
drive.mount('/content/drive')""")
    add(Path("scripts/train_phase_b.py").read_text())
    # Use one physical line per example so the Colab editor remains responsive.
    add("data = "+json.dumps(data,indent=1)+"\nassert hashlib.sha256(json.dumps(data,sort_keys=True).encode()).hexdigest()=="+repr(audit["sha256"]))
    add("""STEPS = 2
assert Path('/content/drive/MyDrive').is_dir()
root = run(data, '/content/drive/MyDrive/Insurance-Phase-B', steps=STEPS)
print('Saved at', root)
print((root/'metrics.json').read_text())""")
    add(Path("scripts/check_checkpoint.py").read_text()+"\ncheck_checkpoint(root, STEPS)")
    return dict(nbformat=4,nbformat_minor=5,metadata={"accelerator":"GPU",
        "colab":{"gpuType":"T4"},"kernelspec":{"name":"python3","display_name":"Python 3"}},cells=cells)


if __name__=="__main__":
    Path("runs").mkdir(exist_ok=True)
    Path("runs/Insurance-Phase-B.ipynb").write_text(json.dumps(notebook(*build()),indent=1))
