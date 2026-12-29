"""Download immutable public inputs, verifying even cached copies."""
import hashlib
import subprocess
import sys
from pathlib import Path

HF = "https://huggingface.co/"
DATA = "datasets/bitext/Bitext-insurance-llm-chatbot-training-dataset/resolve/3ce42aaa134857c47c7ee6ad821be1d1fcf5a75b/"
MODEL = "Xenova/paraphrase-multilingual-MiniLM-L12-v2/resolve/2c4055b12046f11709e9df2c122e59ffbdc2f900/"


def fetch(name, path, expected):
    dest = Path("data") / name
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".part")
    target = dest if dest.exists() else tmp
    if target == tmp:
        subprocess.run(["curl", "-fsSL", "--retry", "3", HF + path, "-o", str(tmp)], check=True)
    if hashlib.sha256(target.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Digest mismatch: {target}")
    target.replace(dest)


if __name__ == "__main__":
    fetch("raw/bitext_insurance.csv", DATA + "bitext-insurance-llm-chatbot-training-dataset.csv",
          "bab50241ddc3c4680757d791a0e64b3613d3443367d56e6c19f3ecdd063e6130")
    if "--embeddings" in sys.argv:
        fetch("models/tokenizer.json", MODEL + "tokenizer.json",
              "b60b6b43406a48bf3638526314f3d232d97058bc93472ff2de930d43686fa441")
        fetch("models/model.onnx", MODEL + "onnx/model_quantized.onnx",
              "66fc00f5f29afcaff34092e1bdd20008ca3918265a82fb9695a551e510cc4ebc")
