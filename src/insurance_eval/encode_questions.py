"""Frozen multilingual MiniLM, masked mean pooling and L2 normalization."""
import csv
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer


def load_encoder():
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = 3
    session = ort.InferenceSession("data/models/model.onnx", opt, providers=["CPUExecutionProvider"])
    tokenizer = Tokenizer.from_file("data/models/tokenizer.json")
    tokenizer.enable_padding(pad_id=tokenizer.token_to_id("<pad>"))
    tokenizer.enable_truncation(max_length=128)
    return session, tokenizer


def encode(texts, encoder=None):
    session, tokenizer = encoder if encoder is not None else load_encoder()
    out = []
    for start in range(0, len(texts), 32):
        batch = tokenizer.encode_batch(texts[start:start+32])
        ids = np.array([b.ids for b in batch], dtype=np.int64)
        mask = np.array([b.attention_mask for b in batch], dtype=np.int64)
        inputs = dict(input_ids=ids, attention_mask=mask, token_type_ids=np.zeros_like(ids))
        hidden = session.run(None, {i.name: inputs[i.name] for i in session.get_inputs()})[0]
        pooled = (hidden * mask[:, :, None]).sum(1) / mask.sum(1)[:, None]
        out.append(pooled / np.linalg.norm(pooled, axis=1, keepdims=True))
    return np.vstack(out).astype("float32")


if __name__ == "__main__":
    with open("data/raw/bitext_insurance.csv") as f:
        vectors = encode([r["instruction"] for r in csv.DictReader(f)])
    assert vectors.shape == (39000, 384) and np.isfinite(vectors).all()
    Path("data/processed").mkdir(parents=True, exist_ok=True)
    np.save("data/processed/temp.npy", vectors)
    Path("data/processed/temp.npy").replace("data/processed/question_embeddings.npy")
