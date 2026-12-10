"""Time bge-reranker-v2-m3 on real (question, chunk) pairs, in full precision (fp32)
and with int8 dynamic quantization of its linear layers, and compare the scores.

Unique pairs to score (union of the 7 retrievers' top-20 lists, measured earlier):
  fixed 28,031 / semantic 29,991 / adaptive 28,236 (pool only: 22,376 / 23,971 / 22,579)
"""
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import CrossEncoder

ROOT = Path(__file__).resolve().parent
sys.stdout.reconfigure(encoding="utf-8")
PAIRS = {"all": 28031 + 29991 + 28236, "pool": 22376 + 23971 + 22579}

qs = [q["query"] for q in json.loads((ROOT / "data/questions.json").read_text(encoding="utf-8"))]
chunks = [c["text"] for c in json.loads((ROOT / "data/chunks_adaptive.json").read_text(encoding="utf-8"))]
random.seed(0)
sample = [(random.choice(qs), random.choice(chunks)) for _ in range(48)]

model = CrossEncoder("BAAI/bge-reranker-v2-m3", device="cpu", max_length=512)
model.predict(sample[:4], batch_size=4)                       # warm-up
t = time.time(); s32 = model.predict(sample, batch_size=8); fp32 = (time.time() - t) / len(sample)
print(f"fp32: {fp32:.2f} s/pair", flush=True)
model.model = torch.quantization.quantize_dynamic(model.model, {torch.nn.Linear}, dtype=torch.qint8)
model.predict(sample[:4], batch_size=4)
t = time.time(); s8 = model.predict(sample, batch_size=8); int8 = (time.time() - t) / len(sample)
print(f"int8: {int8:.2f} s/pair", flush=True)
rho = np.corrcoef(np.argsort(np.argsort(s32)), np.argsort(np.argsort(s8)))[0, 1]
print(f"rank correlation fp32 vs int8: {rho:.3f}")
for k, n in PAIRS.items():
    print(f"{k:4s} {n} pairs: fp32 {n*fp32/3600:.1f} h, int8 {n*int8/3600:.1f} h")
