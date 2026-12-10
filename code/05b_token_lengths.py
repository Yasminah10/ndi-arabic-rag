"""How many tokens do the chunks have under each embedding model's tokenizer,
and what share of each chunk does each model actually read (its max length)?"""
import json
import sys
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent
MODELS = {
    "e5 (512)": ("intfloat/multilingual-e5-large", 512),
    "mpnet (128)": ("sentence-transformers/paraphrase-multilingual-mpnet-base-v2", 128),
    "bgem3 (8192)": ("BAAI/bge-m3", 8192),
    "reranker (512)": ("BAAI/bge-reranker-v2-m3", 512),
}

sys.stdout.reconfigure(encoding="utf-8")
for chunking in ("fixed", "semantic", "adaptive"):
    path = ROOT / "data" / f"chunks_{chunking}.json"
    if not path.exists():
        continue
    texts = [c["text"] for c in json.loads(path.read_text(encoding="utf-8"))]
    words = np.array([len(t.split()) for t in texts])
    print(f"\n{chunking}: {len(texts)} chunks, words median {np.median(words):.0f}, max {words.max()}")
    for name, (mid, limit) in MODELS.items():
        tok = AutoTokenizer.from_pretrained(mid)
        n = np.array([len(tok(t)["input_ids"]) for t in texts])
        read = np.minimum(n, limit) / n
        print(f"  {name:15s} tokens median {np.median(n):.0f}, p90 {np.percentile(n, 90):.0f}, "
              f"max {n.max()} | truncated chunks {np.mean(n > limit):.0%} | "
              f"mean share of chunk read {read.mean():.0%}")
