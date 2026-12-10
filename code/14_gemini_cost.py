"""Running cost of the Gemini judge from results/rq2/logs/gemini_usage.jsonl.
Prices (USD per 1M tokens, Gemini 3.8 Flash, paid tier, through 31 Dec 2026): input 0.75, output incl. thinking 3.75.
Run: python 14_gemini_cost.py
"""
import json
from pathlib import Path

LOG = Path(__file__).resolve().parent / "results" / "rq2" / "logs" / "gemini_usage.jsonl"
rows = [json.loads(l) for l in open(LOG, encoding="utf-8")] if LOG.exists() else []
tin = sum(r["in"] for r in rows)
tout = sum(r["out"] + r["think"] for r in rows)
cost = tin / 1e6 * 0.75 + tout / 1e6 * 3.75
print(f"calls {len(rows)} | input {tin / 1e6:.2f}M | output+thinking {tout / 1e6:.2f}M | cost ${cost:.2f}")
