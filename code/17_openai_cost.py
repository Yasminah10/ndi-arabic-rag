"""Running cost of the OpenAI judge (GPT-4.1) from results/rq2/logs/openai_usage.jsonl.
Prices (USD per 1M tokens, gpt-4.1-2025-04-14, standard tier): input 2.00, output 8.00. Check the current
price list before relying on this. Run: python 17_openai_cost.py
"""
import json
from pathlib import Path

LOG = Path(__file__).resolve().parent / "results" / "rq2" / "logs" / "openai_usage.jsonl"
PRICE = {"gpt-4.1-2025-04-14": (2.00, 8.00)}
rows = [json.loads(l) for l in open(LOG, encoding="utf-8")] if LOG.exists() else []
cost = 0.0
for r in rows:
    pin, pout = PRICE.get(r["model"], (2.00, 8.00))
    cost += r["in"] / 1e6 * pin + r["out"] / 1e6 * pout
tin = sum(r["in"] for r in rows)
tout = sum(r["out"] for r in rows)
print(f"calls {len(rows)} | input {tin / 1e6:.2f}M | output {tout / 1e6:.2f}M | cost ${cost:.2f}")
