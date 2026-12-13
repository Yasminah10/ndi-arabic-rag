"""Compare prompt variants of a RAG system against the default prompt, under both judges, with paired bootstrap CIs.
Run: python 23_template_compare.py --set pool [--model gpt-4.1-mini-2025-04-14] [--variants rag-tpl2 rag-lab rag-tpl]
"""
import argparse
import collections
import json
import random
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
RQ2 = Path(__file__).resolve().parent / "results" / "rq2"
JUDGES = {"Gemini": "gemini-3.8-flash-v2", "GPT-4.1": "gpt-4.1-2025-04-14-v2"}


def load(system, model, split, judge):
    f = RQ2 / f"eval_{system}_{model}_{split}_{JUDGES[judge]}.jsonl"
    return {r["qid"]: r for r in map(json.loads, open(f, encoding="utf-8"))} if f.exists() else None


def boot(a, b, B=10000, seed=0):
    qs = [q for q in a if q in b]
    d = [a[q]["judge"] - b[q]["judge"] for q in qs]
    rng = random.Random(seed)
    n = len(d)
    ms = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(B))
    return sum(d) / n, ms[int(0.025 * B)], ms[int(0.975 * B)], n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="pool")
    ap.add_argument("--model", default="gpt-4.1-mini-2025-04-14")
    ap.add_argument("--variants", nargs="+", default=["rag-tpl2", "rag-lab", "rag-tpl"])
    ap.add_argument("--source", default=None, help="only questions of this source, e.g. human")
    a = ap.parse_args()
    keep = None
    if a.source:
        qs = json.loads((RQ2.parent.parent / "data" / "questions.json").read_text(encoding="utf-8"))
        keep = {q["id"] for q in qs if q["source"] == a.source}
    splits = ["pool", "test"] if a.set == "all" else [a.set]
    for judge in JUDGES:
        base = {}
        for sp in splits:
            base.update(load("rag", a.model, sp, judge) or {})
        if keep is not None:
            base = {q: r for q, r in base.items() if q in keep}
        c = collections.Counter(r["label"] for r in base.values())
        print(f"\n[{judge}] {a.model} {a.set}: default RAG score {sum(r['judge'] for r in base.values()) / len(base):.3f}"
              f"  correct {c['correct']} partial {c['partial']} incorrect {c['incorrect']}")
        for v in a.variants:
            d = {}
            for sp in splits:
                x = load(v, a.model, sp, judge)
                if x is None:
                    d = None
                    break
                d.update(x)
            if not d:
                print(f"  {v}: not available")
                continue
            m, lo, hi, n = boot(d, base)
            c = collections.Counter(r["label"] for q, r in d.items() if q in base)
            score = sum(r["judge"] for q, r in d.items() if q in base) / n
            print(f"  {v:10s} score {score:.3f}  diff {m:+.3f} [{lo:+.3f}, {hi:+.3f}]  n={n}  "
                  f"correct {c['correct']} partial {c['partial']} incorrect {c['incorrect']}")


if __name__ == "__main__":
    main()
