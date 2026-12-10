"""Step 10: assemble the RQ2 results into results/RQ2_results.md.

Reads results/rq2/eval_<system>_<model>_<set>.jsonl written by 08_rq2.py evaluate.
Pool results are reported as mean +- standard deviation over the five folds (the
fold means), test results once; F1 and judge for every system, faithfulness for the
RAG systems.
"""
import collections
import json
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "rq2"
SYSTEMS = [("base", "Base"), ("rag", "RAG"), ("ft", "Fine-tuned (LoRA)"), ("ftrag", "Fine-tuned + RAG")]
MODELS = [("Qwen_Qwen2.5-3B-Instruct", "Qwen2.5-3B-Instruct"), ("gpt-4.1-mini-2025-04-14", "GPT-4.1-mini")]
METRICS = ["F1", "judge", "faithfulness"]


def load(system, model, split):
    p = OUT / f"eval_{system}_{model}_{split}.jsonl"
    return [json.loads(l) for l in open(p, encoding="utf-8")] if p.exists() else None


def fold_stats(rows, m):
    by_fold = collections.defaultdict(list)
    for x in rows:
        if m in x:
            by_fold[x["fold"]].append(x[m])
    means = [statistics.mean(v) for _, v in sorted(by_fold.items())]
    if not means:
        return "–"
    sd = statistics.stdev(means) if len(means) > 1 else 0.0
    return f"{statistics.mean(means):.3f} ± {sd:.3f}"


def mean(rows, m):
    v = [x[m] for x in rows if m in x]
    return f"{statistics.mean(v):.3f}" if v else "–"


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    lines = ["# RQ2 results", "",
             "Pool: mean ± SD of the five fold means (each fine-tuned model is scored only on its own "
             "validation fold). Test: the held-out 118 questions, reported once (fine-tuned systems use "
             "the model trained on the whole pool). Judge: correct 1, partial 0.5, incorrect 0. "
             "Faithfulness: share of answer statements supported by the retrieved chunks (RAG systems only).", ""]
    for split, title in (("pool", "Pool (5-fold cross-validation)"), ("test", "Held-out test set")):
        lines += [f"## {title}", "", "| Model | System | n | F1 | Judge | Faithfulness |", "|---|---|---|---|---|---|"]
        for mtag, mname in MODELS:
            for s, sname in SYSTEMS:
                rows = load(s, mtag, split)
                if rows is None:
                    continue
                cells = [fold_stats(rows, m) if split == "pool" else mean(rows, m) for m in METRICS]
                lines.append(f"| {mname} | {sname} | {len(rows)} | " + " | ".join(cells) + " |")
        lines.append("")
    lines += ["## Judge score by question source (test set)", "",
              "| Model | System | Human | AI-generated | SDAIA |", "|---|---|---|---|---|"]
    for mtag, mname in MODELS:
        for s, sname in SYSTEMS:
            rows = load(s, mtag, "test")
            if rows is None:
                continue
            src = lambda x: "AI" if x["source"].startswith("ai") else x["source"]
            cell = lambda k: mean([x for x in rows if src(x) == k], "judge")
            lines.append(f"| {mname} | {sname} | {cell('human')} | {cell('AI')} | {cell('sdaia')} |")
    (ROOT / "results" / "RQ2_results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
