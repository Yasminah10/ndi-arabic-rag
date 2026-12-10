"""Step 7: assemble the RQ1 results (stage 1 + stage 2) into results/RQ1_results.md.

Selection follows the thesis: best configuration on the 460 pool questions by
Recall@5, MRR@10 breaking ties; only that configuration is reported on the test set.
"""
import collections
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
METRICS = ["R@1", "R@3", "R@5", "R@10", "MRR@10", "IoU@5", "WP@5"]
NAMES = {"bm25": "BM25", "dense-e5": "Dense E5", "dense-mpnet": "Dense MPNet",
         "dense-bgem3": "Dense BGE-M3", "hybrid-e5": "Hybrid E5", "hybrid-mpnet": "Hybrid MPNet",
         "hybrid-bgem3": "Hybrid BGE-M3"}


def load(name):
    p = RES / name
    return list(csv.DictReader(open(p, encoding="utf-8"))) if p.exists() else []


def key(row):
    return (row["chunking"], row["retriever"], row["reranker"])


def label(k):
    return f"{k[0]} / {NAMES[k[1]]} / {'bge reranker' if k[2] == 'bge' else 'no reranker'}"


def table(rows):
    out = ["| Chunking | Retriever | Reranker | " + " | ".join(METRICS) + " |",
           "|" + "---|" * (3 + len(METRICS))]
    for r in rows:
        out.append(f"| {r['chunking']} | {NAMES[r['retriever']]} | {r['reranker']} | "
                   + " | ".join(f"{float(r[m]):.3f}" for m in METRICS) + " |")
    return out


def per_source(files, config, split):
    agg = collections.defaultdict(list)
    for f in files:
        p = RES / f
        if not p.exists():
            continue
        for line in open(p, encoding="utf-8"):
            x = json.loads(line)
            if (x["chunking"], x["retriever"], x["reranker"]) == config and x["split"] == split:
                src = "AI-generated" if x["source"].startswith("ai") else {"human": "Human", "sdaia": "SDAIA"}[x["source"]]
                agg[src].append(x)
    return {s: (len(v), sum(x["R@5"] for x in v) / len(v), sum(x["MRR@10"] for x in v) / len(v))
            for s, v in agg.items()}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    rows = load("rq1_summary.csv") + load("rq1_rerank_summary.csv")
    pool = [r for r in rows if r["split"] == "train_pool"]
    pool.sort(key=lambda r: (-float(r["R@5"]), -float(r["MRR@10"])))
    best = key(pool[0])
    test = next(r for r in rows if r["split"] == "test" and key(r) == best)

    lines = ["# RQ1 results", "",
             f"Pool: {pool[0]['n']} questions; test: {test['n']} questions (General questions excluded).",
             "Selection rule: highest pool Recall@5, MRR@10 breaks ties.", "",
             f"**Selected configuration:** {label(best)}", "",
             "## All configurations on the pool (sorted by Recall@5)", ""]
    lines += table(pool)

    lines += ["", "## Selected configuration on the held-out test set (reported once)", ""]
    lines += table([test])

    stage2 = [r for r in pool if r["reranker"] == "bge"]
    if stage2:
        lines += ["", "## Effect of the reranker (pool)", "",
                  "| Configuration | R@5 without | R@5 with | MRR@10 without | MRR@10 with | WP@5 without | WP@5 with |",
                  "|---|---|---|---|---|---|---|"]
        for r in stage2:
            base = next(x for x in pool if (x["chunking"], x["retriever"]) == (r["chunking"], r["retriever"])
                        and x["reranker"] == "none")
            lines.append(f"| {r['chunking']} / {NAMES[r['retriever']]} | {float(base['R@5']):.3f} | {float(r['R@5']):.3f} | "
                         f"{float(base['MRR@10']):.3f} | {float(r['MRR@10']):.3f} | "
                         f"{float(base['WP@5']):.3f} | {float(r['WP@5']):.3f} |")

    lines += ["", "## Selected configuration by question source", "",
              "| Split | Source | n | R@5 | MRR@10 |", "|---|---|---|---|---|"]
    files = ["rq1_per_question.jsonl", "rq1_rerank_per_question.jsonl"]
    for split in ("train_pool", "test"):
        for s, (n, r5, mrr) in sorted(per_source(files, best, split).items()):
            lines.append(f"| {split} | {s} | {n} | {r5:.3f} | {mrr:.3f} |")

    best_by = {}
    for r in pool:
        for dim, val in (("chunking", r["chunking"]), ("retriever", NAMES[r["retriever"]])):
            best_by.setdefault((dim, val), float(r["R@5"]))
    lines += ["", "## Best pool Recall@5 per factor level", "", "| Factor | Level | Best R@5 |", "|---|---|---|"]
    for (dim, val), v in sorted(best_by.items(), key=lambda x: (x[0][0], -x[1])):
        lines.append(f"| {dim} | {val} | {v:.3f} |")

    (RES / "RQ1_results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
