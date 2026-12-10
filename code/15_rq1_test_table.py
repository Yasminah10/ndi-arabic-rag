"""RQ1 on the held-out test set for all 31 configurations (supervisor's comment 1), as LaTeX rows grouped by chunking.
Selection stays on the pool; these scores are reported only. Sources: results/rq1_summary.csv (21 flat configurations),
results/rq1_rerank_summary.csv (3 reranked), results/rq1_hierarchical_test.csv (7 hierarchical, P=3).
Run: python 15_rq1_test_table.py -> results/rq1_test_table.tex
"""
import csv
from pathlib import Path

R = Path(__file__).resolve().parent / "results"
COLS = ["R@1", "R@3", "R@5", "R@10", "MRR@10", "IoU@5", "WP@5"]
RET = {"bm25": "BM25", "dense-e5": "Dense E5", "dense-mpnet": "Dense MPNet", "dense-bgem3": "Dense BGE-M3",
       "hybrid-e5": "Hybrid E5", "hybrid-mpnet": "Hybrid MPNet", "hybrid-bgem3": "Hybrid BGE-M3"}
ORDER = list(RET)

rows = []
for f in ("rq1_summary.csv", "rq1_rerank_summary.csv"):
    for r in csv.DictReader(open(R / f, encoding="utf-8")):
        if r["split"] == "test":
            rows.append({"chunking": r["chunking"], "retriever": r["retriever"], "reranker": r["reranker"],
                         **{c: float(r[c]) for c in COLS}})
for r in csv.DictReader(open(R / "rq1_hierarchical_test.csv", encoding="utf-8")):
    rows.append({"chunking": "hierarchical", "retriever": r["retriever"], "reranker": "none",
                 **{c: float(r[c]) for c in COLS}})
assert len(rows) == 31, len(rows)

best = {c: max(r[c] for r in rows) for c in COLS}
chunk_order = ["fixed", "semantic", "adaptive", "hierarchical"]
rows.sort(key=lambda r: (chunk_order.index(r["chunking"]), r["reranker"] != "none", ORDER.index(r["retriever"])))
out, prev = [], None
for r in rows:
    if prev and r["chunking"] != prev:
        out.append(r"\midrule")
    prev = r["chunking"]
    vals = [(r"\textbf{%.3f}" if abs(r[c] - best[c]) < 1e-9 else "%.3f") % r[c] for c in COLS]
    out.append(" & ".join([r["chunking"].capitalize(), RET[r["retriever"]], r["reranker"]] + vals) + r" \\")
(R / "rq1_test_table.tex").write_text("\n".join(out) + "\n", encoding="utf-8")
print("\n".join(out))
