"""RQ1, fourth chunking strategy: hierarchical (two-level) retrieval over the NDI structure, pool only.

Scored on the pool like the other strategies (Step 2 of the RQ1 design); it did not reach the three
best configurations, so it was not reranked or evaluated on the held-out test set.

Hierarchy (built from the adaptive chunks, which never cross a standard boundary):
  parent = all chunks of one NDI standard (A1 + A2 text), the Operational Excellence appendix, or one
           run of consecutive introduction chunks;
  child  = the adaptive chunk (one standard at one maturity level, 40-200 words).
Retrieval (top-down, as in hierarchical RAG):
  1. score parents: BM25 over the parent text; dense = cosine with the normalized mean of the parent's
     child embeddings; hybrid = RRF of the two parent rankings;
  2. keep the top P parents (P = 3, fixed in advance; P = 1, 2, 5 reported as a sensitivity check);
  3. rank only the children of those parents with the same retriever at chunk level
     (hybrid = RRF of BM25 and dense chunk rankings) and return the top 10 (top 5 go to the generator).
Metrics are the RQ1 metrics (05_retrieval.metrics) on the 460 pool questions.

Run: python 11_hierarchical.py [--split test]   -> results/rq1_hierarchical_pool.csv (or _test.csv; the test
split is scored with P = 3 only, so that all RQ1 configurations are reported on the same test set)
"""
import csv
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("r", ROOT / "05_retrieval.py")
r = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(r)
DATA, RES = ROOT / "data", ROOT / "results"
TOP = 10


def build_parents(chunks):
    parent_of, keys = [], []
    run = 0
    prev_coded = True
    for c in chunks:
        if c["codes"]:
            key = c["codes"][0]
            prev_coded = True
        else:
            if prev_coded:
                run += 1
            key = f"INTRO-{run}"
            prev_coded = False
        if key not in keys:
            keys.append(key)
        parent_of.append(keys.index(key))
    children = [[i for i, p in enumerate(parent_of) if p == k] for k in range(len(keys))]
    return keys, parent_of, children


def rank_from_scores(scores, allowed=None):
    idx = np.argsort(-scores)
    return [int(i) for i in idx if allowed is None or int(i) in allowed]


def main():
    split = "test" if "--split" in sys.argv and sys.argv[sys.argv.index("--split") + 1] == "test" else "train_pool"
    sys.stdout.reconfigure(encoding="utf-8")
    qs = [q for q in json.loads((DATA / "questions.json").read_text(encoding="utf-8"))
          if q["relevance"]["type"] != "excluded" and q["split"] == split]
    words = json.loads((DATA / "words.json").read_text(encoding="utf-8"))
    passages = {p["pid"]: p for p in json.loads((DATA / "ndi_passages.json").read_text(encoding="utf-8"))}
    word_codes = [passages[w["pid"]]["codes"] for w in words]
    spans = {q["id"]: r.relevant_words(q["relevance"], word_codes) for q in qs}
    queries = [q["query"] for q in qs]

    chunks = json.loads((DATA / "chunks_adaptive.json").read_text(encoding="utf-8"))
    texts = [c["text"] for c in chunks]
    keys, parent_of, children = build_parents(chunks)
    ptexts = [" ".join(texts[i] for i in ch) for ch in children]
    print(f"{len(chunks)} child chunks in {len(keys)} parents "
          f"({sum(not k.startswith('INTRO') for k in keys)} standards/OE, {sum(k.startswith('INTRO') for k in keys)} intro runs)")

    # chunk-level and parent-level scores, per retriever family
    from rank_bm25 import BM25Okapi
    bm_c = BM25Okapi([r.normalize(t) for t in texts])
    bm_p = BM25Okapi([r.normalize(t) for t in ptexts])
    nq = [r.normalize(q) for q in queries]
    s_bm_c = [bm_c.get_scores(x) for x in nq]
    s_bm_p = [bm_p.get_scores(x) for x in nq]
    dense = {}
    for name in r.EMBEDDERS:
        emb = np.load(ROOT / "cache" / f"emb_adaptive_{name}.npy")
        pemb = np.stack([emb[ch].mean(0) for ch in children])
        pemb /= np.linalg.norm(pemb, axis=1, keepdims=True)
        qemb = r.Dense(name, "adaptive", texts).encode_queries(queries)
        dense[name] = (qemb @ emb.T, qemb @ pemb.T)
        print("encoded queries:", name, flush=True)

    def retrieve(kind, name, qi, P):
        if kind == "bm25":
            p_rank = rank_from_scores(s_bm_p[qi])
        elif kind == "dense":
            p_rank = rank_from_scores(dense[name][1][qi])
        else:
            p_rank = r.rrf(rank_from_scores(s_bm_p[qi]), rank_from_scores(dense[name][1][qi]), top=len(keys))
        allowed = {c for p in p_rank[:P] for c in children[p]}
        if kind == "bm25":
            return rank_from_scores(s_bm_c[qi], allowed)[:TOP]
        d = rank_from_scores(dense[name][0][qi], allowed)
        if kind == "dense":
            return d[:TOP]
        return r.rrf(rank_from_scores(s_bm_c[qi], allowed), d, top=TOP)

    configs = [("bm25", None)] + [(k, n) for n in r.EMBEDDERS for k in ("dense", "hybrid")]
    rows = []
    for P in ((3, 1, 2, 5) if split == "train_pool" else (3,)):
        for kind, name in configs:
            ms = [r.metrics(retrieve(kind, name, i, P), chunks, q["relevance"], spans[q["id"]])
                  for i, q in enumerate(qs)]
            row = {"P": P, "retriever": kind if kind == "bm25" else f"{kind}-{name}", "n": len(ms)}
            row.update({k: round(float(np.mean([m[k] for m in ms])), 4) for k in ms[0]})
            rows.append(row)
            print(f"P={P} {row['retriever']:13s} R@5={row['R@5']:.3f} MRR={row['MRR@10']:.3f} WP={row['WP@5']:.3f}", flush=True)
    name = "rq1_hierarchical_pool.csv" if split == "train_pool" else "rq1_hierarchical_test.csv"
    with open(RES / name, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("written results/" + name)


if __name__ == "__main__":
    main()
