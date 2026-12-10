"""Step 6 of the pipeline: second stage of RQ1, the reranker.

Scoring every (question, candidate) pair of all 21 configurations with
bge-reranker-v2-m3 would take about 38 hours on this laptop's CPU (1.59 s per pair,
~86,000 unique pairs). RQ1 is therefore run in two stages (thesis, RQ1 design):
  stage 1  all 21 chunking x retriever configurations without the reranker
           (05_retrieval.py --no-rerank)
  stage 2  the TOP_N stage-1 configurations by pool Recall@5 (MRR@10 breaks ties)
           are re-run with the reranker on their top-K candidates

Scores are cached in cache/rerank_<chunking>.json (the same cache 05_retrieval.py
uses) after every batch, so the run can be stopped and resumed at any time.

Usage: python 06_rerank_top.py [--dry-run] [--top 3] [--k 20] [--split train_pool test]
Output: results/rq1_rerank_summary.csv, results/rq1_rerank_per_question.jsonl
"""
import argparse
import csv
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("r", ROOT / "05_retrieval.py")
r = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r)
SECONDS_PER_PAIR = 1.59     # measured with 05c_rerank_bench.py


def top_configs(n):
    rows = [x for x in csv.DictReader(open(r.RESULTS / "rq1_summary.csv", encoding="utf-8"))
            if x["split"] == "train_pool" and x["reranker"] == "none"]
    rows.sort(key=lambda x: (-float(x["R@5"]), -float(x["MRR@10"])))
    return [(x["chunking"], x["retriever"]) for x in rows[:n]]


def candidates(chunking, retriever, queries, texts, k):
    bm = [r.BM25(texts).search(q, k) for q in queries]
    if retriever == "bm25":
        return bm
    kind, name = retriever.split("-")
    d = r.Dense(name, chunking, texts)
    dr = d.search_many(d.encode_queries(queries), k)
    return dr if kind == "dense" else [r.rrf(b, x, top=k) for b, x in zip(bm, dr)]


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--top", type=int, default=3)
    ap.add_argument("--k", type=int, default=r.CANDIDATES)
    ap.add_argument("--split", nargs="+", default=["train_pool", "test"])
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    questions = [q for q in json.loads((r.DATA / "questions.json").read_text(encoding="utf-8"))
                 if q["relevance"]["type"] != "excluded" and q["split"] in args.split]
    queries = [q["query"] for q in questions]
    words = json.loads((r.DATA / "words.json").read_text(encoding="utf-8"))
    passages = {p["pid"]: p for p in json.loads((r.DATA / "ndi_passages.json").read_text(encoding="utf-8"))}
    word_codes = [passages[w["pid"]]["codes"] for w in words]
    spans = {q["id"]: r.relevant_words(q["relevance"], word_codes) for q in questions}

    configs = top_configs(args.top)
    print("stage-2 configurations:", configs, flush=True)
    plan = {}
    for chunking, retriever in configs:
        chunks = json.loads((r.DATA / f"chunks_{chunking}.json").read_text(encoding="utf-8"))
        texts = [c["text"] for c in chunks]
        plan[(chunking, retriever)] = (chunks, texts, candidates(chunking, retriever, queries, texts, args.k))

    todo = {}
    for (chunking, _), (_, texts, cand) in plan.items():
        cache = r.Reranker(chunking).cache
        for q, ranked in zip(questions, cand):
            for c in ranked:
                if f"{q['id']}|{c}" not in cache:
                    todo.setdefault(chunking, set()).add((q["id"], q["query"], int(c)))
    n = sum(len(v) for v in todo.values())
    print(f"pairs still to score: {n} -> about {n * SECONDS_PER_PAIR / 3600:.1f} h", flush=True)
    if args.dry_run:
        return

    from sentence_transformers import CrossEncoder
    model = CrossEncoder(r.RERANKER, device="cpu", max_length=512)
    done, t0 = 0, time.time()
    for chunking, pairs in todo.items():
        rr = r.Reranker(chunking)
        texts = plan[next(k for k in plan if k[0] == chunking)][1]
        pairs = sorted(pairs, key=lambda p: len(texts[p[2]]))   # similar lengths -> less padding
        for i in range(0, len(pairs), 64):
            batch = pairs[i:i + 64]
            scores = model.predict([(q, texts[c]) for _, q, c in batch], batch_size=16)
            for (qid, _, c), s in zip(batch, scores):
                rr.cache[f"{qid}|{c}"] = float(s)
            rr.save()
            done += len(batch)
            rate = (time.time() - t0) / done
            print(f"[{chunking}] {done}/{n} pairs, {rate:.2f} s/pair, "
                  f"~{(n - done) * rate / 3600:.1f} h left", flush=True)

    summary = []
    with open(r.RESULTS / "rq1_rerank_per_question.jsonl", "w", encoding="utf-8") as per_q:
        for (chunking, retriever), (chunks, texts, cand) in plan.items():
            rr = r.Reranker(chunking)
            rows = []
            for q, ranked in zip(questions, cand):
                s = [rr.cache[f"{q['id']}|{c}"] for c in ranked]
                ranked = [c for _, c in sorted(zip(s, ranked), key=lambda x: -x[0])]
                m = r.metrics(ranked, chunks, q["relevance"], spans[q["id"]])
                rows.append(m)
                per_q.write(json.dumps({"chunking": chunking, "retriever": retriever, "reranker": "bge",
                                        "qid": q["id"], "split": q["split"], "source": q["source"],
                                        "top5": [int(c) for c in ranked[:r.FINAL]], **m}) + "\n")
            for split in args.split:
                sel = [m for m, q in zip(rows, questions) if q["split"] == split]
                row = {"chunking": chunking, "retriever": retriever, "reranker": "bge",
                       "split": split, "n": len(sel)}
                row.update({k: round(float(np.mean([m[k] for m in sel])), 4) for k in sel[0]})
                summary.append(row)
                print(row, flush=True)
    with open(r.RESULTS / "rq1_rerank_summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)


if __name__ == "__main__":
    main()
