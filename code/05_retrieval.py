"""Step 5 of the pipeline: RQ1 retrieval experiments (thesis, Section RQ1 design).

42 configurations = 3 chunkings x 7 retrievers x reranker off/on
  retrievers: bm25; dense-<model>; hybrid-<model> (BM25 + dense fused with RRF, k=60)
  reranker:   none -> candidate list as retrieved
              bge  -> top 20 candidates re-scored with bge-reranker-v2-m3
Metrics per question (stripped query): Recall@1/3/5/10 (at least one relevant chunk
in the top K), MRR@10 (first relevant rank), token-wise IoU@5 between the words
of the top 5 chunks and the words of the relevant span, and word Precision@5 (WP@5),
the share of the top 5 chunks' words that lie inside the relevant span.

All embedders read up to 512 tokens; multilingual MPNet's default of 128 is raised
to 512 so that no model sees only part of a chunk (no chunk exceeds 512 tokens).

Embeddings and reranker scores are cached in cache/ so reruns are cheap.

Usage: python 05_retrieval.py [--chunking fixed semantic adaptive] [--no-rerank]
Output: results/rq1_per_question.jsonl, results/rq1_summary.csv
"""
import argparse
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
DATA, CACHE, RESULTS = ROOT / "data", ROOT / "cache", ROOT / "results"

EMBEDDERS = {  # name -> (model id, query prefix, passage prefix)
    "e5": ("intfloat/multilingual-e5-large", "query: ", "passage: "),
    "mpnet": ("sentence-transformers/paraphrase-multilingual-mpnet-base-v2", "", ""),
    "bgem3": ("BAAI/bge-m3", "", ""),
}
RERANKER = "BAAI/bge-reranker-v2-m3"
CANDIDATES, FINAL, RRF_K = 20, 5, 60
KS = (1, 3, 5, 10)


# ---------------------------------------------------------------- text
def normalize(s):
    """Arabic normalization shared with F1 (thesis, Section Arabic normalization)."""
    s = re.sub(r"[ً-ْـ]", "", s)                 # diacritics, tatweel
    s = re.sub(r"[أإآ]", "ا", s).replace("ى", "ي").replace("ة", "ه")
    s = s.translate(str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789"))
    s = re.sub(r"[^\w\s]", " ", s)                               # punctuation
    return s.lower().split()


# ---------------------------------------------------------------- retrievers
class BM25:
    def __init__(self, texts):
        from rank_bm25 import BM25Okapi
        self.bm = BM25Okapi([normalize(t) for t in texts])

    def search(self, query, k):
        scores = self.bm.get_scores(normalize(query))
        return list(np.argsort(-scores)[:k])


class Dense:
    def __init__(self, name, chunking, texts):
        import faiss
        self.name = name
        model_id, self.qp, pp = EMBEDDERS[name]
        path = CACHE / f"emb_{chunking}_{name}.npy"
        if path.exists():
            emb = np.load(path)
        else:
            emb = self.model().encode([pp + t for t in texts], batch_size=8,
                                      normalize_embeddings=True, show_progress_bar=True)
            CACHE.mkdir(exist_ok=True)
            np.save(path, emb)
        self.index = faiss.IndexFlatIP(emb.shape[1])   # exact search; cosine on unit vectors
        self.index.add(emb.astype(np.float32))

    _models = {}

    def model(self):
        if self.name not in Dense._models:
            from sentence_transformers import SentenceTransformer
            m = SentenceTransformer(EMBEDDERS[self.name][0], device="cpu")
            m.max_seq_length = 512      # raises MPNet's 128; caps BGE-M3's 8192
            Dense._models[self.name] = m
        return Dense._models[self.name]

    def encode_queries(self, queries):
        return self.model().encode([self.qp + q for q in queries], batch_size=32,
                                   normalize_embeddings=True, show_progress_bar=False)

    def search_many(self, qemb, k):
        _, idx = self.index.search(qemb.astype(np.float32), k)
        return [list(r) for r in idx]


def rrf(*rankings, k=RRF_K, top=CANDIDATES):
    score = {}
    for ranking in rankings:
        for r, doc in enumerate(ranking):
            score[doc] = score.get(doc, 0) + 1 / (k + r + 1)
    return [d for d, _ in sorted(score.items(), key=lambda x: -x[1])][:top]


class Reranker:
    def __init__(self, chunking):
        self.path = CACHE / f"rerank_{chunking}.json"
        self.cache = json.loads(self.path.read_text()) if self.path.exists() else {}
        self.model = None

    def scores(self, qid, query, cand, texts):
        missing = [c for c in cand if f"{qid}|{c}" not in self.cache]
        if missing:
            if self.model is None:
                from sentence_transformers import CrossEncoder
                self.model = CrossEncoder(RERANKER, device="cpu", max_length=512)
            s = self.model.predict([(query, texts[c]) for c in missing], batch_size=8)
            for c, v in zip(missing, s):
                self.cache[f"{qid}|{c}"] = float(v)
        return [self.cache[f"{qid}|{c}"] for c in cand]

    def save(self):
        self.path.write_text(json.dumps(self.cache))


# ---------------------------------------------------------------- relevance
def relevant(chunk, rel):
    if rel["type"] == "standard":
        return rel["codes"][0] in chunk["codes"]
    if rel["type"] == "domain":
        return any(c.startswith(rel["codes"][0] + ".MQ.") for c in chunk["codes"])
    if rel["type"] == "oe":
        return "OE" in chunk["codes"]
    return False


def relevant_words(rel, word_codes):
    """Word indices of the relevant span (all text of the standard/domain/Appendix 3)."""
    test = {"standard": lambda cs: rel["codes"][0] in cs,
            "domain": lambda cs: any(c.startswith(rel["codes"][0] + ".MQ.") for c in cs),
            "oe": lambda cs: "OE" in cs}[rel["type"]]
    return {i for i, cs in enumerate(word_codes) if test(cs)}


def metrics(ranked, chunks, rel, span):
    flags = [relevant(chunks[c], rel) for c in ranked]
    out = {f"R@{k}": float(any(flags[:k])) for k in KS}
    first = next((i for i, f in enumerate(flags[:10]) if f), None)
    out["MRR@10"] = 0.0 if first is None else 1 / (first + 1)
    got = set()
    for c in ranked[:FINAL]:
        got.update(range(chunks[c]["start"], chunks[c]["end"]))
    out["IoU@5"] = len(got & span) / len(got | span) if got | span else 0.0
    out["WP@5"] = len(got & span) / len(got) if got else 0.0
    return out


# ---------------------------------------------------------------- main
def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunking", nargs="+", default=["fixed", "semantic", "adaptive"])
    ap.add_argument("--embedders", nargs="*", default=list(EMBEDDERS))
    ap.add_argument("--no-rerank", action="store_true")
    args = ap.parse_args()

    questions = [q for q in json.loads((DATA / "questions.json").read_text(encoding="utf-8"))
                 if q["relevance"]["type"] != "excluded"]
    words = json.loads((DATA / "words.json").read_text(encoding="utf-8"))
    passages = {p["pid"]: p for p in json.loads((DATA / "ndi_passages.json").read_text(encoding="utf-8"))}
    word_codes = [passages[w["pid"]]["codes"] for w in words]
    spans = {q["id"]: relevant_words(q["relevance"], word_codes) for q in questions}
    queries = [q["query"] for q in questions]

    RESULTS.mkdir(exist_ok=True)
    per_q = open(RESULTS / "rq1_per_question.jsonl", "w", encoding="utf-8")
    summary = []
    for chunking in args.chunking:
        chunks = json.loads((DATA / f"chunks_{chunking}.json").read_text(encoding="utf-8"))
        texts = [c["text"] for c in chunks]
        bm25 = BM25(texts)
        bm_rank = [bm25.search(q, CANDIDATES) for q in queries]
        runs = {"bm25": bm_rank}
        for name in args.embedders:
            dense = Dense(name, chunking, texts)
            d_rank = dense.search_many(dense.encode_queries(queries), CANDIDATES)
            runs[f"dense-{name}"] = d_rank
            runs[f"hybrid-{name}"] = [rrf(b, d) for b, d in zip(bm_rank, d_rank)]
            print(f"[{chunking}] {name}: {len(chunks)} chunks embedded", flush=True)
        reranker = None if args.no_rerank else Reranker(chunking)
        for retriever, ranks in runs.items():
            for rerank in ([False] if args.no_rerank else [False, True]):
                rows = []
                for q, ranked in zip(questions, ranks):
                    if rerank:
                        s = reranker.scores(q["id"], q["query"], ranked, texts)
                        ranked = [c for _, c in sorted(zip(s, ranked), key=lambda x: -x[0])]
                    m = metrics(ranked, chunks, q["relevance"], spans[q["id"]])
                    rows.append(m)
                    per_q.write(json.dumps({"chunking": chunking, "retriever": retriever,
                                            "reranker": "bge" if rerank else "none", "qid": q["id"],
                                            "split": q["split"], "source": q["source"],
                                            "top5": [int(c) for c in ranked[:FINAL]], **m}) + "\n")
                if reranker:
                    reranker.save()
                for split in ("train_pool", "test"):
                    sel = [m for m, q in zip(rows, questions) if q["split"] == split]
                    row = {"chunking": chunking, "retriever": retriever,
                           "reranker": "bge" if rerank else "none", "split": split, "n": len(sel)}
                    row.update({k: round(float(np.mean([m[k] for m in sel])), 4) for k in sel[0]})
                    summary.append(row)
                pool = summary[-2]
                print(f"[{chunking}] {retriever:14s} rerank={'bge' if rerank else 'none':4s} "
                      f"pool R@5={pool['R@5']:.3f} MRR={pool['MRR@10']:.3f} IoU={pool['IoU@5']:.3f} WP={pool['WP@5']:.3f}", flush=True)
    per_q.close()
    with open(RESULTS / "rq1_summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    print("written", RESULTS / "rq1_summary.csv")


if __name__ == "__main__":
    main()
