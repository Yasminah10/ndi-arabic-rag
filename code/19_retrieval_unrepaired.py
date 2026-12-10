"""Does the text repair matter for retrieval? Controlled comparison on the 575 evaluated questions.

The same fixed-size chunker (150 words, 22 overlap) is applied to (a) standard PyMuPDF text and (b) the repaired
text. Chunk labels are identical for both: a chunk is tagged with every standard code found on the PDF pages it
spans (page codes taken from data/ndi_passages.json), so only the text differs. This page-level labelling is
coarser than the passage-level labels of the main experiments, so absolute scores are not comparable with them.
Run: python 19_retrieval_unrepaired.py  ->  results/retrieval_unrepaired.csv
"""
import csv
import importlib.util
import json
import sys
from collections import defaultdict
from pathlib import Path

import fitz
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("ret", ROOT / "05_retrieval.py")
ret = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ret)
spec = importlib.util.spec_from_file_location("ext", ROOT / "01_extract_text.py")
ext = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ext)

SIZE, OVERLAP = 150, 22

page_codes = defaultdict(set)
for p in json.loads((ROOT / "data" / "ndi_passages.json").read_text(encoding="utf-8")):
    page_codes[p["page"]].update(p["codes"])


def chunks_from(pages):
    """pages: {page number: text} -> fixed-size chunks tagged with the codes of their pages."""
    words = [(w, pg) for pg in sorted(pages) for w in pages[pg].split()]
    out, start = [], 0
    while start < len(words):
        part = words[start:start + SIZE]
        pgs = {pg for _, pg in part}
        out.append({"text": " ".join(w for w, _ in part),
                    "codes": sorted({c for pg in pgs for c in page_codes[pg]})})
        if start + SIZE >= len(words):
            break
        start += SIZE - OVERLAP
    return out


def evaluate(name, chunks, qs, qemb_model):
    texts = [c["text"] for c in chunks]
    bm = ret.BM25(texts)
    model = qemb_model
    model_id, qp, pp = ret.EMBEDDERS["e5"]
    emb = model.encode([pp + t for t in texts], batch_size=8, normalize_embeddings=True, show_progress_bar=False)
    qe = model.encode([qp + q["query"] for q in qs], batch_size=32, normalize_embeddings=True, show_progress_bar=False)
    sims = qe @ emb.T
    rows = []
    for i, q in enumerate(qs):
        b = bm.search(q["query"], ret.CANDIDATES)
        d = list(np.argsort(-sims[i])[:ret.CANDIDATES])
        for rname, ranked in (("BM25", b), ("Dense E5", d), ("Hybrid E5", ret.rrf(b, d))):
            flags = [ret.relevant(chunks[c], q["relevance"]) for c in ranked]
            first = next((k for k, f in enumerate(flags[:10]) if f), None)
            rows.append((rname, q["split"], float(any(flags[:5])), 0.0 if first is None else 1 / (first + 1)))
    res = []
    for rname in ("BM25", "Dense E5", "Hybrid E5"):
        for split in ("train_pool", "test"):
            sel = [r for r in rows if r[0] == rname and r[1] == split]
            res.append({"text": name, "retriever": rname, "set": "pool" if split == "train_pool" else "test",
                        "R@5": round(sum(r[2] for r in sel) / len(sel), 3),
                        "MRR@10": round(sum(r[3] for r in sel) / len(sel), 3), "n": len(sel)})
    return res


def main():
    from sentence_transformers import SentenceTransformer
    qs = [q for q in json.loads((ROOT / "data" / "questions.json").read_text(encoding="utf-8"))
          if q["relevance"]["type"] != "excluded"]
    doc = fitz.open(ext.PDF)
    plain = {i + 1: doc[i].get_text() for i in range(len(doc))}
    repaired = {p["page"]: p["text"] for p in json.loads((ROOT / "data" / "ndi_pages.json").read_text(encoding="utf-8"))}
    model = SentenceTransformer(ret.EMBEDDERS["e5"][0], device="cpu")
    model.max_seq_length = 512
    out = []
    for name, pages in (("Standard extraction", plain), ("Repaired text", repaired)):
        ch = chunks_from(pages)
        print(name, len(ch), "chunks", flush=True)
        out += evaluate(name, ch, qs, model)
    for r in out:
        print(r)
    path = ROOT / "results" / "retrieval_unrepaired.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=out[0].keys())
        w.writeheader()
        w.writerows(out)
    print("->", path)


if __name__ == "__main__":
    main()
