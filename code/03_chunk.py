"""Step 3 of the pipeline: build the three chunk sets compared in RQ1.

All chunkers work on the same coordinate system: the document as one sequence of
words (data/words.json), in reading order. Every chunk is a contiguous word range
[start, end), so token-wise IoU can be computed identically for every strategy.
Each chunk inherits the tags (standard codes, part, pages, levels) of the
passages its words come from.

  fixed     windows of FIXED_SIZE words with FIXED_OVERLAP words of overlap,
            ignoring document structure
  semantic  sentence-aware: the text is split into sentences/lines, consecutive
            sentences are embedded, and a chunk boundary is placed where the
            cosine distance between neighbours is in the top SEM_PERCENTILE
            percent (capped at SEM_MAX words)
  adaptive  structure-aware: the document is split at its structural units
            (intro section; standard + maturity level in the appendices); units
            shorter than ADA_MIN words are merged with a neighbour of the same
            standard, units longer than ADA_MAX are split at line boundaries

Sizes are placeholders until the pilot on fold 1 (thesis, Section RQ1 design).

Usage: python 03_chunk.py [fixed|semantic|adaptive ...]   (default: all)
Output: data/words.json, data/chunks_<strategy>.json
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"

FIXED_SIZE, FIXED_OVERLAP = 150, 22          # words (~15% overlap)
SEM_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
SEM_PERCENTILE, SEM_MIN, SEM_MAX = 90, 15, 200
ADA_MIN, ADA_MAX = 40, 200

SENT_END = re.compile(r"(?<=[.؟?!])\s+")


# ---------------------------------------------------------------- words
def build_words(passages):
    """Global word list: [{"w": word, "pid": passage id, "nl": starts a line}]."""
    words = []
    for p in passages:
        for li, line in enumerate(p["text"].split("\n")):
            for wi, w in enumerate(line.split()):
                words.append({"w": w, "pid": p["pid"], "nl": wi == 0})
    return words


def make_chunk(cid, start, end, words, by_pid):
    pids = sorted({words[i]["pid"] for i in range(start, end)})
    tags = [by_pid[i] for i in pids]
    text = ""
    for i in range(start, end):
        text += ("\n" if words[i]["nl"] and i > start else " " if i > start else "") + words[i]["w"]
    return {
        "id": cid, "start": start, "end": end, "n_words": end - start,
        "codes": sorted({c for t in tags for c in t["codes"]}),
        "parts": sorted({t["part"] for t in tags}),
        "pages": sorted({t["page"] for t in tags}),
        "levels": sorted({t["level"] for t in tags if t["level"] is not None}),
        "text": text,
    }


# ---------------------------------------------------------------- strategies
def fixed_ranges(words):
    step = FIXED_SIZE - FIXED_OVERLAP
    ranges, s = [], 0
    while s < len(words):
        ranges.append((s, min(s + FIXED_SIZE, len(words))))
        if s + FIXED_SIZE >= len(words):
            break
        s += step
    return ranges


def sentence_units(words):
    """Split the word stream into sentences: at line starts and sentence-final marks."""
    units, s = [], 0
    for i in range(1, len(words) + 1):
        end = i == len(words) or words[i]["nl"] or re.search(r"[.؟?!]$", words[i - 1]["w"])
        if end:
            units.append((s, i))
            s = i
    return units


def semantic_ranges(words):
    from sentence_transformers import SentenceTransformer
    units = sentence_units(words)
    texts = [" ".join(w["w"] for w in words[a:b]) for a, b in units]
    model = SentenceTransformer(SEM_MODEL, device="cpu")
    emb = model.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=True)
    dist = 1 - np.sum(emb[:-1] * emb[1:], axis=1)        # distance between neighbours
    threshold = np.percentile(dist, SEM_PERCENTILE)
    ranges, start = [], units[0][0]
    for k in range(len(units) - 1):
        size = units[k][1] - start
        nxt = units[k + 1][1] - units[k + 1][0]
        if (dist[k] >= threshold and size >= SEM_MIN) or size + nxt > SEM_MAX:
            ranges.append((start, units[k][1]))
            start = units[k + 1][0]
    ranges.append((start, units[-1][1]))
    return split_long(ranges, words, SEM_MAX)


def adaptive_ranges(words, by_pid):
    # 1. structural units: runs of words with the same (part, standard, level, section)
    def unit_key(pid):
        p = by_pid[pid]
        return (p["part"], tuple(p["codes"]), p["level"], p["section"])
    units, s = [], 0
    for i in range(1, len(words) + 1):
        if i == len(words) or unit_key(words[i]["pid"]) != unit_key(words[s]["pid"]):
            units.append([s, i, unit_key(words[s]["pid"])])
            s = i
    # 2. merge short units into a neighbour of the same standard (or intro section)
    merged = []
    for u in units:
        if merged and (merged[-1][1] - merged[-1][0] < ADA_MIN or u[1] - u[0] < ADA_MIN) \
                and merged[-1][2][:2] == u[2][:2] and merged[-1][2][3] == u[2][3] \
                and (merged[-1][1] - merged[-1][0]) + (u[1] - u[0]) <= ADA_MAX:
            merged[-1][1] = u[1]
        else:
            merged.append(list(u))
    # 3. split long units at line boundaries
    return split_long([(a, b) for a, b, _ in merged], words, ADA_MAX)


def split_long(ranges, words, max_words):
    """Split ranges longer than max_words into near-equal parts at line starts."""
    out = []
    for a, b in ranges:
        n = b - a
        if n <= max_words:
            out.append((a, b))
            continue
        parts = -(-n // max_words)
        target = n / parts
        cuts, last = [a], a
        for k in range(1, parts):
            ideal = int(a + k * target)
            # nearest line start within +-25% of the target size, else the ideal point
            window = range(max(last + 1, ideal - int(target / 4)), min(b, ideal + int(target / 4)))
            line_starts = [i for i in window if words[i]["nl"]]
            cut = min(line_starts, key=lambda i: abs(i - ideal)) if line_starts else ideal
            cuts.append(cut)
            last = cut
        cuts.append(b)
        out.extend((cuts[k], cuts[k + 1]) for k in range(len(cuts) - 1) if cuts[k + 1] > cuts[k])
    return out


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    passages = json.loads((DATA / "ndi_passages.json").read_text(encoding="utf-8"))
    by_pid = {p["pid"]: p for p in passages}
    words = build_words(passages)
    (DATA / "words.json").write_text(json.dumps(words, ensure_ascii=False), encoding="utf-8")
    print(f"{len(words)} words in the document")

    todo = sys.argv[1:] or ["fixed", "semantic", "adaptive"]
    for name in todo:
        if name == "fixed":
            ranges = fixed_ranges(words)
        elif name == "semantic":
            ranges = semantic_ranges(words)
        elif name == "adaptive":
            ranges = adaptive_ranges(words, by_pid)
        else:
            raise SystemExit(f"unknown strategy {name}")
        chunks = [make_chunk(i, a, b, words, by_pid) for i, (a, b) in enumerate(ranges)]
        (DATA / f"chunks_{name}.json").write_text(json.dumps(chunks, ensure_ascii=False, indent=1), encoding="utf-8")
        sizes = np.array([c["n_words"] for c in chunks])
        multi = sum(len([c for c in ch["codes"] if ".MQ." in c]) > 1 for ch in chunks)
        print(f"{name:9s} {len(chunks):5d} chunks | words: mean {sizes.mean():.0f}, "
              f"median {np.median(sizes):.0f}, min {sizes.min()}, max {sizes.max()} | "
              f"chunks spanning >1 standard: {multi}")


if __name__ == "__main__":
    main()
