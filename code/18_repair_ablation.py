"""Ablation of the text-repair algorithm (01_extract_text.py) on Appendix 1 of the NDI (PDF pages 17-89).

Each variant is scored against the independently prepared reference copy (ndi_reference.json, 502 fields):
  word recall   - mean share of reference words found in the extracted text (order ignored)
  bigram recall - mean share of reference word pairs found as adjacent words (sensitive to word order)
  exact fields  - fields whose every word is found
Run: python 18_repair_ablation.py   ->  results/repair_ablation.csv
"""
import csv
import importlib.util
import json
import re
import sys
from pathlib import Path

import fitz

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("ext", ROOT / "01_extract_text.py")
ext = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ext)
ref = json.loads((ROOT.parent / "Dataset/02_AI_generated/qwen/validation/ndi_reference.json").read_text(encoding="utf-8"))
PAGES = range(16, 89)   # 0-based: PDF pages 17-89


def norm(s):
    s = re.sub(r"[ً-ْـ]", "", s)
    s = re.sub(r"[أإآ]", "ا", s).replace("ى", "ي").replace("ة", "ه")
    s = re.sub(r"[^\w\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


FIELDS = [norm(v.get(f, "") or "").split() for v in ref.values() for f in ("question", "description")]
FIELDS = [f for f in FIELDS if f]


def score(text):
    toks = norm(text).split()
    words, bigrams = set(toks), set(zip(toks, toks[1:]))
    wr, br, exact = [], [], 0
    for f in FIELDS:
        found = [w in words for w in f]
        wr.append(sum(found) / len(f))
        exact += all(found)
        if len(f) > 1:
            br.append(sum(b in bigrams for b in zip(f, f[1:])) / (len(f) - 1))
    return sum(wr) / len(wr), sum(br) / len(br), exact


def repaired(doc, manual=True, override=True, learned=True, rebuild=True):
    saved = (dict(ext.MANUAL), dict(ext.OVERRIDE), ext.visual_to_logical)
    if not manual:
        ext.MANUAL.clear()
    if not override:
        ext.OVERRIDE.clear()
    if not rebuild:   # keep the characters in the order PyMuPDF emits them
        ext.visual_to_logical = lambda chars: "".join(c[0] for c in chars)
    mapping = ext.learn_mapping(doc) if learned else {}
    text = " ".join(ext.page_text(doc[i], mapping)[0] for i in PAGES)
    ext.MANUAL.clear(); ext.MANUAL.update(saved[0])
    ext.OVERRIDE.clear(); ext.OVERRIDE.update(saved[1])
    ext.visual_to_logical = saved[2]
    return text


def main():
    doc = fitz.open(ext.PDF)
    variants = [
        ("Standard extraction (PyMuPDF get_text)", lambda: " ".join(doc[i].get_text() for i in PAGES)),
        ("Line rebuild only (no glyph repair)", lambda: repaired(doc, manual=False, override=False, learned=False)),
        ("+ learned glyph mapping", lambda: repaired(doc, manual=False, override=False)),
        ("+ manual glyph mapping", lambda: repaired(doc, override=False)),
        ("+ wrong-mapping overrides (full algorithm)", lambda: repaired(doc)),
        ("Full algorithm without line rebuild", lambda: repaired(doc, rebuild=False)),
    ]
    rows = []
    for name, fn in variants:
        w, b, e = score(fn())
        rows.append({"variant": name, "word_recall": round(w, 4), "bigram_recall": round(b, 4),
                     "exact_fields": e, "fields": len(FIELDS)})
        print(f"{name:48s} words {w:.4f}  bigrams {b:.4f}  exact {e}/{len(FIELDS)}")
    out = ROOT / "results" / "repair_ablation.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=rows[0].keys())
        wr.writeheader()
        wr.writerows(rows)
    print("->", out)


if __name__ == "__main__":
    main()
