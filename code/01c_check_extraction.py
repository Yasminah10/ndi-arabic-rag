"""Compare extracted Appendix 1 text with the clean reference (ndi_reference.json)."""
import difflib
import json
import re
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parent
pages = json.loads((ROOT / "data" / "ndi_pages.json").read_text(encoding="utf-8"))
ref = json.loads((ROOT.parent / "Dataset/02_AI_generated/qwen/validation/ndi_reference.json").read_text(encoding="utf-8"))


def norm(s):
    s = re.sub(r"[ً-ْـ]", "", s)
    s = re.sub(r"[أإآ]", "ا", s).replace("ى", "ي").replace("ة", "ه")
    s = re.sub(r"[^\w\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


app1 = norm(" ".join(p["text"] for p in pages if 17 <= p["page"] <= 89))
words = set(app1.split())
scores, missing_words = [], {}
for k, v in ref.items():
    for field in ("question", "description"):
        t = norm(v.get(field, "") or "")
        if not t:
            continue
        toks = t.split()
        miss = [w for w in toks if w not in words]
        scores.append(1 - len(miss) / len(toks))
        for w in miss:
            missing_words[w] = missing_words.get(w, 0) + 1
print("reference fields:", len(scores))
print("mean share of reference words found in extraction: %.4f" % (sum(scores) / len(scores)))
print("fields with every word found: %d" % sum(s == 1 for s in scores))
print("most common missing words:", sorted(missing_words.items(), key=lambda x: -x[1])[:30])
