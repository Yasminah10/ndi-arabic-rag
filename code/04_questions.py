"""Step 4 of the pipeline: prepare the evaluation questions.

For every question in the final dataset this adds:
  query      the question with any NDI standard code removed (e.g. "(DG.MQ.1)"),
             used as the model input in RQ1 retrieval, RQ2 generation and
             fine-tuning; the original question is kept unchanged
  relevance  how retrieved chunks are judged (thesis, Section RQ1 metrics):
               standard  code like DG.MQ.1 -> chunk is relevant if tagged with it
               domain    code like BIA      -> any standard of that domain
               oe        code OE            -> chunk from Appendix 3
               excluded  code GENERAL       -> left out of retrieval metrics

Output: data/questions.json
"""
import collections
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATASET = ROOT.parent / "dataset" / "ndi_qa_dataset.json"
OUT = ROOT / "data" / "questions.json"

CODE_IN_TEXT = re.compile(r"\s*\(?\s*[A-Z]{2,4}\.MQ\.\d+\s*\)?")


def strip_code(q):
    s = CODE_IN_TEXT.sub(" ", q)
    s = re.sub(r"\s+([؟?،,.])", r"\1", s)      # no space left before punctuation
    return re.sub(r"\s{2,}", " ", s).strip()


def relevance(code):
    if ".MQ." in code:
        return {"type": "standard", "codes": [code]}
    if code == "OE":
        return {"type": "oe", "codes": ["OE"]}
    if code == "GENERAL":
        return {"type": "excluded", "codes": []}
    return {"type": "domain", "codes": [code]}      # e.g. BIA, DSI


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    data = json.loads(DATASET.read_text(encoding="utf-8"))
    out = []
    for x in data:
        query = strip_code(x["question"])
        out.append({**x, "query": query, "stripped": query != x["question"],
                    "relevance": relevance(x["code"])})
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")

    print(f"{len(out)} questions -> {OUT}")
    print("codes stripped:", collections.Counter(x["source"] for x in out if x["stripped"]))
    print("relevance types:", collections.Counter(x["relevance"]["type"] for x in out))
    scored = [x for x in out if x["relevance"]["type"] != "excluded"]
    print("scored for retrieval:", collections.Counter(x["split"] for x in scored))
    left = [x["query"] for x in out if re.search(r"[A-Z]{2,4}\.MQ\.\d", x["query"])]
    print("codes left in queries:", len(left))
    for x in [y for y in out if y["stripped"]][:4]:
        print("  ", x["question"], "\n-> ", x["query"])


if __name__ == "__main__":
    main()
