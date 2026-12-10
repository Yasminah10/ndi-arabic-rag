"""Step 2 of the pipeline: split the extracted pages into tagged passages.

Each passage is one text block of a page, tagged with:
  part     intro (pages 1-17), A1 maturity questions (18-89),
           A2 acceptance criteria (90-222), A3 Operational Excellence (223-227)
  codes    the NDI standard the block belongs to (e.g. ["DG.MQ.1"]); ["OE"] in
           Appendix 3; [] in the intro
  level    maturity level 0-5 when the block sits under a "مستوى N" row
  section  the intro section heading the block falls under (intro only)

Repeated page furniture (the "عام" classification mark, page numbers, running
headers, table column headers, and the standard's question repeated at the top
of every continuation page) is dropped. These tags are used later to label
retrieval relevance and by the adaptive chunker.

Output: data/ndi_passages.json
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PAGES = ROOT / "data" / "ndi_pages.json"
OUT = ROOT / "data" / "ndi_passages.json"

CODE = re.compile(r"(?<![A-Za-z])([A-Z]{2,4}\.MQ\.\d+)(?!\d)")  # may be glued to Arabic text
LEVEL = re.compile(r"^مستوى\s*:?\s*(\d)\s*:?$")
INTRO_HEADING = re.compile(r"^\.?\d+(\.\d+)*\.?\s+\S")
RUNNING_HEADER = re.compile(r"^(أسئلة|اسئلة) النضج [–-] مجال|^معايير القبول [–-] مجال|^مجال [^\n]{2,40}$")
TABLE_HEADER = ("المستويات الأدلة الداعمة معايير القبول", "رقم المستوى وصف المستوى",
                "المواصفات", "ذوات العلاقة")


def part_of(page):
    if page <= 17:
        return "intro"
    if page <= 89:
        return "A1"
    if page <= 222:
        return "A2"
    return "A3"


def clean(block):
    block = re.sub(r"مستوى :(\d)", r"مستوى \1:", block)
    block = re.sub(r"([A-Z]{2,4}\.MQ\.\d+)(?=[؀-ۿ])", r"\1 ", block)
    block = re.sub(r"(?m)^[ً-ْ]$\n?", "", block)  # stray diacritic on its own line
    return block.strip()


def is_furniture(block):
    if block == "عام" or re.fullmatch(r"\d{1,3}", block):
        return True
    if RUNNING_HEADER.search(block) and "\n" not in block:
        return True
    lines = block.split("\n")
    return all(any(h in ln for h in TABLE_HEADER) for ln in lines)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    pages = json.loads(PAGES.read_text(encoding="utf-8"))
    passages = []
    state = {"part": None, "code": None, "level": None, "section": None}
    seen_questions = set()
    for p in pages:
        part = part_of(p["page"])
        if part != state["part"]:
            state.update(part=part, code=None, level=None)
        for raw in p["text"].split("\n\n"):
            block = clean(raw)
            if not block or is_furniture(block):
                continue
            codes_here = CODE.findall(block)
            if part in ("A1", "A2") and codes_here:
                # the standard's question block: starts a new standard
                key = (part, codes_here[0])
                if key in seen_questions:
                    continue          # question repeated on a continuation page
                seen_questions.add(key)
                state.update(code=codes_here[0], level=None)
            m = LEVEL.match(block)
            if m:
                state["level"] = int(m.group(1))
            if part == "intro" and p["page"] <= 3:
                state["section"] = "front matter"   # cover, version table, contents
            elif part == "intro" and INTRO_HEADING.match(block.split("\n")[0]):
                state["section"] = block.split("\n")[0]
            if part == "intro":
                codes = []
            elif part == "A3":
                codes = ["OE"]
            else:
                codes = [state["code"]] if state["code"] else []
            passages.append({
                "pid": len(passages),
                "page": p["page"],
                "part": part,
                "codes": codes,
                "level": state["level"] if part in ("A1", "A2") else None,
                "section": state["section"] if part == "intro" else None,
                "text": block,
            })
    OUT.write_text(json.dumps(passages, ensure_ascii=False, indent=1), encoding="utf-8")

    by_part = {}
    for x in passages:
        by_part.setdefault(x["part"], []).append(x)
    print(f"{len(passages)} passages -> {OUT}")
    for part, xs in by_part.items():
        words = sum(len(x["text"].split()) for x in xs)
        print(f"  {part}: {len(xs)} passages, {words} words")
    standards = sorted({c for x in passages for c in x["codes"] if ".MQ." in c})
    print(f"  standards tagged: {len(standards)}")
    untagged = [x for x in passages if x["part"] in ("A1", "A2") and not x["codes"]]
    print(f"  A1/A2 passages without a standard: {len(untagged)}",
          [x["text"][:40] for x in untagged[:5]])


if __name__ == "__main__":
    main()
