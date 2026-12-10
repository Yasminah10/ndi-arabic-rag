"""Step 1 of the pipeline: extract clean Arabic text from the NDI PDF.

The PDF's text layer is damaged in three ways:
  1. Some glyphs have no Unicode mapping and come out as spaces
     (e.g. "إدارة" -> "إل ارة", "أداء" -> "أ اء").
  2. Lam-alef ligatures come out reversed ("لإ" -> "إل").
  3. PyMuPDF splits one visual line into several pieces, which breaks words
     ("مؤ" / "شرات") and reverses the word order of some lines.

Fix: every character drawn on a page is matched (by its origin point) to the
glyph ID that drew it. A glyph that is mapped correctly somewhere in the
document is mapped the same way everywhere ("learned" mapping); the few glyphs
that are never mapped were identified by eye from rendered crops ("manual"
mapping). Lines are then rebuilt from character positions: characters on the
same baseline within a block are read right to left, Latin/digit runs are
put back in left-to-right order, and mirrored brackets are swapped back.
Pages set in the DINNextLTArabic font, which has no Unicode mapping at all,
are listed in MANUAL_PAGES; their figure text was transcribed by hand into
data/manual_supplements.json and is appended to the extracted page text.

Output: data/ndi_pages.json -> [{"page": 1-based PDF page, "text": str,
        "blank_glyphs": characters that could not be restored, "source": ...}]
"""
import collections
import json
import re
import sys
from pathlib import Path

import fitz  # PyMuPDF

ROOT = Path(__file__).resolve().parent
PDF = ROOT / "data" / "National-Data-Index_AR.pdf"  # download the official Arabic NDI PDF (v1.1) from SDAIA and save it here
OUT = ROOT / "data" / "ndi_pages.json"

# Glyphs never mapped anywhere in the PDF, identified from rendered crops.
MANUAL = {
    ("HelveticaNeueLTArabic-Ro", 443): "ً",  # tanween fatha (اً)
    ("HelveticaNeueLTArabic-Bo", 443): "ً",
    ("HelveticaNeueLTArabic-Ro", 449): "ّ",  # shadda
    ("HelveticaNeueLTArabic-Ro", 277): "ب",
    ("HelveticaNeueLTArabic-Ro", 298): "ح",
    ("HelveticaNeueLTArabic-Ro", 371): "ه",
    ("HelveticaNeueLTArabic-Ro", 309): "ز",
    ("HelveticaNeueLTArabic-Ro", 351): "ك",
    ("HelveticaNeueLTArabic-Ro", 8): "%",
    ("HelveticaNeueLTArabic-Ro", 179): '"',
    ("HelveticaNeueLTArabic-Bo", 327): "ط",
    ("HelveticaNeueLTArabic-Bo", 346): "ف",
}
# Glyphs whose existing mapping is wrong, applied wherever they occur.
OVERRIDE = {
    ("HelveticaNeueLTArabic-Ro", 440): "",   # kashida (justification stroke), mapped to "ع"
    ("HelveticaNeueLTArabic-Bo", 440): "",
    ("HelveticaNeueLTArabic-Ro", 11): "(",   # bracket shapes; the PDF maps them inconsistently
    ("HelveticaNeueLTArabic-Ro", 12): ")",
    ("HelveticaNeueLTArabic-Bo", 11): "(",
    ("HelveticaNeueLTArabic-Bo", 12): ")",
}
SPACE_GLYPHS = {1, 3}           # real space glyphs
MANUAL_PAGES = {8, 15}          # DIN-font figures, transcribed in data/manual_supplements.json
SUPPLEMENTS = ROOT / "data" / "manual_supplements.json"
ALEFS = set("اأإآ")
ARABIC = re.compile(r"[؀-ۿ]")
# A left-to-right run: Latin words/numbers, possibly several separated by spaces
# (e.g. "Ad hoc"), so the whole run is put back in reading order at once.
LTR_RUN = re.compile(r"[A-Za-z0-9][A-Za-z0-9.\-/_:%&']*(?: [A-Za-z0-9][A-Za-z0-9.\-/_:%&']*)*")
MIRROR = str.maketrans("()[]{}<>", ")(][}{><")


def key(origin):
    return (round(origin[0], 1), round(origin[1], 1))


def learn_mapping(doc):
    """(font, glyph) -> most frequent non-space character it is mapped to."""
    seen = collections.defaultdict(collections.Counter)
    for page in doc:
        for span in page.get_texttrace():
            for uni, gid, _origin, _bbox in span["chars"]:
                if uni != 32 and gid >= 0:
                    seen[(span["font"], gid)][uni] += 1
    return {k: chr(c.most_common(1)[0][0]) for k, c in seen.items()}


MARK_FIRST = re.compile(r"(^|\s)([ً-ْ]+)(\S)")


def visual_to_logical(chars):
    """chars: [(ch, x0, x1)] on one visual line -> logical-order string."""
    chars = sorted(chars, key=lambda c: -(c[1] + c[2]) / 2)  # right to left
    s = "".join(ch for ch, _, _ in chars)
    if not ARABIC.search(s):
        return s[::-1]                     # a purely Latin line: read left to right
    s = LTR_RUN.sub(lambda m: m.group(0)[::-1], s)
    s = MARK_FIRST.sub(r"\1\3\2", s)       # a diacritic must follow its letter
    return s.translate(MIRROR)             # brackets are drawn mirrored in RTL text


def page_text(page, mapping):
    glyph_at = collections.defaultdict(list)
    for span in page.get_texttrace():
        for uni, gid, origin, _bbox in span["chars"]:
            glyph_at[key(origin)].append((span["font"], gid, uni))

    blanks = 0
    blocks_out = []
    for block in page.get_text("rawdict")["blocks"]:
        rows = []  # [baseline_y, [(ch, x0, x1), ...]]
        # all characters of the block in emission order, across spans and lines,
        # so that a ligature split over two spans or lines can still be paired up
        raw = [c for line in block.get("lines", []) for span in line["spans"] for c in span["chars"]]
        if True:
            if True:
                for j, c in enumerate(raw):
                    ch = c["c"]
                    # the glyph drawn at this point with this character (two glyphs
                    # can share an origin, e.g. a space and the letter after it)
                    cands = glyph_at.get(key(c["origin"]), [])
                    g = next((x for x in cands if x[2] == ord(ch)), None)
                    if ch == " " and g and g[1] in SPACE_GLYPHS and any(x[2] not in (32, -1) for x in cands):
                        continue                 # space drawn on top of a letter: not a word gap
                    if g and g[:2] in OVERRIDE:
                        ch = OVERRIDE[g[:2]]
                    elif ch == " " and g and g[1] not in SPACE_GLYPHS and g[1] >= 0:
                        fixed = MANUAL.get(g[:2]) or mapping.get(g[:2])
                        if fixed:
                            ch = fixed
                        else:
                            blanks += 1
                    if "" <= ch <= "":
                        ch = "•"                 # Symbol-font bullets
                    if not ch:
                        continue
                    x0, x1 = c["bbox"][0], c["bbox"][2]
                    if ch in ALEFS and x1 - x0 < 0.05:
                        # Zero-width alef of a lam-alef ligature; PyMuPDF emits it
                        # right before or right after its own lam. Sort it just
                        # after that lam (i.e. just left of the lam's centre).
                        for k in (j + 1, j - 1):
                            if 0 <= k < len(raw) and raw[k]["c"] == "ل":
                                lam = raw[k]["bbox"]
                                x0 = x1 = (lam[0] + lam[2]) / 2 - 0.001
                                break
                    y = c["origin"][1]
                    for row in rows:
                        if abs(row[0] - y) < 2.0:
                            row[1].append((ch, x0, x1))
                            break
                    else:
                        rows.append([y, [(ch, x0, x1)]])
        lines = []
        for _y, chars in sorted(rows, key=lambda r: r[0]):
            text = re.sub(r"[ \t]+", " ", visual_to_logical(chars)).strip()
            if text:
                lines.append(text)
        if lines:
            blocks_out.append("\n".join(lines))
    return "\n\n".join(blocks_out), blanks


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    doc = fitz.open(PDF)
    mapping = learn_mapping(doc)
    supplements = json.loads(SUPPLEMENTS.read_text(encoding="utf-8")) if SUPPLEMENTS.exists() else {}
    pages = []
    for i, page in enumerate(doc, start=1):
        text, blanks = page_text(page, mapping)
        if i in MANUAL_PAGES:
            text = text + "\n\n" + supplements.get(str(i), "")
        pages.append({"page": i, "text": text, "blank_glyphs": blanks,
                      "source": "text_layer+manual" if i in MANUAL_PAGES else "text_layer"})
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(pages, ensure_ascii=False, indent=1), encoding="utf-8")
    bad = [(p["page"], p["blank_glyphs"]) for p in pages
           if p["blank_glyphs"] and p["page"] not in MANUAL_PAGES]
    print(f"{len(pages)} pages -> {OUT}")
    print("unrestored glyphs outside manual pages:", sum(b for _, b in bad), bad[:20])


if __name__ == "__main__":
    main()
