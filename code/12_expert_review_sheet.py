"""RQ3: build the expert-review rating sheet (thesis, Section Expert Review).

Sample: 40 held-out test questions labelled with one NDI standard, stratified by source
(proportional) and spread across domains, answered by the best system (GPT-4.1-mini + RAG with the
selected RQ1 configuration). Reviewers see the question, the system's answer, the retrieved NDI
passages and the standard code; they do NOT see the reference answer or the LLM judge's label.

Output: results/rq3/expert_review_sheet.xlsx (copy it once per reviewer) and
        results/rq3/sample_ids.json (fixed sample, seed 42).
"""
import json
import random
from collections import defaultdict
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "rq3"
N, SEED = 40, 42
MODEL = "gpt-4.1-mini-2025-04-14"


def sample(questions):
    pool = [q for q in questions if q["split"] == "test" and q["relevance"]["type"] == "standard"]
    by_src = defaultdict(list)
    for q in pool:
        by_src[q["source"]].append(q)
    rng = random.Random(SEED)
    quota = {s: round(N * len(v) / len(pool)) for s, v in by_src.items()}
    while sum(quota.values()) != N:                       # fix rounding
        s = max(by_src, key=lambda k: len(by_src[k]) / len(pool) * N - quota[k])
        quota[s] += 1 if sum(quota.values()) < N else -1
    picked = []
    for s, qs in by_src.items():
        by_dom = defaultdict(list)
        for q in qs:
            by_dom[q["code"].split(".")[0]].append(q)
        for v in by_dom.values():
            rng.shuffle(v)
        doms = sorted(by_dom)
        rng.shuffle(doms)
        take = []
        while len(take) < quota[s]:                         # round-robin over domains
            for d in doms:
                if by_dom[d] and len(take) < quota[s]:
                    take.append(by_dom[d].pop())
        picked += take
    return sorted(picked, key=lambda q: q["id"])


def main():
    questions = json.loads((ROOT / "data" / "questions.json").read_text(encoding="utf-8"))
    gen = json.loads((ROOT / "results" / "rq2" / f"gen_rag_{MODEL}.json").read_text(encoding="utf-8"))
    ctx = json.loads((ROOT / "data" / "rq2_contexts.json").read_text(encoding="utf-8"))["contexts"]
    picked = sample(questions)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "sample_ids.json").write_text(json.dumps([q["id"] for q in picked], indent=1), encoding="utf-8")

    wb = Workbook()
    ins = wb.active
    ins.title = "Instructions"
    lines = [
        "NDI assistant - expert review",
        "",
        "Please rate each answer on the 'Ratings' sheet. Work alone; do not discuss ratings with other reviewers.",
        "For each row you see the question, the assistant's answer, and the NDI passages the assistant retrieved.",
        "Judge the answer against the official NDI (v1.1). Give each criterion a score from 1 to 5 (see 'Rubric').",
        "Use 2 and 4 for answers between the described anchors. Add a short comment where useful (errors, missing items).",
        "Fill in your name/ID and years of NDI experience at the top of the Ratings sheet.",
    ]
    for l in lines:
        ins.append([l])
    ins["A1"].font = Font(bold=True, size=14)
    ins.column_dimensions["A"].width = 120

    rub = wb.create_sheet("Rubric")
    rub.append(["Criterion", "1 (Poor)", "3 (Acceptable)", "5 (Excellent)"])
    rub.append(["Correctness", "Contradicts the NDI or cites the wrong standard or maturity level",
                "Broadly consistent with the NDI but contains a minor inaccuracy",
                "Fully consistent with the cited NDI standard and maturity level"])
    rub.append(["Completeness", "Misses most of what the question asks",
                "Covers the main requirement but omits some relevant details or evidence",
                "Covers all requirements and evidence the question calls for"])
    rub.append(["Usefulness", "Could not be acted on by a compliance officer",
                "Useful as a starting point but needs further checking",
                "Could be used directly to prepare for an NDI assessment"])
    for c in rub[1]:
        c.font = Font(bold=True)
    for col, w in zip("ABCD", (16, 45, 45, 45)):
        rub.column_dimensions[col].width = w
    for row in rub.iter_rows():
        for c in row:
            c.alignment = Alignment(wrap_text=True, vertical="top")

    ws = wb.create_sheet("Ratings")
    ws.append(["Reviewer name/ID:", "", "Years of NDI/NDMO experience:", ""])
    ws.append([])
    head = ["#", "Item ID", "Standard", "Question", "Assistant's answer", "Retrieved NDI passages",
            "Correctness (1-5)", "Completeness (1-5)", "Usefulness (1-5)", "Comment"]
    ws.append(head)
    for i, q in enumerate(picked, 1):
        passages = "\n\n".join(f"[{k + 1}] {t}" for k, t in enumerate(ctx[q["id"]]["texts"]))
        ws.append([i, f"R{i:02d}", q["code"], q["query"], gen[q["id"]]["answer"], passages, None, None, None, None])
    for c in ws[3]:
        c.font = Font(bold=True)
    ws["A1"].font = ws["C1"].font = Font(bold=True)
    for col, w in zip("ABCDEFGHIJ", (4, 8, 11, 40, 60, 80, 13, 14, 12, 40)):
        ws.column_dimensions[col].width = w
    fill = PatternFill("solid", fgColor="FFF2CC")
    dv = DataValidation(type="whole", operator="between", formula1="1", formula2="5", allow_blank=True,
                        showErrorMessage=True, errorTitle="Score", error="Enter a whole number from 1 to 5.")
    ws.add_data_validation(dv)
    for r in range(4, 4 + len(picked)):
        for col in "GHI":
            ws[f"{col}{r}"].fill = fill
            dv.add(f"{col}{r}")
        ws[f"J{r}"].fill = fill
        for c in ws[r]:
            c.alignment = Alignment(wrap_text=True, vertical="top", readingOrder=2 if c.column_letter in "DEF" else 0)
        ws.row_dimensions[r].height = 220
    ws.freeze_panes = "D4"
    wb.active = wb.index(ins)
    wb.save(OUT / "expert_review_sheet.xlsx")

    # key kept separately (not for reviewers): item number -> question id
    key = {f"R{i:02d}": q["id"] for i, q in enumerate(picked, 1)}
    (OUT / "sample_key.json").write_text(json.dumps(key, indent=1), encoding="utf-8")
    from collections import Counter
    print("sample:", len(picked), dict(Counter(q["source"] for q in picked)))
    print("domains:", dict(Counter(q["code"].split(".")[0] for q in picked)))


if __name__ == "__main__":
    main()
