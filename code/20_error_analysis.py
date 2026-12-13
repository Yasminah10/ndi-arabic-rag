"""Error analysis of the RAG answers (selected RQ1 configuration), from the Gemini judge's one-sentence reasons.

For every RAG answer not judged correct, the reason is tagged by keyword rules (several tags possible):
  no_code      - the answer does not name the standard code (or any of its specification codes)
  wrong_std    - the answer names or answers about a different standard
  level        - the maturity level is wrong or missing
  incomplete   - part of the required content (items, evidence, details) is missing
  different    - a different requirement or evidence is given / contradicts the reference
  no_answer    - the answer says the passages do not contain the answer, or does not answer
and joined with retrieval: whether a passage of the correct standard was among the five passed to the generator.
Run: python 20_error_analysis.py  ->  results/error_analysis.json
"""
import collections
import json
import re
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parent
RQ2 = ROOT / "results" / "rq2"

retrieved = {r["qid"]: r["R@5"] for r in map(json.loads, open(ROOT / "results" / "rq1_rerank_per_question.jsonl", encoding="utf-8"))
             if r["chunking"] == "fixed" and r["retriever"] == "hybrid-e5"}

CODE = r"(رمز|رموز)\s*(المعيار|المواصف)"
RULES = {
    "no_code": lambda t: re.search(r"(لم\s*(ت|ي)ذكر|أغفل|دون\s*ذكر|إغفال|غياب|لا\s*تذكر|عدم\s*ذكر|خلوها)[^.،]*" + CODE, t)
                         or re.search(CODE + r"[^.،]*(غائب|مفقود)", t),
    "wrong_std": lambda t: re.search(r"معيار[اًا]*\s*(خاطئ|مختلف|آخر)|معايير\s*(أخرى|مختلفة)|[A-Z]{2,4}\.MQ\.\d+\s*بدلاً|بدلاً\s*من\s*[A-Z]{2,4}\.MQ", t),
    "level": lambda t: re.search(r"مستو[ىي]\s*(ال)?نضج[^.،]*(خاطئ|مختلف|بدلاً|لم\s*(ت|ي)ذكر|أغفل)|(خاطئ|أغفل|لم\s*تذكر)[^.،]*مستو[ىي]\s*(ال)?نضج", t),
    "no_answer": lambda t: re.search(r"لا\s*تجيب|لم\s*تجب|لا\s*تتضمن|لم\s*تتضمن\s*النصوص|رفض|تعذر|لا\s*تحتوي\s*النصوص|عدم\s*توفر", t),
    "different": lambda t: re.search(r"مختلف|بدلاً\s*من|تناقض|خلطت|عامة?\b|عاماً", t),
    "incomplete": lambda t: re.search(r"أغفل|إغفال|لم\s*(ت|ي)ذكر|نقص|ناقص|تفتقر|لم\s*تشمل|جزئي|بعض", t),
}


def analyse(system, model):
    tags, n_fail, n_all, miss = collections.Counter(), 0, 0, collections.Counter()
    examples = collections.defaultdict(list)
    for split in ("pool", "test"):
        j = json.loads((RQ2 / f"judge_gemini-3.8-flash_{system}_{model}_{split}.json").read_text(encoding="utf-8"))
        for k, v in j.items():
            if not k.startswith("judge2|"):
                continue
            n_all += 1
            qid = k.split("|")[-1]
            if v.get("label") == "correct":
                continue
            n_fail += 1
            t = v.get("reason", "")
            hit = [name for name, f in RULES.items() if f(t)] or ["other"]
            for h in hit:
                tags[h] += 1
                if len(examples[h]) < 3:
                    examples[h].append((qid, v.get("label"), t))
            miss["retrieval_missed" if retrieved.get(qid) == 0.0 else "retrieval_found"] += 1
    return {"answers": n_all, "not_correct": n_fail, "tags": dict(tags), "retrieval": dict(miss), "examples": examples}


def main():
    out = {}
    for system in ("rag", "rag-tpl2"):
        for model in ("Qwen_Qwen2.5-3B-Instruct", "gpt-4.1-mini-2025-04-14"):
            if not (RQ2 / f"judge_gemini-3.8-flash_{system}_{model}_test.json").exists():
                continue
            r = analyse(system, model)
            out[f"{system}|{model}"] = r
            share = {k: round(v / r["not_correct"], 3) for k, v in sorted(r["tags"].items(), key=lambda x: -x[1])}
            print(f"\n{system} {model}: {r['not_correct']}/{r['answers']} not correct; retrieval {r['retrieval']}")
            print("  ", share)
    (ROOT / "results" / "error_analysis.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
