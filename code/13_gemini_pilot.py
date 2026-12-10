"""Pilot for the Gemini judge (supervisor's comment 6): 30 calls on 10 test questions (Qwen RAG answers),
using exactly the judge / claims / verify prompts of 08_rq2.py, to measure token use and check the output format.
Run (GEMINI_API_KEY set): python 13_gemini_pilot.py [model]   -> results/rq2/gemini_pilot.json
"""
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent
sys.argv = sys.argv[:2]
spec = importlib.util.spec_from_file_location("q", ROOT / "08_rq2.py")
q8 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(q8)
MODEL = sys.argv[1] if len(sys.argv) > 1 else "gemini-3.8-flash"
KEY = os.environ["GEMINI_API_KEY"]


def call(prompt):
    t = time.time()
    r = httpx.post(f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent",
                   headers={"x-goog-api-key": KEY, "Content-Type": "application/json"},
                   json={"contents": [{"role": "user", "parts": [{"text": prompt}]}],
                         "generationConfig": {"temperature": 0, "responseMimeType": "application/json",
                                              "thinkingConfig": {"thinkingLevel": os.environ.get("GEMINI_THINKING", "low")}}},
                   timeout=180)
    r.raise_for_status()
    d = r.json()
    parts = d["candidates"][0]["content"]["parts"]
    text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
    return json.loads(text), d.get("usageMetadata", {}), round(time.time() - t, 1)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    qs = q8.select_set(q8.questions(), "test")[:10]
    gen = json.loads((q8.OUT / "gen_rag_Qwen_Qwen2.5-3B-Instruct.json").read_text(encoding="utf-8"))
    ctx = json.loads((q8.DATA / "rq2_contexts.json").read_text(encoding="utf-8"))["contexts"]
    old = json.loads((q8.OUT / "judge_gpt-4.1-2025-04-14_rag_Qwen_Qwen2.5-3B-Instruct_test.json").read_text(encoding="utf-8"))
    log = []
    for q in qs:
        a = gen[q["id"]]["answer"]
        j, u1, s1 = call(q8.JUDGE_PROMPT.format(code=q["code"], question=q["query"], reference=q["answer"], answer=a))
        c, u2, s2 = call(q8.CLAIMS_PROMPT.format(question=q["query"], answer=a))
        st = c.get("statements", [])
        v, u3, s3 = call(q8.VERIFY_PROMPT.format(context=q8.context_text(ctx[q["id"]]["texts"]),
                                                 statements="\n".join(f"{k + 1}. {x}" for k, x in enumerate(st))))
        gpt = old.get(f"judge|rag|Qwen_Qwen2.5-3B-Instruct|{q['id']}", {}).get("label")
        log.append({"qid": q["id"], "gemini_label": j.get("label"), "gpt41_label": gpt,
                    "n_statements": len(st), "n_verdicts": len(v.get("verdicts", [])),
                    "usage": [u1, u2, u3], "seconds": [s1, s2, s3]})
        print(q["id"], "gemini:", j.get("label"), "| gpt-4.1:", gpt, "| statements", len(st), "verdicts", len(v.get("verdicts", [])))
    (q8.OUT / f"gemini_pilot_{os.environ.get('GEMINI_THINKING', 'low')}.json").write_text(json.dumps(log, ensure_ascii=False, indent=1), encoding="utf-8")

    def tot(k, i=None):
        return sum((x["usage"][i] if i is not None else u).get(k, 0) for x in log for u in ([x["usage"][i]] if i is not None else x["usage"]))
    for name, i in (("judge", 0), ("claims", 1), ("verify", 2)):
        n = len(log)
        print(f"{name:6s} per call: input {tot('promptTokenCount', i) / n:.0f}, output {tot('candidatesTokenCount', i) / n:.0f}, "
              f"thinking {tot('thoughtsTokenCount', i) / n:.0f}")
    agree = sum(x["gemini_label"] == x["gpt41_label"] for x in log)
    print(f"label agreement with GPT-4.1 on these 10: {agree}/10")


if __name__ == "__main__":
    main()
