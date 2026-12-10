"""Agreement of the GPT-4.1 judge (v2 prompt) with the Gemini judge (v2 prompt), and the main comparisons under both judges.
Only the 575 evaluated questions (those in the Gemini files) are used.
Run: python 21_judge_agreement_v2.py  ->  results/judge_agreement_v2.json
"""
import json
import random
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parent
RQ2 = ROOT / "results" / "rq2"
Q, G = "Qwen_Qwen2.5-3B-Instruct", "gpt-4.1-mini-2025-04-14"
J = {"gemini": "gemini-3.8-flash-v2", "gpt41": "gpt-4.1-2025-04-14-v2"}


def load(system, model, split, judge):
    f = RQ2 / f"eval_{system}_{model}_{split}_{J[judge]}.jsonl"
    if not f.exists():
        return None
    return {r["qid"]: r for r in map(json.loads, open(f, encoding="utf-8"))}


def both(system, model, splits=("pool", "test")):
    """{qid: (gemini_score, gpt41_score, label_g, label_o)} over the given splits, or None if a file is missing."""
    out = {}
    for sp in splits:
        g, o = load(system, model, sp, "gemini"), load(system, model, sp, "gpt41")
        if g is None or o is None:
            return None
        for q in g:
            if q in o and o[q].get("label") is not None and g[q].get("label") is not None:
                out[q] = (g[q]["judge"], o[q]["judge"], g[q]["label"], o[q]["label"])
    return out


def kappa(a, b):
    labs = sorted(set(a) | set(b))
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((a.count(l) / n) * (b.count(l) / n) for l in labs)
    return po, (po - pe) / (1 - pe) if pe < 1 else 1.0


def boot(d1, d2, idx, B=10000, seed=0):
    """paired bootstrap CI of mean(d1 - d2) over the common qids."""
    qs = [q for q in d1 if q in d2]
    diff = [d1[q][idx] - d2[q][idx] for q in qs]
    rng = random.Random(seed)
    n = len(diff)
    ms = sorted(sum(diff[rng.randrange(n)] for _ in range(n)) / n for _ in range(B))
    return round(sum(diff) / n, 3), [round(ms[int(0.025 * B)], 3), round(ms[int(0.975 * B)], 3)], n


def main():
    systems = [(s, m) for m in (Q,) for s in ("base", "rag", "ft", "ftrag", "base-tpl", "rag-tpl", "ft-tpl", "ftrag-tpl")]
    systems += [(s, G) for s in ("base", "rag", "base-tpl", "rag-tpl")]
    systems += [(s, m) for m in (Q, G) for s in ("rag-adaptive_hybrid-e5_bge", "rag-fixed_hybrid-bgem3_bge")]
    res = {"per_system": {}, "comparisons": {}}
    all_g, all_o = [], []
    print(f"{'system':42s} {'splits':9s} {'n':>4s} {'gemini':>7s} {'gpt41':>7s} {'agree':>6s} {'kappa':>6s}")
    data = {}
    for s, m in systems:
        for splits in (("pool", "test"), ("test",)):
            d = both(s, m, splits)
            if d is not None:
                break
        if d is None:
            continue
        data[(s, m)] = (d, splits)
        lg, lo = [v[2] for v in d.values()], [v[3] for v in d.values()]
        if splits == ("pool", "test"):
            all_g += lg; all_o += lo
        po, k = kappa(lg, lo)
        mg = sum(v[0] for v in d.values()) / len(d); mo = sum(v[1] for v in d.values()) / len(d)
        res["per_system"][f"{s}|{m}"] = dict(splits="+".join(splits), n=len(d), gemini=round(mg, 3), gpt41=round(mo, 3), agree=round(po, 3), kappa=round(k, 3))
        print(f"{s+' '+m[:4]:42s} {'+'.join(splits):9s} {len(d):4d} {mg:7.3f} {mo:7.3f} {po:6.3f} {k:6.3f}")
    po, k = kappa(all_g, all_o)
    res["overall_pool_test"] = dict(n=len(all_g), agree=round(po, 3), kappa=round(k, 3))
    print(f"\nOverall (systems with pool+test): n={len(all_g)} agree={po:.3f} kappa={k:.3f}")

    comps = [("Qwen RAG - base", ("rag", Q), ("base", Q)), ("GPT RAG - base", ("rag", G), ("base", G)),
             ("FT - base", ("ft", Q), ("base", Q)), ("FT+RAG - RAG", ("ftrag", Q), ("rag", Q)),
             ("Qwen RAG - GPT base", ("rag", Q), ("base", G)), ("GPT RAG - Qwen RAG", ("rag", G), ("rag", Q)),
             ("Template, Qwen base", ("base-tpl", Q), ("base", Q)), ("Template, Qwen RAG", ("rag-tpl", Q), ("rag", Q)),
             ("Template, FT", ("ft-tpl", Q), ("ft", Q)), ("Template, FT+RAG", ("ftrag-tpl", Q), ("ftrag", Q)),
             ("Template, GPT base", ("base-tpl", G), ("base", G)), ("Template, GPT RAG", ("rag-tpl", G), ("rag", G))]
    print(f"\n{'comparison':24s} {'n':>4s}  {'Gemini diff [CI]':24s} {'GPT-4.1 diff [CI]':24s}")
    for name, a, b in comps:
        if a not in data or b not in data:
            continue
        da, db = data[a][0], data[b][0]
        g = boot(da, db, 0); o = boot(da, db, 1)
        res["comparisons"][name] = dict(n=g[2], gemini=g[:2], gpt41=o[:2])
        print(f"{name:24s} {g[2]:4d}  {g[0]:+.3f} {str(g[1]):16s} {o[0]:+.3f} {str(o[1]):16s}")
    (ROOT / "results" / "judge_agreement_v2.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
