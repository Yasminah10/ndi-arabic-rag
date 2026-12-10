"""Round-2 RQ2 report (supervisor's comments 1, 2, 4, 6): all numbers for the thesis/paper tables.

Reads results/rq2/eval_<system>_<model>_<set><suffix>.jsonl written by 08_rq2.py evaluate (default suffix: the Gemini
judge v2, "_gemini-3.8-flash-v2"). All sets are the 575 located questions (460 pool, 115 test).
Writes:
  results/RQ2_results_round2.md         every number, readable
  results/round2_tex/<table>.tex        table bodies for chapter 4 (rq2_main, rq2_template, rq2_source, rq1_gen)
  results/round2_tex/numbers.json       values quoted in the text (deltas, CIs, label shares, agreement)
Judge agreement: GPT-4.1 vs Gemini with the same judge prompt (v1) on the answer sets both judged, and Gemini v1 vs v2.
Run: python 16_round2_report.py [--suffix _gemini-3.8-flash-v2]
"""
import argparse
import collections
import json
import random
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "rq2"
TEX = ROOT / "results" / "round2_tex"
Q, G = "Qwen_Qwen2.5-3B-Instruct", "gpt-4.1-mini-2025-04-14"
MODELS = [(Q, "Qwen2.5-3B"), (G, "GPT-4.1-mini")]
SYSTEMS = [("base", "Base"), ("rag", "RAG"), ("ft", "LoRA fine-tuned"), ("ftrag", "LoRA + RAG")]
CONFIGS = [("rag", "Fixed / Hybrid E5 (selected)"), ("rag-adaptive_hybrid-e5_bge", "Adaptive / Hybrid E5"),
           ("rag-fixed_hybrid-bgem3_bge", "Fixed / Hybrid BGE-M3")]
SCORE = {"correct": 1.0, "partial": 0.5, "incorrect": 0.0}


def load(sname, model, split, suffix):
    p = OUT / f"eval_{sname}_{model}_{split}{suffix}.jsonl"
    return [json.loads(l) for l in open(p, encoding="utf-8")] if p.exists() else None


def fold_mean_sd(rows, m):
    by = collections.defaultdict(list)
    for x in rows:
        if m in x:
            by[x["fold"]].append(x[m])
    means = [statistics.mean(v) for _, v in sorted(by.items())]
    return (statistics.mean(means), statistics.stdev(means)) if len(means) > 1 else (None, None)


def mean(rows, m):
    v = [x[m] for x in rows if m in x]
    return statistics.mean(v) if v else None


def boot_ci(a, b, m="judge", n=10000, seed=42):
    """95% paired bootstrap CI of mean(b) - mean(a) over the questions both answered."""
    da, db = {x["qid"]: x[m] for x in a if m in x}, {x["qid"]: x[m] for x in b if m in x}
    ids = sorted(da.keys() & db.keys())
    d = [db[i] - da[i] for i in ids]
    rnd = random.Random(seed)
    sims = sorted(statistics.mean(rnd.choices(d, k=len(d))) for _ in range(n))
    return statistics.mean(d), sims[int(0.025 * n)], sims[int(0.975 * n) - 1]


def kappa(pairs, weighted=False):
    """Cohen's kappa for labels correct/partial/incorrect (linear weights if weighted)."""
    cats = ["incorrect", "partial", "correct"]
    k = len(cats)
    w = lambda i, j: 1 - abs(i - j) / (k - 1) if weighted else float(i == j)
    n = len(pairs)
    obs = sum(w(cats.index(a), cats.index(b)) for a, b in pairs) / n
    pa = collections.Counter(a for a, _ in pairs)
    pb = collections.Counter(b for _, b in pairs)
    exp = sum(w(i, j) * pa[cats[i]] / n * pb[cats[j]] / n for i in range(k) for j in range(k))
    return (obs - exp) / (1 - exp)


def f3(x):
    return "--" if x is None else f"{x:.3f}"


def pm(t):
    return "--" if t[0] is None else f"{t[0]:.3f}$\\pm${t[1]:.3f}"


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--suffix", default="_gemini-3.8-flash-v2")
    a = ap.parse_args()
    sfx = a.suffix
    TEX.mkdir(parents=True, exist_ok=True)
    num, md, missing = {}, ["# RQ2 round 2 results", "", f"Judge files: `*{sfx}.jsonl`", ""], []

    def get(sname, model, split):
        r = load(sname, model, split, sfx)
        if r is None:
            missing.append(f"{sname}/{model}/{split}")
        return r

    # --- main table (default prompt) and template table
    main_rows, tpl_rows, src_rows = [], [], []
    for model, mname in MODELS:
        for L in (main_rows, tpl_rows, src_rows):
            if L and L[-1] != r"\midrule":
                L.append(r"\midrule")
        for s, sname in SYSTEMS:
            if model == G and s.startswith("ft"):
                continue
            pool, test = get(s, model, "pool"), get(s, model, "test")
            tpool, ttest = get(s + "-tpl", model, "pool"), get(s + "-tpl", model, "test")
            rag = s in ("rag", "ftrag")
            if pool and test:
                cells = [pm(fold_mean_sd(pool, "F1")), pm(fold_mean_sd(pool, "judge")),
                         pm(fold_mean_sd(pool, "faithfulness")) if rag else "--",
                         f3(mean(test, "F1")), f3(mean(test, "judge")), f3(mean(test, "faithfulness")) if rag else "--"]
                main_rows.append(" & ".join([mname, sname] + cells) + r" \\")
                lab = collections.Counter(x["label"] for x in test if "label" in x)
                num[f"{model}|{s}|test_label_share"] = {k: lab[k] / len(test) for k in SCORE}
                num[f"{model}|{s}|test_words"] = statistics.mean(
                    len(v["answer"].split()) for k, v in json.load(open(OUT / f"gen_{s}_{model}.json", encoding="utf-8")).items()
                    if k in {x["qid"] for x in test})
                src = lambda x: "AI" if x["source"].startswith("ai") else x["source"]
                src_rows.append(" & ".join([mname, sname] + [f3(mean([x for x in test if src(x) == k], "judge"))
                                                              for k in ("human", "AI", "sdaia")]) + r" \\")
            if pool and test and tpool and ttest:
                dp = fold_mean_sd(pool, "judge")[0]
                tp = fold_mean_sd(tpool, "judge")[0]
                dt, tt = mean(test, "judge"), mean(ttest, "judge")
                tpl_rows.append(" & ".join([mname, sname, f3(dp), f3(tp), f"{tp - dp:+.3f}", f3(dt), f3(tt), f"{tt - dt:+.3f}"]) + r" \\")
                num[f"{model}|{s}|template_ci_test"] = boot_ci(test, ttest)
                if rag:
                    num[f"{model}|{s}|template_faith_test"] = (mean(test, "faithfulness"), mean(ttest, "faithfulness"))
        # key differences on the test set
        T = {s: get(s, model, "test") for s, _ in SYSTEMS if not (model == G and s.startswith("ft"))}
        for a_, b_ in (("base", "rag"), ("base", "ft"), ("rag", "ftrag"), ("ft", "ftrag")):
            if T.get(a_) and T.get(b_):
                num[f"{model}|{b_}-{a_}|ci_test"] = boot_ci(T[a_], T[b_])

    # --- RQ1 answer check: three reranked configurations, both generators
    gen_rows = []
    for model, mname in MODELS:
        if gen_rows and gen_rows[-1] != r"\midrule":
            gen_rows.append(r"\midrule")
        sel = get("rag", model, "test")
        for c, cname in CONFIGS:
            pool, test = get(c, model, "pool"), get(c, model, "test")
            if pool and test:
                gen_rows.append(" & ".join([mname, cname, pm(fold_mean_sd(pool, "F1")), pm(fold_mean_sd(pool, "judge")),
                                            pm(fold_mean_sd(pool, "faithfulness")), f3(mean(test, "F1")),
                                            f3(mean(test, "judge")), f3(mean(test, "faithfulness"))]) + r" \\")
                if c != "rag" and sel:
                    num[f"{model}|{c}-selected|ci_test"] = boot_ci(sel, test)
                    num[f"{model}|{c}-selected|ci_pool"] = boot_ci(get("rag", model, "pool"), pool)

    # --- judge agreement: GPT-4.1 vs Gemini v1 (same prompt), and Gemini v1 vs v2
    agree = {}
    for model, _ in MODELS:
        for s in ("base", "rag", "rag-adaptive_hybrid-e5_bge", "rag-fixed_hybrid-bgem3_bge", "base-tpl", "rag-tpl",
                  "ft", "ftrag", "ft-tpl", "ftrag-tpl"):
            for split in ("pool", "test"):
                f_gpt = OUT / f"judge_gpt-4.1-2025-04-14_{s}_{model}_{split}.json"
                f_gem = OUT / f"judge_gemini-3.8-flash_{s}_{model}_{split}.json"
                gem = json.loads(f_gem.read_text(encoding="utf-8")) if f_gem.exists() else {}
                v1 = {k.split("|")[-1]: v["label"] for k, v in gem.items() if k.startswith("judge|")}
                v2 = {k.split("|")[-1]: v["label"] for k, v in gem.items() if k.startswith("judge2|")}
                # GPT-4.1 judged the fine-tuned answers of round 1, which were regenerated: not comparable
                if f_gpt.exists() and not s.startswith("ft"):
                    gpt = {k.split("|")[-1]: v["label"] for k, v in json.loads(f_gpt.read_text(encoding="utf-8")).items()
                           if k.startswith("judge|")}
                    agree.setdefault("gpt41_vs_gemini_v1", []).extend((gpt[i], v1[i]) for i in gpt.keys() & v1.keys())
                agree.setdefault("gemini_v1_vs_v2", []).extend((v1[i], v2[i]) for i in v1.keys() & v2.keys())
    for name, pairs in agree.items():
        pairs = [(x, y) for x, y in pairs if x in SCORE and y in SCORE]
        if pairs:
            num[f"agreement|{name}"] = {"n": len(pairs), "exact": sum(x == y for x, y in pairs) / len(pairs),
                                        "kappa": kappa(pairs), "kappa_linear": kappa(pairs, True),
                                        "mean_first": statistics.mean(SCORE[x] for x, _ in pairs),
                                        "mean_second": statistics.mean(SCORE[y] for _, y in pairs)}

    for name, rows in (("rq2_main", main_rows), ("rq2_template", tpl_rows), ("rq2_source", src_rows), ("rq1_gen", gen_rows)):
        (TEX / f"{name}.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")
        md += [f"## {name}", "", "```", *rows, "```", ""]
    (TEX / "numbers.json").write_text(json.dumps(num, indent=1), encoding="utf-8")
    md += ["## numbers", "", "```", json.dumps(num, indent=1), "```"]
    if missing:
        md += ["", "## missing eval files", *sorted(set(missing))]
    (ROOT / "results" / "RQ2_results_round2.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
