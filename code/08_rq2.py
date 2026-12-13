"""Step 8: RQ2 - base model vs RAG vs fine-tuned vs fine-tuned + RAG (thesis, RQ2).

Nothing here runs without an OpenAI API key in the environment (OPENAI_API_KEY), and
every API result is cached under results/rq2/, so a run can be stopped and resumed.
Model names are always passed on the command line; none are assumed.

Subcommands
  contexts                      retrieve the top-5 chunks of the selected RQ1 configuration
                                for all 592 questions -> data/rq2_contexts.json (no API)
  build-ft                      fine-tuning files per fold + full pool -> data/ft/*.jsonl (no API)
  estimate --price-in X --price-out Y   token counts and cost (prices in USD per 1M tokens)
  finetune --base-model M --fold 1..5|full      upload files and start a fine-tuning job
  ft-status                     refresh job states and record fine-tuned model ids
  generate --system base|rag|ft|ftrag --model M --set pool|test|fold1..fold5
  evaluate --system ... --model M --set ... --judge-model J    F1, LLM judge, faithfulness

--config chunking/retriever/reranker (contexts, generate, evaluate) runs another RQ1
configuration (thesis: faithfulness and F1 for the three best RQ1 configurations); its files
get a suffix (rq2_contexts_<tag>.json, system name 'rag-<tag>'), so the selected-configuration
results are never overwritten.

Questions are always sent in their stripped form (standard codes removed); the
reference answers are unchanged (thesis, RQ1 design).
"""
import argparse
import csv
import importlib.util
import json
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA, RES = ROOT / "data", ROOT / "results"
OUT = RES / "rq2"

_spec = importlib.util.spec_from_file_location("r", ROOT / "05_retrieval.py")
r = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(r)

SYSTEM = ("أنت مساعد خبير في المؤشر الوطني للبيانات \"نضيء\" الصادر عن الهيئة السعودية للبيانات "
          "والذكاء الاصطناعي (سدايا). أجب عن أسئلة الامتثال باللغة العربية إجابة دقيقة وموجزة، "
          "واذكر المعيار ومستوى النضج المعنيين عند الحاجة.")
RAG_INSTRUCTION = ("أجب عن السؤال اعتماداً فقط على النصوص التالية من وثيقة المؤشر الوطني للبيانات. "
                   "إذا لم تتضمن النصوص الإجابة فقل ذلك صراحة.")
# Output template (supervisor's comment 4): appended to the system prompt when --prompt template is used.
TEMPLATE = ("اكتب الإجابة بالصيغة التالية:\n"
            "المعيار: رمز المعيار واسمه\n"
            "مستوى النضج: المستوى المعني، أو «غير محدد» إن لم يحدده السؤال\n"
            "المتطلب: ما يجب على الجهة القيام به\n"
            "الأدلة المطلوبة: الوثائق أو الأدلة المطلوبة، إن وُجدت")
# Template v2 (follow-up, designed from the error analysis): the template answers often named a wrong standard
# copied from a passage of another standard. v2 labels every passage with the standard(s) of its chunk and tells
# the model to take the code from the passage that answers the question, or to write "not specified".
TEMPLATE2 = ("اكتب الإجابة بالصيغة التالية:\n"
             "المعيار: رمز المعيار واسمه كما يرد في النص الذي يجيب عن السؤال\n"
             "مستوى النضج: المستوى المعني، أو «غير محدد» إن لم يحدده السؤال\n"
             "المتطلب: ما يجب على الجهة القيام به\n"
             "الأدلة المطلوبة: الوثائق أو الأدلة المطلوبة، إن وُجدت\n\n"
             "كل نص مسبوق برمز المعيار الذي ينتمي إليه، وقد تنتمي النصوص إلى معايير مختلفة. "
             "اختر المعيار الذي يجيب نصه عن السؤال، ولا تذكر رمز معيار لا يرد في النصوص. "
             "إن لم تتمكن من تحديد المعيار فاكتب «غير محدد».")
# Template v3: answer first, then the structured fields; the standard line is dropped when the model is not sure,
# so that an uncertain answer keeps its content instead of committing to a wrong code.
TEMPLATE3 = ("ابدأ بإجابة مباشرة عن السؤال في جملة أو جملتين، ثم اذكر التفاصيل بالصيغة التالية:\n"
             "المعيار: رمز المعيار واسمه كما يرد في النص الذي يجيب عن السؤال\n"
             "مستوى النضج: المستوى المعني، إن حدده السؤال\n"
             "المتطلب: ما يجب على الجهة القيام به، بالتفصيل الوارد في النصوص\n"
             "الأدلة المطلوبة: الوثائق أو الأدلة المطلوبة، إن وُجدت\n\n"
             "كل نص مسبوق برمز المعيار الذي ينتمي إليه، وقد تنتمي النصوص إلى معايير مختلفة. "
             "لا تذكر رمز معيار إلا إذا كان النص الذي يحمل هذا الرمز يجيب عن السؤال مباشرة، "
             "وإن لم تتأكد من المعيار فاحذف سطر المعيار واكتفِ بالمتطلب والأدلة.")
PROMPT_SUFFIX = {"default": "", "template": "-tpl", "template2": "-tpl2", "template3": "-tpl3", "labels": "-lab"}
JUDGE_PROMPT = """أنت مقيّم لإجابات أسئلة الامتثال للمؤشر الوطني للبيانات "نضيء".
قارن الإجابة المولّدة بالإجابة المرجعية، مع مراعاة المعيار المعني ({code}).

السؤال: {question}
الإجابة المرجعية: {reference}
الإجابة المولّدة: {answer}

صنّف الإجابة المولّدة:
- correct: تذكر المتطلب والمعيار ومستوى النضج نفسه الوارد في الإجابة المرجعية دون تناقض معها.
- partial: متسقة مع الإجابة المرجعية لكنها تغفل جزءاً من المحتوى المطلوب أو تذكر مستوى نضج خاطئاً.
- incorrect: تناقض الإجابة المرجعية أو تذكر معياراً خاطئاً أو لا تجيب عن السؤال.

أعد JSON فقط بالشكل: {{"label": "correct|partial|incorrect", "reason": "جملة واحدة"}}"""
# Judge v2: the NDI cites specification codes (e.g. DG.4.4) inside a standard (e.g. DG.MQ.3); naming one of them is
# naming the right standard. v2 lists them for the judge; otherwise identical to JUDGE_PROMPT.
JUDGE_PROMPT_V2 = JUDGE_PROMPT.replace(
    "مع مراعاة المعيار المعني ({code}).",
    "مع مراعاة المعيار المعني ({code}).\n"
    "رموز المواصفات الواردة ضمن هذا المعيار في وثيقة المؤشر: {specs}. "
    "ذِكر رمز المعيار أو أيٍّ من رموز مواصفاته يُعدّ ذكراً للمعيار الصحيح.")
assert JUDGE_PROMPT_V2 != JUDGE_PROMPT


def spec_codes(code, _cache={}):
    """Specification codes (X.n.m) that appear in the NDI text of a standard (X.MQ.n) or of a domain (X)."""
    if not _cache:
        idx = {}
        for p in json.loads((DATA / "ndi_passages.json").read_text(encoding="utf-8")):
            for s in set(re.findall(r"\b([A-Z]{2,5}\.\d+\.\d+)\b", p["text"])):
                for c in p["codes"]:
                    idx.setdefault(c, set()).add(s)
        _cache.update(idx)
    if ".MQ." in code:
        found = _cache.get(code, set())
    else:   # domain-level label: every specification of that domain
        found = {s for v in _cache.values() for s in v if s.split(".")[0] == code}
    key = lambda s: [int(x) if x.isdigit() else x for x in s.split(".")]
    return "، ".join(sorted(found, key=key)) or "لا توجد"


CLAIMS_PROMPT = """قسّم الإجابة التالية إلى عبارات مستقلة قصيرة، كل منها تتضمن معلومة واحدة.
السؤال: {question}
الإجابة: {answer}
أعد JSON فقط: {{"statements": ["...", "..."]}}"""
VERIFY_PROMPT = """النص المرجعي:
{context}

لكل عبارة من العبارات التالية، حدّد هل يمكن استنتاجها مباشرة من النص المرجعي أعلاه (1) أم لا (0).
العبارات:
{statements}
أعد JSON فقط: {{"verdicts": [1, 0, ...]}} بالترتيب نفسه."""
SCORES = {"correct": 1.0, "partial": 0.5, "incorrect": 0.0}


# ---------------------------------------------------------------- helpers
def questions():
    return json.loads((DATA / "questions.json").read_text(encoding="utf-8"))


def select_set(qs, name):
    # The 17 general questions have no location in the NDI and are left out of both RQs, so RQ1 and RQ2
    # use the same 575 questions (460 pool, 115 test) (supervisor's comment 1).
    qs = [q for q in qs if q["relevance"]["type"] != "excluded"]
    if name == "pool":
        return [q for q in qs if q["split"] == "train_pool"]
    if name == "test":
        return [q for q in qs if q["split"] == "test"]
    if name.startswith("fold"):
        return [q for q in qs if q["split"] == "train_pool" and q["fold"] == int(name[4:])]
    raise SystemExit(f"unknown set {name}")


def client():
    if not os.environ.get("OPENAI_API_KEY"):
        raise SystemExit("Set OPENAI_API_KEY in your environment first (do not paste it into code).")
    from openai import OpenAI
    return OpenAI()


import threading
_USAGE_LOCK = threading.Lock()


def gemini_json(model, prompt):
    """One Gemini call (REST), temperature 0, JSON output. The key is sent in a header, never in the URL."""
    import httpx
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        raise SystemExit("Set GEMINI_API_KEY in your environment first (do not paste it into code).")
    r = httpx.post(f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                   headers={"x-goog-api-key": key, "Content-Type": "application/json"},
                   json={"contents": [{"role": "user", "parts": [{"text": prompt}]}],
                         "generationConfig": {"temperature": 0, "responseMimeType": "application/json",
                                              "thinkingConfig": {"thinkingLevel": os.environ.get("GEMINI_THINKING", "low")}}},
                   timeout=180)
    if r.status_code == 429 and "PerDay" in r.text:   # daily request quota: stop, do not retry
        raise SystemExit("DAILY_QUOTA: Gemini daily request limit reached; rerun after the reset.")
    r.raise_for_status()
    d = r.json()
    u = d.get("usageMetadata", {})
    with _USAGE_LOCK, open(OUT / "logs" / "gemini_usage.jsonl", "a", encoding="utf-8") as f:   # cost tracking
        f.write(json.dumps({"model": model, "in": u.get("promptTokenCount", 0),
                            "out": u.get("candidatesTokenCount", 0), "think": u.get("thoughtsTokenCount", 0)}) + "\n")
    parts = d["candidates"][0]["content"]["parts"]
    text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
    return json.loads(text)


def chat_json(cl, model, prompt, cache, key):
    if key in cache:
        return cache[key]
    for attempt in range(6):
        try:
            if model.startswith("gemini"):
                out = gemini_json(model, prompt)
            else:
                resp = cl.chat.completions.create(model=model, temperature=0,
                                                  response_format={"type": "json_object"},
                                                  messages=[{"role": "user", "content": prompt}])
                out = json.loads(resp.choices[0].message.content)
                u = resp.usage
                with _USAGE_LOCK, open(OUT / "logs" / "openai_usage.jsonl", "a", encoding="utf-8") as f:
                    f.write(json.dumps({"model": model, "in": u.prompt_tokens, "out": u.completion_tokens}) + "\n")
            cache[key] = out
            return out
        except SystemExit:
            raise
        except Exception as e:  # rate limits, transient errors, malformed JSON
            if attempt == 5:
                raise
            print("  retry after error:", type(e).__name__, flush=True)
            time.sleep(2 ** attempt * 5)


def load_cache(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def save_cache(path, cache):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cache, ensure_ascii=False, indent=1), encoding="utf-8")


def cfg_tag(args):
    c = getattr(args, "config", None)
    return re.sub(r"[^A-Za-z0-9.-]", "_", c.replace("/", "_")) if c else ""


def contexts_path(args):
    t = cfg_tag(args)
    return DATA / (f"rq2_contexts_{t}.json" if t else "rq2_contexts.json")


def sys_name(args):
    t = cfg_tag(args)
    name = f"{args.system}-{t}" if t else args.system
    return name + PROMPT_SUFFIX[getattr(args, "prompt", "default")]


def selected_config():
    rows = []
    for f in ("rq1_summary.csv", "rq1_rerank_summary.csv"):
        p = RES / f
        if p.exists():
            rows += [x for x in csv.DictReader(open(p, encoding="utf-8")) if x["split"] == "train_pool"]
    rows.sort(key=lambda x: (-float(x["R@5"]), -float(x["MRR@10"])))
    return rows[0]["chunking"], rows[0]["retriever"], rows[0]["reranker"]


def messages(system, q, context=None, template=False):
    """template: False/"default", True/"template", "template2" or "labels" (labels: default prompt, labelled passages)."""
    prompt = {False: "default", True: "template"}.get(template, template)
    extra = {"template": TEMPLATE, "template2": TEMPLATE2, "template3": TEMPLATE3}.get(prompt)
    msgs = [{"role": "system", "content": SYSTEM + ("\n\n" + extra if extra else "")}]
    if system in ("rag", "ftrag"):
        msgs.append({"role": "user", "content": f"{RAG_INSTRUCTION}\n\n{context}\n\nالسؤال: {q['query']}"})
    else:
        msgs.append({"role": "user", "content": q["query"]})
    return msgs


def context_text(chunk_texts, labels=None):
    if labels:
        return "\n\n".join(f"[{i + 1}] ({l}) {t}" for i, (l, t) in enumerate(zip(labels, chunk_texts)))
    return "\n\n".join(f"[{i + 1}] {t}" for i, t in enumerate(chunk_texts))


def chunk_labels(args, chunk_ids, _cache={}):
    """Standard code(s) of each retrieved chunk, from the structure tags (Stage 1), for the labelled prompts."""
    chunking = (args.config.split("/")[0] if getattr(args, "config", None) else selected_config()[0])
    if chunking not in _cache:
        _cache[chunking] = json.loads((DATA / f"chunks_{chunking}.json").read_text(encoding="utf-8"))
    ch = _cache[chunking]
    return ["، ".join(ch[c]["codes"]) if ch[c]["codes"] else "مقدمة المؤشر" for c in chunk_ids]


# ---------------------------------------------------------------- subcommands
def cmd_contexts(_):
    chunking, retriever, reranker = _.config.split("/") if _.config else selected_config()
    print("RQ1 configuration:", chunking, retriever, reranker)
    qs = questions()
    queries = [q["query"] for q in qs]
    chunks = json.loads((DATA / f"chunks_{chunking}.json").read_text(encoding="utf-8"))
    texts = [c["text"] for c in chunks]
    # Candidate lists built exactly as in the RQ1 runs that selected this configuration:
    # stage 1 (05_retrieval.py) uses 20-deep lists; stage 2 (06_rerank_top.py) reranks
    # 10-deep lists in which BM25, dense and the RRF fusion are each cut at 10.
    k = 10 if reranker == "bge" else r.CANDIDATES
    bm25 = r.BM25(texts)
    bm = [bm25.search(q, k) for q in queries]
    if retriever == "bm25":
        ranks = bm
    else:
        kind, name = retriever.split("-")
        d = r.Dense(name, chunking, texts)
        dr = d.search_many(d.encode_queries(queries), k)
        ranks = dr if kind == "dense" else [r.rrf(b, x, top=k) for b, x in zip(bm, dr)]
    out = {}
    rr = r.Reranker(chunking) if reranker == "bge" else None
    for q, ranked in zip(qs, ranks):
        ranked = ranked[:k]
        if rr:
            s = rr.scores(q["id"], q["query"], ranked, texts)
            ranked = [c for _, c in sorted(zip(s, ranked), key=lambda x: -x[0])]
        out[q["id"]] = {"chunks": [int(c) for c in ranked[:r.FINAL]],
                        "texts": [texts[c] for c in ranked[:r.FINAL]]}
    if rr:
        rr.save()
    path = contexts_path(_)
    path.write_text(json.dumps({"config": [chunking, retriever, reranker],
                                "contexts": out}, ensure_ascii=False), encoding="utf-8")
    print(f"contexts for {len(out)} questions -> data/{path.name}")


def cmd_build_ft(_):
    qs = questions()
    pool = [q for q in qs if q["split"] == "train_pool"]
    ft = DATA / "ft"
    ft.mkdir(exist_ok=True)

    def write(path, items):
        with open(path, "w", encoding="utf-8") as f:
            for q in items:
                f.write(json.dumps({"messages": messages("base", q) + [
                    {"role": "assistant", "content": q["answer"]}]}, ensure_ascii=False) + "\n")

    for k in range(1, 6):
        write(ft / f"fold{k}_train.jsonl", [q for q in pool if q["fold"] != k])
        write(ft / f"fold{k}_val.jsonl", [q for q in pool if q["fold"] == k])
    write(ft / "full_train.jsonl", pool)
    for p in sorted(ft.glob("*.jsonl")):
        print(p.name, sum(1 for _ in open(p, encoding="utf-8")))


def cmd_estimate(args):
    import tiktoken
    enc = tiktoken.get_encoding("o200k_base")
    qs = questions()
    ctx = json.loads((DATA / "rq2_contexts.json").read_text(encoding="utf-8"))["contexts"]
    tok = lambda msgs: sum(len(enc.encode(m["content"])) + 4 for m in msgs)
    ans = [len(enc.encode(q["answer"])) for q in qs]
    out_tok = sum(ans) / len(ans)
    pool, test = select_set(qs, "pool"), select_set(qs, "test")
    base_in = sum(tok(messages("base", q)) for q in qs) / len(qs)
    rag_in = sum(tok(messages("rag", q, context_text(ctx[q["id"]]["texts"]))) for q in qs) / len(qs)
    calls = {  # generation calls: base/rag once per question; ft/ftrag per fold model + final
        "base": len(pool) + len(test), "rag": len(pool) + len(test),
        "ft": len(pool) + len(test), "ftrag": len(pool) + len(test)}
    gen_in = (calls["base"] + calls["ft"]) * base_in + (calls["rag"] + calls["ftrag"]) * rag_in
    gen_out = sum(calls.values()) * out_tok * 1.5
    judge_in = sum(calls.values()) * (base_in + 2 * out_tok + 250)
    faith_in = (calls["rag"] + calls["ftrag"]) * (rag_in + 3 * out_tok + 300)
    ft_train = sum(tok(json.loads(l)["messages"]) for k in range(1, 6)
                   for l in open(DATA / "ft" / f"fold{k}_train.jsonl", encoding="utf-8"))
    ft_train += sum(tok(json.loads(l)["messages"]) for l in open(DATA / "ft" / "full_train.jsonl", encoding="utf-8"))
    print(f"avg tokens: question prompt {base_in:.0f}, RAG prompt {rag_in:.0f}, reference answer {out_tok:.0f}")
    print(f"generation: {gen_in/1e6:.2f}M in, {gen_out/1e6:.2f}M out over {sum(calls.values())} calls")
    print(f"judge + faithfulness: {(judge_in + faith_in)/1e6:.2f}M in")
    print(f"fine-tuning: {ft_train/1e6:.2f}M training tokens per epoch, summed over 6 jobs")
    if args.price_in is not None:
        cost = (gen_in + judge_in + faith_in) / 1e6 * args.price_in + gen_out / 1e6 * args.price_out
        print(f"inference cost at your prices: ${cost:.2f}")
    if args.price_train is not None:
        print(f"fine-tuning cost at ${args.price_train}/1M x {args.epochs} epochs: "
              f"${ft_train / 1e6 * args.price_train * args.epochs:.2f}")


def cmd_finetune(args):
    cl = client()
    jobs_path = OUT / "ft_jobs.json"
    jobs = load_cache(jobs_path)
    name = "full" if args.fold == "full" else f"fold{args.fold}"
    train = DATA / "ft" / (f"{name}_train.jsonl")
    val = None if name == "full" else DATA / "ft" / f"{name}_val.jsonl"
    tf = cl.files.create(file=open(train, "rb"), purpose="fine-tune")
    kw = {"training_file": tf.id, "model": args.base_model, "suffix": f"ndi-{name}"}
    if val:
        kw["validation_file"] = cl.files.create(file=open(val, "rb"), purpose="fine-tune").id
    if args.epochs:
        kw["hyperparameters"] = {"n_epochs": args.epochs}
    job = cl.fine_tuning.jobs.create(**kw)
    jobs[name] = {"job": job.id, "base_model": args.base_model, "status": job.status, "model": None}
    save_cache(jobs_path, jobs)
    print(name, job.id, job.status)


def cmd_ft_status(_):
    cl = client()
    jobs_path = OUT / "ft_jobs.json"
    jobs = load_cache(jobs_path)
    for name, j in jobs.items():
        job = cl.fine_tuning.jobs.retrieve(j["job"])
        j.update(status=job.status, model=job.fine_tuned_model)
        print(f"{name}: {job.status} {job.fine_tuned_model or ''}")
    save_cache(jobs_path, jobs)


def cmd_generate(args):
    cl = client()
    qs = select_set(questions(), args.set)
    ctx = (json.loads(contexts_path(args).read_text(encoding="utf-8"))["contexts"]
           if args.system in ("rag", "ftrag") else {})
    path = OUT / f"gen_{sys_name(args)}_{re.sub(r'[^A-Za-z0-9.-]', '_', args.model)}.json"
    cache = load_cache(path)
    for i, q in enumerate(qs):
        if q["id"] in cache:
            continue
        labels = chunk_labels(args, ctx[q["id"]]["chunks"]) if args.prompt in ("template2", "template3", "labels") and ctx else None
        context = context_text(ctx[q["id"]]["texts"], labels) if args.system in ("rag", "ftrag") else None
        for attempt in range(5):
            try:
                resp = cl.chat.completions.create(model=args.model, temperature=0,
                                                  messages=messages(args.system, q, context,
                                                                    template=args.prompt))
                break
            except Exception as e:
                if attempt == 4:
                    raise
                print("  retry after error:", type(e).__name__, flush=True)
                time.sleep(2 ** attempt * 5)
        cache[q["id"]] = {"answer": resp.choices[0].message.content,
                          "usage": [resp.usage.prompt_tokens, resp.usage.completion_tokens]}
        if i % 20 == 0:
            save_cache(path, cache)
            print(f"{i + 1}/{len(qs)}", flush=True)
    save_cache(path, cache)
    print(f"{len(qs)} answers -> {path.name}")


def f1(pred, ref):
    p, g = r.normalize(pred), r.normalize(ref)
    common = sum(min(p.count(w), g.count(w)) for w in set(p))
    if not p or not g or common == 0:
        return 0.0
    prec, rec = common / len(p), common / len(g)
    return 2 * prec * rec / (prec + rec)


def cmd_evaluate(args):
    from concurrent.futures import ThreadPoolExecutor
    cl = None if args.judge_model.startswith("gemini") else client()
    qs = select_set(questions(), args.set)
    tag = re.sub(r"[^A-Za-z0-9.-]", "_", args.model)
    sname = sys_name(args)
    gen = load_cache(OUT / f"gen_{sname}_{tag}.json")
    missing = [q["id"] for q in qs if q["id"] not in gen]
    if missing:
        raise SystemExit(f"{len(missing)} answers missing in gen_{sname}_{tag}.json (e.g. {missing[0]})")
    ctx = (json.loads(contexts_path(args).read_text(encoding="utf-8"))["contexts"]
           if args.system in ("rag", "ftrag") else {})
    # one judge cache per (judge, system, model, set) so several evaluations can run in parallel
    jtag = re.sub(r"[^A-Za-z0-9.-]", "_", args.judge_model)
    jpath = OUT / f"judge_{jtag}_{sname}_{tag}_{args.set}.json"
    jcache = load_cache(jpath)
    # v2 for every judge; the first GPT-4.1 run (v1, keys "judge|...") stays in the same cache file, untouched
    v2 = args.judge_version == 2

    def score(q):
        a = gen[q["id"]]["answer"]
        row = {"qid": q["id"], "fold": q["fold"], "source": q["source"], "F1": f1(a, q["answer"])}
        if v2:
            j = chat_json(cl, args.judge_model, JUDGE_PROMPT_V2.format(code=q["code"], specs=spec_codes(q["code"]),
                          question=q["query"], reference=q["answer"], answer=a), jcache, f"judge2|{sname}|{tag}|{q['id']}")
        else:
            j = chat_json(cl, args.judge_model, JUDGE_PROMPT.format(code=q["code"], question=q["query"],
                          reference=q["answer"], answer=a), jcache, f"judge|{sname}|{tag}|{q['id']}")
        row["judge"] = SCORES.get(j.get("label"), 0.0)
        row["label"] = j.get("label")
        if args.system in ("rag", "ftrag") and not args.no_faith:
            st = chat_json(cl, args.judge_model, CLAIMS_PROMPT.format(question=q["query"], answer=a),
                           jcache, f"claims|{sname}|{tag}|{q['id']}").get("statements", [])
            if st:
                v = chat_json(cl, args.judge_model, VERIFY_PROMPT.format(
                    context=context_text(ctx[q["id"]]["texts"]),
                    statements="\n".join(f"{k + 1}. {s}" for k, s in enumerate(st))),
                    jcache, f"verify|{sname}|{tag}|{q['id']}").get("verdicts", [])
                row["faithfulness"] = sum(1 for x in v if x == 1) / len(st)
        return row

    rows = []
    try:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:   # results come back in question order
            for i, row in enumerate(pool.map(score, qs)):
                rows.append(row)
                if i % 25 == 0:
                    save_cache(jpath, dict(jcache))
                    print(f"{i + 1}/{len(qs)}", flush=True)
    finally:   # keep every finished call, also when stopped by the daily quota
        save_cache(jpath, dict(jcache))
    jsuffix = ("" if args.judge_model == "gpt-4.1-2025-04-14" and not v2   # first GPT-4.1 run kept its old file names
               else f"_{jtag}" + ("-v2" if v2 else ""))
    out = OUT / f"eval_{sname}_{tag}_{args.set}{jsuffix}.jsonl"
    with open(out, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    for m in ("F1", "judge", "faithfulness"):
        vals = [x[m] for x in rows if m in x]
        if vals:
            print(f"{m}: {sum(vals) / len(vals):.3f} (n={len(vals)})")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("contexts")
    c.add_argument("--config")
    sub.add_parser("build-ft")
    e = sub.add_parser("estimate")
    e.add_argument("--price-in", type=float)
    e.add_argument("--price-out", type=float)
    e.add_argument("--price-train", type=float)
    e.add_argument("--epochs", type=int, default=3)
    f = sub.add_parser("finetune")
    f.add_argument("--base-model", required=True)
    f.add_argument("--fold", required=True)
    f.add_argument("--epochs", type=int)
    sub.add_parser("ft-status")
    g = sub.add_parser("generate")
    g.add_argument("--system", required=True, choices=["base", "rag", "ft", "ftrag"])
    g.add_argument("--model", required=True)
    g.add_argument("--set", required=True)
    g.add_argument("--config")
    g.add_argument("--prompt", choices=list(PROMPT_SUFFIX), default="default")
    v = sub.add_parser("evaluate")
    v.add_argument("--system", required=True, choices=["base", "rag", "ft", "ftrag"])
    v.add_argument("--model", required=True)
    v.add_argument("--set", required=True)
    v.add_argument("--judge-model", required=True)
    v.add_argument("--config")
    v.add_argument("--prompt", choices=list(PROMPT_SUFFIX), default="default")
    v.add_argument("--workers", type=int, default=6)
    v.add_argument("--judge-version", type=int, choices=(1, 2), default=2,
                   help="2 = judge also told the specification codes of the standard (default)")
    v.add_argument("--no-faith", action="store_true",
                   help="judge label only; skip faithfulness (used for the second judge)")
    args = ap.parse_args()
    {"contexts": cmd_contexts, "build-ft": cmd_build_ft, "estimate": cmd_estimate,
     "finetune": cmd_finetune, "ft-status": cmd_ft_status, "generate": cmd_generate,
     "evaluate": cmd_evaluate}[args.cmd](args)


if __name__ == "__main__":
    main()
