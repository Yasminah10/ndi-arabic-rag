"""Parallel version of `08_rq2.py generate` for the hosted model (same prompts, same cache files, temperature 0).
Run: python 22_parallel_generate.py --system rag --model gpt-4.1-mini-2025-04-14 --set pool --prompt template2 [--config ...]
"""
import argparse
import importlib.util
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("rq2", ROOT / "08_rq2.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", required=True, choices=["base", "rag"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--set", required=True)
    ap.add_argument("--config")
    ap.add_argument("--prompt", default="default", choices=list(m.PROMPT_SUFFIX))
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    cl = m.client()
    qs = m.select_set(m.questions(), args.set)
    ctx = (m.json.loads(m.contexts_path(args).read_text(encoding="utf-8"))["contexts"]
           if args.system == "rag" else {})
    path = m.OUT / f"gen_{m.sys_name(args)}_{re.sub(r'[^A-Za-z0-9.-]', '_', args.model)}.json"
    cache = m.load_cache(path)
    lock = threading.Lock()
    todo = [q for q in qs if q["id"] not in cache]
    print(f"{len(qs) - len(todo)} cached, {len(todo)} to generate -> {path.name}", flush=True)

    def one(q):
        labels = (m.chunk_labels(args, ctx[q["id"]]["chunks"])
                  if args.prompt in ("template2", "template3", "labels") and ctx else None)
        context = m.context_text(ctx[q["id"]]["texts"], labels) if args.system == "rag" else None
        msgs = m.messages(args.system, q, context, template=args.prompt)
        for attempt in range(6):
            try:
                resp = cl.chat.completions.create(model=args.model, temperature=0, messages=msgs)
                break
            except Exception as e:
                if attempt == 5:
                    raise
                print("  retry after error:", type(e).__name__, flush=True)
                time.sleep(2 ** attempt * 3)
        with lock:
            cache[q["id"]] = {"answer": resp.choices[0].message.content,
                              "usage": [resp.usage.prompt_tokens, resp.usage.completion_tokens]}

    done = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for _ in pool.map(one, todo):
            done += 1
            if done % 50 == 0:
                with lock:
                    m.save_cache(path, dict(cache))
                print(f"{done}/{len(todo)}", flush=True)
    m.save_cache(path, dict(cache))
    print(f"{len(qs)} answers -> {path.name}")


if __name__ == "__main__":
    main()
