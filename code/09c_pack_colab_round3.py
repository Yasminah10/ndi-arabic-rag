"""Step 9c: pack the inputs for the third Colab run (colab/rq2_round3.ipynb): Qwen2.5-3B answers with the revised
output template (RAG and LoRA + RAG, selected configuration, labelled passages).

Run: python 09c_pack_colab_round3.py --prompt template3  -> colab/rq2_inputs_round3.zip (upload it when asked).
"""
import argparse
import importlib.util
import json
import types
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("q", ROOT / "08_rq2.py")
q8 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(q8)

ap = argparse.ArgumentParser()
ap.add_argument("--prompt", required=True, choices=["template2", "template3"])
a = ap.parse_args()

template = {"template2": q8.TEMPLATE2, "template3": q8.TEMPLATE3}[a.prompt]
suffix = q8.PROMPT_SUFFIX[a.prompt]
ctx = json.loads((ROOT / "data" / "rq2_contexts.json").read_text(encoding="utf-8"))["contexts"]
args = types.SimpleNamespace(config=None)
labels = {qid: q8.chunk_labels(args, c["chunks"]) for qid, c in ctx.items()}

out = ROOT / "colab" / "rq2_inputs_round3.zip"
prompts = {"system": q8.SYSTEM, "rag_instruction": q8.RAG_INSTRUCTION, "template": template, "suffix": suffix}
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    z.write(ROOT / "data" / "questions.json", "questions.json")
    z.write(ROOT / "data" / "rq2_contexts.json", "rq2_contexts.json")
    z.writestr("labels.json", json.dumps(labels, ensure_ascii=False))
    z.writestr("prompts.json", json.dumps(prompts, ensure_ascii=False))
    for p in sorted((ROOT / "data" / "ft").glob("*.jsonl")):
        z.write(p, f"ft/{p.name}")
print("written", out, f"({out.stat().st_size / 1e6:.1f} MB)", "prompt", a.prompt, suffix)
