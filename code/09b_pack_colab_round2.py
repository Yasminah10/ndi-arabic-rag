"""Step 9b: pack the inputs for the second Colab run (colab/rq2_round2.ipynb).

Supervisor's comments 2 and 4: Qwen answers for the two other reranked RQ1 configurations, and every RQ2 system
with the output-template prompt. Output: colab/rq2_inputs_round2.zip  -> upload it when the notebook asks.
"""
import importlib.util
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("q", ROOT / "08_rq2.py")
q8 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(q8)

out = ROOT / "colab" / "rq2_inputs_round2.zip"
prompts = {"system": q8.SYSTEM, "rag_instruction": q8.RAG_INSTRUCTION, "template": q8.TEMPLATE}
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    z.write(ROOT / "data" / "questions.json", "questions.json")
    z.write(ROOT / "data" / "rq2_contexts.json", "rq2_contexts.json")
    for tag in ("adaptive_hybrid-e5_bge", "fixed_hybrid-bgem3_bge"):
        z.write(ROOT / "data" / f"rq2_contexts_{tag}.json", f"rq2_contexts_{tag}.json")
    z.writestr("prompts.json", json.dumps(prompts, ensure_ascii=False))
    for p in sorted((ROOT / "data" / "ft").glob("*.jsonl")):
        z.write(p, f"ft/{p.name}")
print("written", out, f"({out.stat().st_size / 1e6:.1f} MB)")
