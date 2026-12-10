"""Step 9: pack the inputs for the Colab notebook (colab/rq2_open_model.ipynb).

Needs data/rq2_contexts.json (08_rq2.py contexts) and data/ft/*.jsonl (08_rq2.py build-ft).
Output: colab/rq2_inputs.zip  -> upload it when the notebook asks.
"""
import importlib.util
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("q", ROOT / "08_rq2.py")
q8 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(q8)

out = ROOT / "colab" / "rq2_inputs.zip"
prompts = {"system": q8.SYSTEM, "rag_instruction": q8.RAG_INSTRUCTION}
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    z.write(ROOT / "data" / "questions.json", "questions.json")
    z.write(ROOT / "data" / "rq2_contexts.json", "rq2_contexts.json")
    z.writestr("prompts.json", json.dumps(prompts, ensure_ascii=False))
    for p in sorted((ROOT / "data" / "ft").glob("*.jsonl")):
        z.write(p, f"ft/{p.name}")
print("written", out, f"({out.stat().st_size / 1e6:.1f} MB)")
