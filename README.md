# Structure-Aware RAG for Arabic Regulatory Documents (NDI)

Code, question–answer dataset and results for the article
*"Structure-Aware Retrieval-Augmented Generation for Arabic Regulatory Documents: Glyph-Level Text Repair and an Evaluation on Saudi Arabia's National Data Index"*
(Yasminah Hani Alali and Huda Almuzaini, Imam Mohammad Ibn Saud Islamic University; submitted to *Algorithms*, MDPI).

The method has three components:

1. **Glyph-level repair of Arabic PDF text** (`code/01_extract_text.py`): maps every drawn glyph to its character and rebuilds each line right-to-left from character positions.
2. **Structure tagging and structure-aware chunking** (`code/02_structure.py`, `code/03_chunk.py`, `code/11_hierarchical.py`): tags each block with its standard and maturity level and chunks along that structure (adaptive and hierarchical chunking), compared with fixed-size and semantic chunking.
3. **Hybrid and hierarchical retrieval with reranking** (`code/05_retrieval.py`, `code/06_rerank_top.py`): BM25 + dense encoders (E5, MPNet, BGE-M3) fused with reciprocal rank fusion, then a cross-encoder reranker.

Answer generation, LoRA fine-tuning and LLM-judge evaluation are in `code/08_rq2.py` and the Colab notebooks in `code/colab/`.

## Contents

| Path | What it is |
|---|---|
| `dataset/ndi_qa_dataset.json` | 592 Arabic question–answer pairs (376 human, 100 Gemini, 93 Qwen, 23 SDAIA handbook), each with its NDI standard code, domain, split (pool/test) and fold |
| `dataset/split_summary.txt` | Composition of the pool, test set and five folds |
| `code/` | All scripts, numbered in run order (see `code/README.md`) |
| `code/data/questions.json` | The dataset with the retrieval queries and relevance labels used in the experiments |
| `code/data/ft/` | Fine-tuning files for the five folds and the full pool |
| `code/results/` | Retrieval results (RQ1), repair ablation, error analysis, judge agreement |
| `code/results/rq2/` | Generated answers (`gen_*`), per-question scores (`eval_*`) and judge labels with reasons (`judge_*`) for every system |

## Not included: the NDI document text

The National Data Index is published by the Saudi Data and Artificial Intelligence Authority (SDAIA). To respect SDAIA's rights, this repository does **not** contain the PDF or any text extracted from it (pages, passages, chunks, retrieved contexts, or the hand-transcribed figure text). To rebuild them:

1. Download the official Arabic NDI document (v1.1, November 2024) from SDAIA and save it as `code/data/National-Data-Index_AR.pdf`.
2. Transcribe the text of the two figures on pages 8 and 15, which use a font without a Unicode mapping, into `code/data/manual_supplements.json` (`{"8": "...", "15": "..."}`), or leave the file out to skip them.
3. Run the scripts in the order given in `code/README.md`.

The reference copy of Appendix 1 used to evaluate the repair (`18_repair_ablation.py`, `01c_check_extraction.py`) is not included for the same reason.

## Requirements

Python 3.12; see `code/requirements.txt`. Retrieval and reranking run on a CPU. The open model (Qwen2.5-3B-Instruct) was run and fine-tuned on a Colab T4 GPU. GPT-4.1-mini, GPT-4.1 and Gemini need API keys in the environment variables `OPENAI_API_KEY` and `GEMINI_API_KEY`.

## Citation

The article is under review; citation details will be added here.
