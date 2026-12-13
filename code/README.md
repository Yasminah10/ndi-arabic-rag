# NDI RAG — code

Implementation of the pipeline in Chapter 3 of the thesis. Scripts are numbered in run order.

| Step | Script | Output |
|---|---|---|
| 1. Extract text | `01_extract_text.py` | `data/ndi_pages.json` (227 pages) |
| 1c. Check extraction | `01c_check_extraction.py` | prints word coverage vs. `ndi_reference.json` |
| 2. Tag structure | `02_structure.py` | `data/ndi_passages.json` (passages tagged with part, standard code, level) |
| 3. Chunk | `03_chunk.py [fixed\|semantic\|adaptive]` | `data/words.json`, `data/chunks_<strategy>.json` |
| 4. Questions | `04_questions.py` | `data/questions.json` (stripped queries + relevance labels) |
| 5. RQ1 stage 1 | `05_retrieval.py --no-rerank` | `results/rq1_summary.csv`, `results/rq1_per_question.jsonl` |
| 5b/5c. Checks | `05b_token_lengths.py`, `05c_rerank_bench.py` | token lengths per model; reranker speed |
| 6. RQ1 stage 2 | `06_rerank_top.py --k 10` | `results/rq1_rerank_summary.csv`, `results/rq1_rerank_per_question.jsonl` |
| 7. RQ1 report | `07_rq1_report.py` | `results/RQ1_results.md` |
| 7b. RQ1, hierarchical chunking | `11_hierarchical.py [--split test]` | `results/rq1_hierarchical_pool.csv`, `results/rq1_hierarchical_test.csv` |
| 7c. RQ1, all 31 configurations on the test set | `15_rq1_test_table.py` | `results/rq1_test_table.tex` |
| 8. RQ2 | `08_rq2.py <subcommand>` | `data/rq2_contexts.json`, `data/ft/*.jsonl`, `results/rq2/*` |
| 8b. Gemini judge (round 2) | `run_gemini_when_ready.ps1 -Jobs "..."` (calls `run_gemini_judge.ps1`; retries hourly at the daily quota); cost: `14_gemini_cost.py`; pilot: `13_gemini_pilot.py` | `results/rq2/eval_*_gemini-3.8-flash-v2.jsonl` |
| 8c. RQ2 round-2 report | `16_round2_report.py` | `results/round2_tex/*.tex`, `numbers.json` |
| 8d. Output template (`--prompt template2`, RAG systems) | GPT-4.1-mini: `run_template2.ps1` (pool), `run_template2_test.ps1` (test), using `22_parallel_generate.py`; Qwen2.5-3B: `09c_pack_colab_round3.py --prompt template2`, then `colab/rq2_round3.ipynb`, then `run_qwen_tpl2_judge.ps1` | `results/rq2/*rag-tpl2*` |
| 8e. Template vs default (both judges, bootstrap CIs) | `23_template_compare.py --set pool\|test\|all [--source human]` | console |
| 8f. Error analysis; judge agreement | `20_error_analysis.py`; `21_judge_agreement_v2.py` | `results/error_analysis.json`; `results/judge_agreement_v3.json` |

## RQ2 run order (needs `OPENAI_API_KEY` set in your environment)

```
python 08_rq2.py contexts                    # top-5 chunks of the selected RQ1 config (no API)
python 08_rq2.py contexts --config adaptive/hybrid-e5/bge   # another config; generate/evaluate take the same --config
                                             # (files get a suffix: rq2_contexts_<tag>.json, gen_rag-<tag>_*.json)
python 08_rq2.py build-ft                    # fold files for fine-tuning (no API)
python 08_rq2.py estimate --price-in X --price-out Y --price-train Z   # cost before spending
python 08_rq2.py finetune --base-model <model> --fold 1   # ... folds 2-5, then --fold full
python 08_rq2.py ft-status                   # until all jobs show a fine-tuned model id
python 08_rq2.py generate --system base --model <model> --set pool     # and rag; ft/ftrag per fold
python 08_rq2.py evaluate --system base --model <model> --set pool --judge-model <judge>
```

Evaluation computes normalized token F1, the LLM-judge label (correct 1 / partial 0.5 /
incorrect 0), and, for the RAG systems, faithfulness computed the RAGAS way: the answer is
split into statements and each statement is checked against the retrieved context.

## RQ1 design as run

- Stage 1: 3 chunkings × 7 retrievers (BM25, dense E5/MPNet/BGE-M3, hybrid BM25+dense with RRF)
  = 21 configurations, no reranker. All models read up to 512 tokens (MPNet raised from 128).
- Stage 2: the 3 best stage-1 configurations by pool Recall@5 are re-run with
  bge-reranker-v2-m3 re-scoring their top 10 candidates. Reranking all 21 configurations
  would need ~86,000 pairs × 1.59 s ≈ 38 h on this CPU.
- Selection on the 460 pool questions (Recall@5, MRR@10 breaks ties); the selected
  configuration is reported once on the 115 test questions.
- Reranker scores are cached after every batch (`cache/rerank_<chunking>.json`), so
  `06_rerank_top.py` can be stopped and restarted without losing work.

## Environment

The Python environment lives **outside OneDrive** (PyTorch is >1 GB):

```
python -m venv .venv
.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python -m pip install -r requirements.txt
```

Run every script with `.venv\Scripts\python <script>`.

## Steps 2–3 — structure and chunking

`02_structure.py` splits pages into passages (text blocks), drops repeated page
furniture (the "عام" mark, page numbers, running headers, table column headers, and
the standard's question repeated on continuation pages), and tags each passage with
its part (intro p.1–17, Appendix 1 p.18–89, Appendix 2 p.90–222, Appendix 3 p.223–227),
its standard code (all 42 standards found in both Appendix 1 and 2; Appendix 3 is
tagged `OE`), and its maturity level.

`03_chunk.py` builds the three chunk sets on one shared word sequence (60,099 words),
so every chunk is a word range `[start, end)` and token-wise IoU is comparable across
strategies. Chunks inherit the codes of the passages they contain. Sizes are
placeholders until the pilot on fold 1:

| Strategy | Rule | Current setting |
|---|---|---|
| Fixed | sliding window, ignores structure | 150 words, 22-word overlap (~15%) |
| Semantic | break between sentences where embedding distance is in the top 10% | MiniLM-L12 multilingual, 15–200 words |
| Adaptive | one chunk per structural unit (intro section / standard × level), merge < 40, split > 200 | 40–200 words |

Input PDF: `../Dataset/02_AI_generated/qwen/National-Data-Index_v1.0_AR.pdf`
(the file name says v1.0, but the cover page says **version 1.1, November 2024**).

## Step 1 — text extraction

The PDF's text layer is damaged, so plain extraction gives broken Arabic.
`01_extract_text.py` repairs it:

- **Missing letters:** some glyphs have no Unicode mapping and come out as spaces
  (`إل ارة` for `لإدارة`). Each character is matched to the glyph that drew it; glyphs
  mapped correctly elsewhere in the PDF reuse that mapping, and 12 glyphs never mapped
  anywhere were identified by eye from rendered crops (`MANUAL` in the script).
- **Wrong mappings:** the justification stroke (kashida) was mapped to `ع`
  (`تسعععى`), and brackets were mapped inconsistently (`OVERRIDE` in the script).
- **Reading order:** lines are rebuilt from character positions (right to left),
  English/number runs are put back left to right, and lam-alef ligatures are re-ordered.
- **Figures on pages 8 and 15** use a font with no Unicode mapping at all; their text
  (the framework diagram and the Operational Excellence levels table) was transcribed
  by hand into `data/manual_supplements.json` and appended to those pages.

Result: 0 unrestored glyphs outside pages 8 and 15. Remaining known artifacts are minor:
occasional stray spaces inside a justified word (`وي تم`), and `مستوى :0` instead of
`مستوى 0:`.

Run: `python 01_extract_text.py` (PyMuPDF required).
