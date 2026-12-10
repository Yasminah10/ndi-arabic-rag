# RQ2 results

Pool: mean ± SD of the five fold means (each fine-tuned model is scored only on its own validation fold). Test: the held-out 118 questions, reported once (fine-tuned systems use the model trained on the whole pool). Judge: correct 1, partial 0.5, incorrect 0. Faithfulness: share of answer statements supported by the retrieved chunks (RAG systems only).

## Pool (5-fold cross-validation)

| Model | System | n | F1 | Judge | Faithfulness |
|---|---|---|---|---|---|
| Qwen2.5-3B-Instruct | Base | 474 | 0.097 ± 0.004 | 0.420 ± 0.016 | – |
| Qwen2.5-3B-Instruct | RAG | 474 | 0.157 ± 0.011 | 0.555 ± 0.012 | 0.793 ± 0.022 |
| Qwen2.5-3B-Instruct | Fine-tuned (LoRA) | 474 | 0.199 ± 0.009 | 0.334 ± 0.032 | – |
| Qwen2.5-3B-Instruct | Fine-tuned + RAG | 474 | 0.216 ± 0.018 | 0.424 ± 0.028 | 0.784 ± 0.036 |
| GPT-4.1-mini | Base | 474 | 0.110 ± 0.002 | 0.563 ± 0.028 | – |
| GPT-4.1-mini | RAG | 474 | 0.167 ± 0.012 | 0.658 ± 0.029 | 0.924 ± 0.010 |

## Held-out test set

| Model | System | n | F1 | Judge | Faithfulness |
|---|---|---|---|---|---|
| Qwen2.5-3B-Instruct | Base | 118 | 0.098 | 0.445 | – |
| Qwen2.5-3B-Instruct | RAG | 118 | 0.157 | 0.568 | 0.814 |
| Qwen2.5-3B-Instruct | Fine-tuned (LoRA) | 118 | 0.241 | 0.360 | – |
| Qwen2.5-3B-Instruct | Fine-tuned + RAG | 118 | 0.228 | 0.475 | 0.793 |
| GPT-4.1-mini | Base | 118 | 0.111 | 0.576 | – |
| GPT-4.1-mini | RAG | 118 | 0.160 | 0.691 | 0.944 |

## Judge score by question source (test set)

| Model | System | Human | AI-generated | SDAIA |
|---|---|---|---|---|
| Qwen2.5-3B-Instruct | Base | 0.480 | 0.397 | 0.250 |
| Qwen2.5-3B-Instruct | RAG | 0.540 | 0.654 | 0.250 |
| Qwen2.5-3B-Instruct | Fine-tuned (LoRA) | 0.440 | 0.218 | 0.250 |
| Qwen2.5-3B-Instruct | Fine-tuned + RAG | 0.520 | 0.397 | 0.375 |
| GPT-4.1-mini | Base | 0.613 | 0.513 | 0.500 |
| GPT-4.1-mini | RAG | 0.687 | 0.744 | 0.250 |
