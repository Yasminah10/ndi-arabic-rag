# RQ2 round 2 results

Judge files: `*_gemini-3.8-flash-v2.jsonl`

## rq2_main

```
Qwen2.5-3B & Base & 0.097$\pm$0.005 & 0.054$\pm$0.009 & -- & 0.098 & 0.061 & -- \\
Qwen2.5-3B & RAG & 0.159$\pm$0.011 & 0.337$\pm$0.037 & 0.605$\pm$0.027 & 0.159 & 0.343 & 0.612 \\
Qwen2.5-3B & LoRA fine-tuned & 0.204$\pm$0.007 & 0.219$\pm$0.033 & -- & 0.234 & 0.200 & -- \\
Qwen2.5-3B & LoRA + RAG & 0.219$\pm$0.020 & 0.263$\pm$0.043 & 0.618$\pm$0.036 & 0.229 & 0.330 & 0.589 \\
\midrule
GPT-4.1-mini & Base & 0.111$\pm$0.002 & 0.279$\pm$0.026 & -- & 0.111 & 0.261 & -- \\
GPT-4.1-mini & RAG & 0.170$\pm$0.012 & 0.451$\pm$0.014 & 0.783$\pm$0.029 & 0.162 & 0.426 & 0.778 \\
```

## rq2_template

```
Qwen2.5-3B & Base & 0.054 & 0.002 & -0.052 & 0.061 & 0.000 & -0.061 \\
Qwen2.5-3B & RAG & 0.337 & 0.276 & -0.061 & 0.343 & 0.283 & -0.061 \\
Qwen2.5-3B & LoRA fine-tuned & 0.219 & 0.211 & -0.008 & 0.200 & 0.191 & -0.009 \\
Qwen2.5-3B & LoRA + RAG & 0.263 & 0.262 & -0.001 & 0.330 & 0.361 & +0.030 \\
\midrule
GPT-4.1-mini & Base & 0.279 & 0.104 & -0.175 & 0.261 & 0.096 & -0.165 \\
GPT-4.1-mini & RAG & 0.451 & 0.480 & +0.029 & 0.426 & 0.439 & +0.013 \\
```

## rq2_source

```
Qwen2.5-3B & Base & 0.048 & 0.090 & 0.000 \\
Qwen2.5-3B & RAG & 0.322 & 0.410 & 0.000 \\
Qwen2.5-3B & LoRA fine-tuned & 0.247 & 0.128 & 0.000 \\
Qwen2.5-3B & LoRA + RAG & 0.315 & 0.372 & 0.167 \\
\midrule
GPT-4.1-mini & Base & 0.253 & 0.269 & 0.333 \\
GPT-4.1-mini & RAG & 0.356 & 0.590 & 0.000 \\
```

## rq1_gen

```
Qwen2.5-3B & Fixed / Hybrid E5 (selected) & 0.159$\pm$0.011 & 0.337$\pm$0.037 & 0.605$\pm$0.027 & 0.159 & 0.343 & 0.612 \\
Qwen2.5-3B & Adaptive / Hybrid E5 & 0.168$\pm$0.015 & 0.372$\pm$0.050 & 0.652$\pm$0.031 & 0.158 & 0.370 & 0.648 \\
Qwen2.5-3B & Fixed / Hybrid BGE-M3 & 0.160$\pm$0.011 & 0.359$\pm$0.018 & 0.632$\pm$0.042 & 0.154 & 0.287 & 0.588 \\
\midrule
GPT-4.1-mini & Fixed / Hybrid E5 (selected) & 0.170$\pm$0.012 & 0.451$\pm$0.014 & 0.783$\pm$0.029 & 0.162 & 0.426 & 0.778 \\
GPT-4.1-mini & Adaptive / Hybrid E5 & 0.171$\pm$0.013 & 0.467$\pm$0.035 & 0.803$\pm$0.033 & 0.160 & 0.426 & 0.793 \\
GPT-4.1-mini & Fixed / Hybrid BGE-M3 & 0.169$\pm$0.011 & 0.457$\pm$0.025 & 0.796$\pm$0.012 & 0.156 & 0.448 & 0.780 \\
```

## numbers

```
{
 "Qwen_Qwen2.5-3B-Instruct|base|test_label_share": {
  "correct": 0.008695652173913044,
  "partial": 0.10434782608695652,
  "incorrect": 0.8869565217391304
 },
 "Qwen_Qwen2.5-3B-Instruct|base|test_words": 86.44347826086957,
 "Qwen_Qwen2.5-3B-Instruct|base|template_ci_test": [
  -0.06086956521739131,
  -0.09565217391304348,
  -0.030434782608695653
 ],
 "Qwen_Qwen2.5-3B-Instruct|rag|test_label_share": {
  "correct": 0.09565217391304348,
  "partial": 0.4956521739130435,
  "incorrect": 0.40869565217391307
 },
 "Qwen_Qwen2.5-3B-Instruct|rag|test_words": 74.86086956521739,
 "Qwen_Qwen2.5-3B-Instruct|rag|template_ci_test": [
  -0.06086956521739131,
  -0.13478260869565217,
  0.008695652173913044
 ],
 "Qwen_Qwen2.5-3B-Instruct|rag|template_faith_test": [
  0.6123838473571599,
  0.6950001434006684
 ],
 "Qwen_Qwen2.5-3B-Instruct|ft|test_label_share": {
  "correct": 0.05217391304347826,
  "partial": 0.2956521739130435,
  "incorrect": 0.6521739130434783
 },
 "Qwen_Qwen2.5-3B-Instruct|ft|test_words": 21.22608695652174,
 "Qwen_Qwen2.5-3B-Instruct|ft|template_ci_test": [
  -0.008695652173913044,
  -0.05652173913043478,
  0.0391304347826087
 ],
 "Qwen_Qwen2.5-3B-Instruct|ftrag|test_label_share": {
  "correct": 0.16521739130434782,
  "partial": 0.33043478260869563,
  "incorrect": 0.5043478260869565
 },
 "Qwen_Qwen2.5-3B-Instruct|ftrag|test_words": 31.043478260869566,
 "Qwen_Qwen2.5-3B-Instruct|ftrag|template_ci_test": [
  0.030434782608695653,
  -0.013043478260869565,
  0.0782608695652174
 ],
 "Qwen_Qwen2.5-3B-Instruct|ftrag|template_faith_test": [
  0.5887869707206091,
  0.5481780538302278
 ],
 "Qwen_Qwen2.5-3B-Instruct|rag-base|ci_test": [
  0.2826086956521739,
  0.2217391304347826,
  0.34347826086956523
 ],
 "Qwen_Qwen2.5-3B-Instruct|ft-base|ci_test": [
  0.1391304347826087,
  0.0782608695652174,
  0.2
 ],
 "Qwen_Qwen2.5-3B-Instruct|ftrag-rag|ci_test": [
  -0.013043478260869565,
  -0.09130434782608696,
  0.06521739130434782
 ],
 "Qwen_Qwen2.5-3B-Instruct|ftrag-ft|ci_test": [
  0.13043478260869565,
  0.05652173913043478,
  0.20434782608695654
 ],
 "gpt-4.1-mini-2025-04-14|base|test_label_share": {
  "correct": 0.017391304347826087,
  "partial": 0.48695652173913045,
  "incorrect": 0.4956521739130435
 },
 "gpt-4.1-mini-2025-04-14|base|test_words": 84.4695652173913,
 "gpt-4.1-mini-2025-04-14|base|template_ci_test": [
  -0.16521739130434782,
  -0.2217391304347826,
  -0.10869565217391304
 ],
 "gpt-4.1-mini-2025-04-14|rag|test_label_share": {
  "correct": 0.19130434782608696,
  "partial": 0.46956521739130436,
  "incorrect": 0.3391304347826087
 },
 "gpt-4.1-mini-2025-04-14|rag|test_words": 103.3391304347826,
 "gpt-4.1-mini-2025-04-14|rag|template_ci_test": [
  0.013043478260869565,
  -0.06086956521739131,
  0.08695652173913043
 ],
 "gpt-4.1-mini-2025-04-14|rag|template_faith_test": [
  0.7783769761671585,
  0.7860084395172826
 ],
 "gpt-4.1-mini-2025-04-14|rag-base|ci_test": [
  0.16521739130434782,
  0.08695652173913043,
  0.2391304347826087
 ],
 "Qwen_Qwen2.5-3B-Instruct|rag-adaptive_hybrid-e5_bge-selected|ci_test": [
  0.02608695652173913,
  -0.034782608695652174,
  0.09130434782608696
 ],
 "Qwen_Qwen2.5-3B-Instruct|rag-adaptive_hybrid-e5_bge-selected|ci_pool": [
  0.034782608695652174,
  0.0,
  0.06956521739130435
 ],
 "Qwen_Qwen2.5-3B-Instruct|rag-fixed_hybrid-bgem3_bge-selected|ci_test": [
  -0.05652173913043478,
  -0.10434782608695652,
  -0.008695652173913044
 ],
 "Qwen_Qwen2.5-3B-Instruct|rag-fixed_hybrid-bgem3_bge-selected|ci_pool": [
  0.021739130434782608,
  -0.006521739130434782,
  0.05
 ],
 "gpt-4.1-mini-2025-04-14|rag-adaptive_hybrid-e5_bge-selected|ci_test": [
  0.0,
  -0.06521739130434782,
  0.06521739130434782
 ],
 "gpt-4.1-mini-2025-04-14|rag-adaptive_hybrid-e5_bge-selected|ci_pool": [
  0.016304347826086956,
  -0.015217391304347827,
  0.04891304347826087
 ],
 "gpt-4.1-mini-2025-04-14|rag-fixed_hybrid-bgem3_bge-selected|ci_test": [
  0.021739130434782608,
  -0.043478260869565216,
  0.08695652173913043
 ],
 "gpt-4.1-mini-2025-04-14|rag-fixed_hybrid-bgem3_bge-selected|ci_pool": [
  0.005434782608695652,
  -0.021739130434782608,
  0.03260869565217391
 ],
 "agreement|gpt41_vs_gemini_v1": {
  "n": 2070,
  "exact": 0.45652173913043476,
  "kappa": 0.2851621925928836,
  "kappa_linear": 0.3819577956091777,
  "mean_first": 0.5751207729468599,
  "mean_second": 0.3502415458937198
 },
 "agreement|gemini_v1_vs_v2": {
  "n": 4449,
  "exact": 0.775904697684873,
  "kappa": 0.6318782673255864,
  "kappa_linear": 0.6832833414251501,
  "mean_first": 0.3425488873904248,
  "mean_second": 0.3196223870532704
 }
}
```
