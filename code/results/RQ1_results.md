# RQ1 results

Pool: 460 questions; test: 115 questions (General questions excluded).
Selection rule: highest pool Recall@5, MRR@10 breaks ties.

**Selected configuration:** fixed / Hybrid E5 / bge reranker

## All configurations on the pool (sorted by Recall@5)

| Chunking | Retriever | Reranker | R@1 | R@3 | R@5 | R@10 | MRR@10 | IoU@5 | WP@5 |
|---|---|---|---|---|---|---|---|---|---|
| fixed | Hybrid E5 | bge | 0.715 | 0.846 | 0.891 | 0.924 | 0.786 | 0.224 | 0.497 |
| adaptive | Hybrid E5 | bge | 0.672 | 0.844 | 0.887 | 0.913 | 0.761 | 0.182 | 0.486 |
| fixed | Hybrid E5 | none | 0.600 | 0.824 | 0.887 | 0.920 | 0.719 | 0.212 | 0.468 |
| fixed | Hybrid BGE-M3 | bge | 0.700 | 0.857 | 0.883 | 0.922 | 0.778 | 0.216 | 0.483 |
| fixed | Hybrid BGE-M3 | none | 0.607 | 0.817 | 0.880 | 0.924 | 0.719 | 0.205 | 0.456 |
| adaptive | Hybrid E5 | none | 0.615 | 0.820 | 0.878 | 0.917 | 0.727 | 0.173 | 0.478 |
| semantic | Hybrid BGE-M3 | none | 0.607 | 0.815 | 0.870 | 0.933 | 0.720 | 0.164 | 0.467 |
| semantic | Hybrid E5 | none | 0.607 | 0.787 | 0.870 | 0.926 | 0.714 | 0.163 | 0.480 |
| adaptive | Hybrid BGE-M3 | none | 0.598 | 0.802 | 0.863 | 0.906 | 0.708 | 0.166 | 0.448 |
| fixed | Dense E5 | none | 0.585 | 0.791 | 0.863 | 0.933 | 0.703 | 0.191 | 0.432 |
| adaptive | Dense E5 | none | 0.570 | 0.787 | 0.861 | 0.917 | 0.692 | 0.153 | 0.440 |
| adaptive | Dense BGE-M3 | none | 0.559 | 0.774 | 0.854 | 0.902 | 0.680 | 0.145 | 0.399 |
| fixed | Dense BGE-M3 | none | 0.576 | 0.780 | 0.848 | 0.928 | 0.696 | 0.177 | 0.403 |
| semantic | Dense BGE-M3 | none | 0.548 | 0.767 | 0.846 | 0.913 | 0.671 | 0.139 | 0.397 |
| semantic | Dense E5 | none | 0.550 | 0.770 | 0.835 | 0.915 | 0.673 | 0.127 | 0.408 |
| adaptive | Hybrid MPNet | none | 0.526 | 0.733 | 0.820 | 0.885 | 0.646 | 0.137 | 0.421 |
| fixed | Hybrid MPNet | none | 0.546 | 0.741 | 0.806 | 0.876 | 0.657 | 0.166 | 0.391 |
| semantic | Hybrid MPNet | none | 0.541 | 0.737 | 0.804 | 0.878 | 0.653 | 0.104 | 0.416 |
| semantic | BM25 | none | 0.504 | 0.711 | 0.780 | 0.859 | 0.623 | 0.136 | 0.429 |
| fixed | BM25 | none | 0.520 | 0.685 | 0.765 | 0.846 | 0.622 | 0.171 | 0.384 |
| adaptive | BM25 | none | 0.504 | 0.683 | 0.759 | 0.852 | 0.612 | 0.148 | 0.409 |
| semantic | Dense MPNet | none | 0.372 | 0.641 | 0.730 | 0.828 | 0.523 | 0.060 | 0.317 |
| adaptive | Dense MPNet | none | 0.411 | 0.628 | 0.724 | 0.804 | 0.541 | 0.093 | 0.326 |
| fixed | Dense MPNet | none | 0.426 | 0.594 | 0.683 | 0.772 | 0.530 | 0.118 | 0.292 |

## Selected configuration on the held-out test set (reported once)

| Chunking | Retriever | Reranker | R@1 | R@3 | R@5 | R@10 | MRR@10 | IoU@5 | WP@5 |
|---|---|---|---|---|---|---|---|---|---|
| fixed | Hybrid E5 | bge | 0.704 | 0.861 | 0.930 | 0.957 | 0.796 | 0.247 | 0.529 |

## Effect of the reranker (pool)

| Configuration | R@5 without | R@5 with | MRR@10 without | MRR@10 with | WP@5 without | WP@5 with |
|---|---|---|---|---|---|---|
| fixed / Hybrid E5 | 0.887 | 0.891 | 0.719 | 0.786 | 0.468 | 0.497 |
| adaptive / Hybrid E5 | 0.878 | 0.887 | 0.727 | 0.761 | 0.478 | 0.486 |
| fixed / Hybrid BGE-M3 | 0.880 | 0.883 | 0.719 | 0.778 | 0.456 | 0.483 |

## Selected configuration by question source

| Split | Source | n | R@5 | MRR@10 |
|---|---|---|---|---|
| train_pool | AI-generated | 154 | 0.955 | 0.824 |
| train_pool | Human | 291 | 0.887 | 0.792 |
| train_pool | SDAIA | 15 | 0.333 | 0.276 |
| test | AI-generated | 39 | 0.949 | 0.870 |
| test | Human | 73 | 0.945 | 0.786 |
| test | SDAIA | 3 | 0.333 | 0.067 |

## Best pool Recall@5 per factor level

| Factor | Level | Best R@5 |
|---|---|---|
| chunking | fixed | 0.891 |
| chunking | adaptive | 0.887 |
| chunking | semantic | 0.870 |
| retriever | Hybrid E5 | 0.891 |
| retriever | Hybrid BGE-M3 | 0.883 |
| retriever | Dense E5 | 0.863 |
| retriever | Dense BGE-M3 | 0.854 |
| retriever | Hybrid MPNet | 0.820 |
| retriever | BM25 | 0.780 |
| retriever | Dense MPNet | 0.730 |
