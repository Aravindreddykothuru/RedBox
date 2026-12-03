# Knowledge-graph features and calibration: ml-32m

The served ranker retrained with five knowledge-graph features (directors, cast, writers, composers and studios from Wikidata), against the current ranker, on the same 15,000 sampled test users as the export. Reproduce: `recsys kg` then `recsys kg-ranker -c ml-32m`.

| model | NDCG@10 | Recall@10 | HR@10 | P@10 | MRR@10 | MAP@10 | NDCG@20 | Recall@20 | Coverage@10 | Novelty@10 | ILD@10 | ARP@10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Red Box hybrid + knowledge graph | **0.1325** | **0.1388** | **0.4927** | **0.0795** | **0.2301** | **0.0723** | **0.1547** | **0.2121** | **0.4277** | 3.9942 | 0.7062 | 4490.3 |
| Red Box hybrid | 0.1293 | 0.1359 | 0.4841 | 0.0776 | 0.2262 | 0.0703 | 0.1514 | 0.2086 | 0.4251 | **4.0078** | **0.7074** | 4410.7 |

Paired Wilcoxon on per-user NDCG@10: +2.5%, users better / worse / tied 3577 / 3183 / 8240, p = 1.5e-06. Installed in the bundle: yes.

## Calibrated recommendations (Steck, 2018)

The top 10 re-ranked so its genre mix follows the user's history; lambda = 0 is the ranker's order. Miscalibration is KL(p || q~), lower is better.

| lambda | NDCG@10 | HR@10 | miscalibration (KL) | ILD@10 | coverage@10 |
|---:|---:|---:|---:|---:|---:|
| 0.0000 | **0.1325** | 0.4927 | 0.7019 | 0.7062 | 0.4277 |
| 0.0200 | 0.1324 | 0.4934 | 0.6699 | 0.7095 | 0.4276 |
| 0.0500 | 0.1321 | **0.4940** | 0.6238 | 0.7143 | 0.4267 |
| 0.1000 | 0.1305 | 0.4938 | 0.5561 | 0.7220 | 0.4256 |
| 0.2000 | 0.1262 | 0.4929 | 0.4463 | 0.7337 | 0.4230 |
| 0.3000 | 0.1196 | 0.4911 | 0.3649 | 0.7412 | 0.4190 |
| 0.5000 | 0.1081 | 0.4785 | 0.2468 | 0.7517 | 0.4125 |
| 0.7000 | 0.0960 | 0.4623 | 0.1578 | **0.7581** | 0.4118 |
| 0.9000 | 0.0781 | 0.4145 | 0.0829 | 0.7542 | 0.4071 |

Served: lambda = 0.05 (the strongest that costs at most 1% NDCG@10).
