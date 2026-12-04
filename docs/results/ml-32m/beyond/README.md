# Beyond today's apps: ml-32m

Reproduce: `recsys beyond-eval -c ml-32m` (README only: add `--readme-only`).

## Taste bridge: films in a language the viewer rarely watches

Test viewers with under 20% of their history in a language who went on to like a film in it. All of the language's films are ranked; the bridge uses the shared iALS taste space. Over all languages the bridge's NDCG@10 is +21.7% against the language's most popular films.

| language | method | users | NDCG@10 | hit@10 |
|---|---|---:|---:|---:|
| all | Popular in the language | 9346 | 0.357 | 0.579 |
| all | Random | 9346 | 0.031 | 0.085 |
| all | Taste bridge (iALS taste space) | 9346 | 0.434 | 0.695 |
| French | Popular in the language | 1825 | 0.311 | 0.538 |
| French | Random | 1825 | 0.017 | 0.051 |
| French | Taste bridge (iALS taste space) | 1825 | 0.392 | 0.653 |
| German | Popular in the language | 754 | 0.343 | 0.607 |
| German | Random | 754 | 0.043 | 0.117 |
| German | Taste bridge (iALS taste space) | 754 | 0.478 | 0.763 |
| Hindi | Popular in the language | 289 | 0.621 | 0.844 |
| Hindi | Random | 289 | 0.069 | 0.173 |
| Hindi | Taste bridge (iALS taste space) | 289 | 0.628 | 0.824 |
| Italian | Popular in the language | 1260 | 0.382 | 0.632 |
| Italian | Random | 1260 | 0.034 | 0.083 |
| Italian | Taste bridge (iALS taste space) | 1260 | 0.485 | 0.744 |
| Japanese | Popular in the language | 1881 | 0.322 | 0.557 |
| Japanese | Random | 1881 | 0.020 | 0.063 |
| Japanese | Taste bridge (iALS taste space) | 1881 | 0.371 | 0.651 |
| Korean | Popular in the language | 871 | 0.703 | 0.893 |
| Korean | Random | 871 | 0.078 | 0.189 |
| Korean | Taste bridge (iALS taste space) | 871 | 0.642 | 0.862 |
| Russian | Popular in the language | 264 | 0.322 | 0.489 |
| Russian | Random | 264 | 0.038 | 0.110 |
| Russian | Taste bridge (iALS taste space) | 264 | 0.397 | 0.617 |
| Spanish | Popular in the language | 2202 | 0.246 | 0.443 |
| Spanish | Random | 2202 | 0.023 | 0.066 |
| Spanish | Taste bridge (iALS taste space) | 2202 | 0.375 | 0.641 |

## "What if" explanations: does removing the named film move the pick?

Each sampled viewer's top pick; the ranker is run again without the film each explanation names. `rank after` is 1000 when the pick leaves the candidates. A faithful explanation names a film whose absence moves the pick.

| method | explanations | median rank after | left the top 10 | no effect |
|---|---:|---:|---:|---:|
| Counterfactual (what if) | 200 | 8.000 | 0.415 | 0.060 |
| Random liked film | 200 | 1.000 | 0.015 | 0.740 |
| Template reason (Because you liked X) | 157 | 3.000 | 0.287 | 0.248 |

## Steering: how far each control moves a top 10

| control | mean change vs the plain list | viewers |
|---|---:|---:|
| newer (era +1): mean year | 9.368 | 100 |
| older (era -1): mean year | -22.619 | 100 |
| more popular: popularity percentile | 0.055 | 100 |
| more niche: popularity percentile | -0.082 | 100 |
| Drama up: share of dramas | 0.393 | 100 |
| more like a liked film: similarity to it | 0.021 | 100 |

## Private mode: what a device downloads (once, then cached)

| films | model.json (gzip) KB | factors.bin KB |
|---:|---:|---:|
| 11634 | 219 | 2908 |
