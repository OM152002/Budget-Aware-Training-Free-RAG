# Precision versus recall: M0–M5

Post-hoc retrieval evaluation using the frozen ID-based gold labels. M0–M4 are baselines; M5 is the proposed method.

## Methodology

For each question, G is the set of gold chunk IDs, R is the retrieved list, TP = |G ∩ set(R)|. Each gold ID is credited at most once.

- Micro slot precision = ΣTP / Σlen(R); repeated retrieval slots count toward the cost but cannot earn extra credit.
- Micro recall = ΣTP / Σ|G|; macro recall = mean(TP / |G|), the existing project's primary recall metric.
- Micro slot F1 = harmonic mean of micro slot precision and micro recall (for M3, mean of seed-level F1).
- Standard set precision = TP / |set(R)|; micro pools counts, macro averages the question-level ratios.
- Counts from committed data: TP = seed gold hits + `new_gold_total`; retrieved slots = 3n + n × `expansions_mean`. The latter is verified to represent an integer count for each individual run.
- M3 averages metrics independently across seeds 0, 1, 2; M2 uses its faithful variant. All comparisons share the same question population. M0 uses B=0 and is repeated as a reference; M5's own B=4 run is the reference in matched-expansion comparisons.

**Data availability:** The public checkout excludes `analysis/scores/per_question.jsonl`. Micro slot precision and both recall variants are exactly recoverable from the committed aggregates and gold/seed IDs. Standard set precision equals slot precision if retrieved IDs are unique; this cannot be independently checked for all runs from the public files. Exact set and macro precision are therefore unavailable except for M0. Restore the original per-question scores to calculate them; no estimates are substituted.

## Results

All values are proportions (0–1); higher is better. F1 compares micro metrics with the same averaging scheme. Missing methods were not evaluated on that population/budget.

### TEST-1704 — B=4, maximum budget (n=1704)

| Method | Micro slot precision | Micro recall | Micro slot F1 | Macro recall | Micro set precision | Macro set precision |
|---|---:|---:|---:|---:|---:|---:|
| M0 Seeds only | 0.0935 | 0.2132 | 0.1300 | 0.2409 | 0.0935 | 0.0935 |
| M1 Flat retrieval | 0.0574 | 0.3055 | 0.0967 | 0.3341 | — | — |
| M2 SAGE one-shot (faithful) | 0.0530 | 0.2810 | 0.0892 | 0.3109 | — | — |
| M3 Random (3-seed mean) | 0.0460 | 0.2444 | 0.0774 | 0.2706 | — | — |
| M4 SAGE-score greedy | 0.0548 | 0.2913 | 0.0922 | 0.3207 | — | — |
| M5 SLM controller | 0.0633 | 0.3225 | 0.1058 | 0.3609 | — | — |

### TEST-1704 — B=1, maximum budget (n=1704)

| Method | Micro slot precision | Micro recall | Micro slot F1 | Macro recall | Micro set precision | Macro set precision |
|---|---:|---:|---:|---:|---:|---:|
| M0 Seeds only | 0.0935 | 0.2132 | 0.1300 | 0.2409 | 0.0935 | 0.0935 |
| M1 Flat retrieval | 0.0791 | 0.2404 | 0.1190 | 0.2712 | — | — |
| M2 SAGE one-shot (faithful) | 0.0773 | 0.2351 | 0.1164 | 0.2653 | — | — |
| M3 Random (3-seed mean) | 0.0729 | 0.2215 | 0.1097 | 0.2494 | — | — |
| M4 SAGE-score greedy | 0.0775 | 0.2355 | 0.1166 | 0.2653 | — | — |

### TEST-1704 — B=2, maximum budget (n=1704)

| Method | Micro slot precision | Micro recall | Micro slot F1 | Macro recall | Micro set precision | Macro set precision |
|---|---:|---:|---:|---:|---:|---:|
| M0 Seeds only | 0.0935 | 0.2132 | 0.1300 | 0.2409 | 0.0935 | 0.0935 |
| M1 Flat retrieval | 0.0696 | 0.2645 | 0.1102 | 0.2957 | — | — |
| M2 SAGE one-shot (faithful) | 0.0669 | 0.2538 | 0.1058 | 0.2828 | — | — |
| M3 Random (3-seed mean) | 0.0607 | 0.2304 | 0.0960 | 0.2575 | — | — |
| M4 SAGE-score greedy | 0.0677 | 0.2574 | 0.1072 | 0.2866 | — | — |

### TEST-1704 — B=8, maximum budget (n=1704)

| Method | Micro slot precision | Micro recall | Micro slot F1 | Macro recall | Micro set precision | Macro set precision |
|---|---:|---:|---:|---:|---:|---:|
| M0 Seeds only | 0.0935 | 0.2132 | 0.1300 | 0.2409 | 0.0935 | 0.0935 |
| M1 Flat retrieval | 0.0435 | 0.3640 | 0.0778 | 0.3872 | — | — |
| M2 SAGE one-shot (faithful) | 0.0388 | 0.3216 | 0.0692 | 0.3467 | — | — |
| M4 SAGE-score greedy | 0.0397 | 0.3314 | 0.0708 | 0.3558 | — | — |

### TEST-1704 — B=4, matched expansions (n=1704)

| Method | Micro slot precision | Micro recall | Micro slot F1 | Macro recall | Micro set precision | Macro set precision |
|---|---:|---:|---:|---:|---:|---:|
| M0 Seeds only | 0.0935 | 0.2132 | 0.1300 | 0.2409 | 0.0935 | 0.0935 |
| M1 Flat retrieval | 0.0581 | 0.2962 | 0.0971 | 0.3287 | — | — |
| M2 SAGE one-shot (faithful) | 0.0541 | 0.2752 | 0.0904 | 0.3076 | — | — |
| M3 Random (3-seed mean) | 0.0474 | 0.2415 | 0.0792 | 0.2698 | — | — |
| M4 SAGE-score greedy | 0.0557 | 0.2841 | 0.0932 | 0.3163 | — | — |
| M5 SLM controller | 0.0633 | 0.3225 | 0.1058 | 0.3609 | — | — |

### NEW-1654 — B=4, maximum budget (n=1654)

| Method | Micro slot precision | Micro recall | Micro slot F1 | Macro recall | Micro set precision | Macro set precision |
|---|---:|---:|---:|---:|---:|---:|
| M0 Seeds only | 0.0933 | 0.2123 | 0.1296 | 0.2406 | 0.0933 | 0.0933 |
| M1 Flat retrieval | 0.0575 | 0.3054 | 0.0968 | 0.3345 | — | — |
| M2 SAGE one-shot (faithful) | 0.0529 | 0.2801 | 0.0890 | 0.3109 | — | — |
| M3 Random (3-seed mean) | 0.0459 | 0.2435 | 0.0772 | 0.2704 | — | — |
| M4 SAGE-score greedy | 0.0546 | 0.2898 | 0.0919 | 0.3201 | — | — |
| M5 SLM controller | 0.0632 | 0.3214 | 0.1057 | 0.3607 | — | — |

### NEW-1654 — B=1, maximum budget (n=1654)

| Method | Micro slot precision | Micro recall | Micro slot F1 | Macro recall | Micro set precision | Macro set precision |
|---|---:|---:|---:|---:|---:|---:|
| M0 Seeds only | 0.0933 | 0.2123 | 0.1296 | 0.2406 | 0.0933 | 0.0933 |
| M1 Flat retrieval | 0.0789 | 0.2393 | 0.1187 | 0.2706 | — | — |
| M2 SAGE one-shot (faithful) | 0.0772 | 0.2343 | 0.1162 | 0.2651 | — | — |
| M3 Random (3-seed mean) | 0.0728 | 0.2207 | 0.1094 | 0.2492 | — | — |
| M4 SAGE-score greedy | 0.0774 | 0.2348 | 0.1164 | 0.2651 | — | — |

### NEW-1654 — B=2, maximum budget (n=1654)

| Method | Micro slot precision | Micro recall | Micro slot F1 | Macro recall | Micro set precision | Macro set precision |
|---|---:|---:|---:|---:|---:|---:|
| M0 Seeds only | 0.0933 | 0.2123 | 0.1296 | 0.2406 | 0.0933 | 0.0933 |
| M1 Flat retrieval | 0.0695 | 0.2636 | 0.1100 | 0.2953 | — | — |
| M2 SAGE one-shot (faithful) | 0.0668 | 0.2531 | 0.1057 | 0.2829 | — | — |
| M3 Random (3-seed mean) | 0.0605 | 0.2294 | 0.0958 | 0.2572 | — | — |
| M4 SAGE-score greedy | 0.0676 | 0.2563 | 0.1070 | 0.2861 | — | — |

### NEW-1654 — B=8, maximum budget (n=1654)

| Method | Micro slot precision | Micro recall | Micro slot F1 | Macro recall | Micro set precision | Macro set precision |
|---|---:|---:|---:|---:|---:|---:|
| M0 Seeds only | 0.0933 | 0.2123 | 0.1296 | 0.2406 | 0.0933 | 0.0933 |
| M1 Flat retrieval | 0.0436 | 0.3636 | 0.0778 | 0.3871 | — | — |
| M2 SAGE one-shot (faithful) | 0.0387 | 0.3205 | 0.0691 | 0.3464 | — | — |
| M4 SAGE-score greedy | 0.0396 | 0.3306 | 0.0708 | 0.3557 | — | — |

### NEW-1654 — B=4, matched expansions (n=1654)

| Method | Micro slot precision | Micro recall | Micro slot F1 | Macro recall | Micro set precision | Macro set precision |
|---|---:|---:|---:|---:|---:|---:|
| M0 Seeds only | 0.0933 | 0.2123 | 0.1296 | 0.2406 | 0.0933 | 0.0933 |
| M1 Flat retrieval | 0.0583 | 0.2962 | 0.0974 | 0.3295 | — | — |
| M2 SAGE one-shot (faithful) | 0.0540 | 0.2742 | 0.0903 | 0.3075 | — | — |
| M3 Random (3-seed mean) | 0.0473 | 0.2404 | 0.0790 | 0.2695 | — | — |
| M4 SAGE-score greedy | 0.0556 | 0.2824 | 0.0928 | 0.3156 | — | — |
| M5 SLM controller | 0.0632 | 0.3214 | 0.1057 | 0.3607 | — | — |

### SUB-300 — B=4, maximum budget (n=300)

| Method | Micro slot precision | Micro recall | Micro slot F1 | Macro recall | Micro set precision | Macro set precision |
|---|---:|---:|---:|---:|---:|---:|
| M0 Seeds only | 0.0889 | 0.2000 | 0.1231 | 0.2263 | 0.0889 | 0.0889 |
| M1 Flat retrieval | 0.0557 | 0.2925 | 0.0936 | 0.3214 | — | — |
| M2 SAGE one-shot (faithful) | 0.0492 | 0.2575 | 0.0826 | 0.2906 | — | — |
| M3 Random (3-seed mean) | 0.0437 | 0.2292 | 0.0733 | 0.2552 | — | — |
| M4 SAGE-score greedy | 0.0510 | 0.2675 | 0.0856 | 0.2961 | — | — |
| M5 SLM controller | 0.0605 | 0.3000 | 0.1007 | 0.3437 | — | — |

### SUB-300 — B=1, maximum budget (n=300)

| Method | Micro slot precision | Micro recall | Micro slot F1 | Macro recall | Micro set precision | Macro set precision |
|---|---:|---:|---:|---:|---:|---:|
| M0 Seeds only | 0.0889 | 0.2000 | 0.1231 | 0.2263 | 0.0889 | 0.0889 |
| M1 Flat retrieval | 0.0767 | 0.2300 | 0.1150 | 0.2632 | — | — |
| M2 SAGE one-shot (faithful) | 0.0742 | 0.2225 | 0.1113 | 0.2513 | — | — |
| M3 Random (3-seed mean) | 0.0697 | 0.2092 | 0.1046 | 0.2355 | — | — |
| M4 SAGE-score greedy | 0.0758 | 0.2275 | 0.1138 | 0.2563 | — | — |
| M5 SLM controller | 0.0851 | 0.2500 | 0.1270 | 0.2820 | — | — |

### SUB-300 — B=2, maximum budget (n=300)

| Method | Micro slot precision | Micro recall | Micro slot F1 | Macro recall | Micro set precision | Macro set precision |
|---|---:|---:|---:|---:|---:|---:|
| M0 Seeds only | 0.0889 | 0.2000 | 0.1231 | 0.2263 | 0.0889 | 0.0889 |
| M1 Flat retrieval | 0.0680 | 0.2550 | 0.1074 | 0.2853 | — | — |
| M2 SAGE one-shot (faithful) | 0.0620 | 0.2325 | 0.0979 | 0.2620 | — | — |
| M3 Random (3-seed mean) | 0.0580 | 0.2175 | 0.0916 | 0.2438 | — | — |
| M4 SAGE-score greedy | 0.0653 | 0.2450 | 0.1032 | 0.2722 | — | — |
| M5 SLM controller | 0.0724 | 0.2650 | 0.1137 | 0.2970 | — | — |

### SUB-300 — B=8, maximum budget (n=300)

| Method | Micro slot precision | Micro recall | Micro slot F1 | Macro recall | Micro set precision | Macro set precision |
|---|---:|---:|---:|---:|---:|---:|
| M0 Seeds only | 0.0889 | 0.2000 | 0.1231 | 0.2263 | 0.0889 | 0.0889 |
| M1 Flat retrieval | 0.0430 | 0.3550 | 0.0768 | 0.3764 | — | — |
| M2 SAGE one-shot (faithful) | 0.0366 | 0.3000 | 0.0652 | 0.3252 | — | — |
| M3 Random (3-seed mean) | 0.0312 | 0.2575 | 0.0557 | 0.2851 | — | — |
| M4 SAGE-score greedy | 0.0385 | 0.3175 | 0.0686 | 0.3441 | — | — |
| M5 SLM controller | 0.0440 | 0.3300 | 0.0776 | 0.3770 | — | — |

### SUB-300 — B=4, matched expansions (n=300)

| Method | Micro slot precision | Micro recall | Micro slot F1 | Macro recall | Micro set precision | Macro set precision |
|---|---:|---:|---:|---:|---:|---:|
| M0 Seeds only | 0.0889 | 0.2000 | 0.1231 | 0.2263 | 0.0889 | 0.0889 |
| M1 Flat retrieval | 0.0559 | 0.2775 | 0.0931 | 0.3153 | — | — |
| M2 SAGE one-shot (faithful) | 0.0505 | 0.2500 | 0.0840 | 0.2853 | — | — |
| M3 Random (3-seed mean) | 0.0447 | 0.2217 | 0.0744 | 0.2532 | — | — |
| M4 SAGE-score greedy | 0.0514 | 0.2550 | 0.0856 | 0.2887 | — | — |
| M5 SLM controller | 0.0605 | 0.3000 | 0.1007 | 0.3437 | — | — |

## Interpretation

- On TEST-1704 at B=4, M0 has the highest micro slot precision (0.0935); M5 has the highest micro recall (0.3225); M0 has the highest micro slot F1 (0.1300).
- M5 compared with M0: micro recall changes from 0.2132 to 0.3225, and slot precision from 0.0935 to 0.0633. More retrieved evidence can dilute precision even when it improves recall.
- The budget sweep is a comparison of discrete operating points, not a confidence-threshold PR curve. No average precision, PR-AUC, or significance claims are made.
- Gold IDs are annotated evidence, not a complete relevance judgment; unannotated but useful passages count as non-gold. This is retrieval precision, not answer-generation accuracy.

## Reproduce

From the repository root:

```bash
python analysis/precision_recall.py
python -m unittest discover -s analysis -p test_precision_recall.py
```

Inputs: `analysis/scores/question_info.jsonl`, `aggregates.json`, `scoring_manifest.json`, and optionally the original `per_question.jsonl`. Outputs: this Markdown report and `analysis/precision_recall/results.csv` (all available conditions and individual M3 seeds). Frozen artifacts are not modified.
