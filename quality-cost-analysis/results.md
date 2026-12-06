# Retrieval quality and cost on SUB-300

## Same-budget comparison

| Budget | Method | Mean ID Recall | Passages added | SLM calls | SLM tokens | Latency (s) |
|---:|:---|---:|---:|---:|---:|---:|
| 1 | SAGE one-shot | 0.2513 | 1.00 | 0.00 | 0 | 0.79 |
| 1 | Score-greedy | 0.2563 | 1.00 | 0.00 | 0 | — |
| 1 | SLM traversal | 0.2820 | 0.92 | 1.00 | 1,918 | 7.69 |
| 2 | SAGE one-shot | 0.2620 | 2.00 | 0.00 | 0 | 0.79 |
| 2 | Score-greedy | 0.2722 | 2.00 | 0.00 | 0 | — |
| 2 | SLM traversal | 0.2970 | 1.88 | 1.94 | 3,850 | 15.68 |
| 4 | SAGE one-shot | 0.2906 | 3.98 | 0.00 | 0 | 0.79 |
| 4 | Score-greedy | 0.2961 | 4.00 | 0.00 | 0 | — |
| 4 | SLM traversal | 0.3437 | 3.61 | 3.77 | 7,875 | 36.19 |
| 8 | SAGE one-shot | 0.3252 | 7.93 | 0.00 | 0 | 0.79 |
| 8 | Score-greedy | 0.3441 | 8.00 | 0.00 | 0 | 10.44 |
| 8 | SLM traversal | 0.3770 | 7.00 | 7.20 | 16,508 | 77.07 |

Cost values are means per question. A dash indicates unavailable timing.
The timings cover the retrieval stage after the shared seed retrieval.

## Fastest measured setting by recall target

| Minimum mean ID Recall | Setting | Budget | Observed recall | Latency (s) |
|---:|:---|---:|---:|---:|
| 0.30 | SAGE one-shot | 8 | 0.3252 | 0.79 |
| 0.33 | Score-greedy | 8 | 0.3441 | 10.44 |
| 0.35 | SLM traversal | 8 | 0.3770 | 77.07 |
| 0.38 | No measured setting reached target | — | — | — |

Methods with at least one reported timing (11 settings): SAGE one-shot, Random traversal, Score-greedy, SLM traversal.
Targets use the source precision and the results are descriptive.
