# When is SLM-guided traversal worth the inference cost?

This analysis uses the team’s frozen retrieval results. It compares retrieval quality and cost across passage budgets and traces one example from the saved pilot runs.

## Findings for the recording

- On the full 1,704-question test set at budget 4, SLM traversal increased mean ID Recall from **0.3207 to 0.3609** versus score-greedy traversal, a gain of **4.02 percentage points**. It added 3.71 passages on average and used 3.82 SLM calls and 7,976 SLM tokens per question. [Frozen Table T1](https://github.com/OM152002/Budget-Aware-Training-Free-RAG/blob/9ff351a/analysis/tables/T1.md)
- On the same 300-question subset, score-greedy at budget 8 achieved **0.3441** recall in **10.44 seconds** per question. SLM traversal at budget 4 achieved **0.3437** in **36.19 seconds** and added **3.61** passages versus greedy’s **8.00**. This cross-budget comparison illustrates how reducing the number of passages can still increase retrieval time. [Frozen Table T3a](https://github.com/OM152002/Budget-Aware-Training-Free-RAG/blob/9ff351a/analysis/tables/T3.md)
- Among the 11 settings with reported timings on SUB-300, the fastest observed setting meeting **0.30** recall was SAGE one-shot at budget 8, **0.33** was score-greedy at budget 8, and **0.35** was SLM traversal at budget 8. No measured setting reached **0.38**. These are descriptive targets applied to point estimates. Flat retrieval at budget 8 also cleared 0.35 recall, with no comparable timing in T3a. [Generated tables](results.md)

## One recorded traversal path

**Question** `b35ea988f8953c9b`, “The 2005 International Basketball League champion is from what state?”

Both methods started with the same three seed passages and the same ranked first candidate list. Both added four passages. These are shortened labels for the original passage IDs.

| Expansion | Score-greedy traversal | SLM traversal |
|---:|---|---|
| 1 | Dani Lins (rank 1) | International Basketball League overview (rank 3) |
| 2 | Kuwait men’s national basketball team | Kankakee County Soldiers |
| 3 | Kara Solmundson | **Battle Creek Knights** (annotated gold, rank 16) |
| 4 | International Basketball League overview | Gary Splash |

The gold passage was absent from the first top-20 list. It appeared in the SLM’s second candidate list after the league overview was added, and the SLM selected it on its third expansion. SLM traversal retrieved the single annotated passage (ID Recall 1.0). Greedy traversal retrieved zero (ID Recall 0.0). This selected example is from PILOT-50, falls outside SUB-300, and illustrates one path through the graph. [SLM step trace](https://github.com/OM152002/Budget-Aware-Training-Free-RAG/blob/9ff351a/adaptive_traversal/runs/heldout50_k3_m20_B4_v2/steps.jsonl#L21-L25) · [Greedy trace](https://github.com/OM152002/Budget-Aware-Training-Free-RAG/blob/9ff351a/baselines/runs/heldout50_baselines/runs.jsonl#L19) · [Gold labels](https://github.com/OM152002/Budget-Aware-Training-Free-RAG/blob/9ff351a/analysis/scores/question_info.jsonl#L1196)

## Reproduce the tables

From this folder, run `python3 compare_cost.py` to print both Markdown tables. The script reads the included copy of the [frozen T3 CSV](https://github.com/OM152002/Budget-Aware-Training-Free-RAG/blob/9ff351a/analysis/tables/T3.csv) and uses Python’s standard library. Use `python3 compare_cost.py --targets 0.29 0.34 0.36` to try different recall targets. The selection rule takes the lowest reported mean latency among settings meeting a target. Equal timings favor higher recall, then the smaller nominal passage budget.

T3a has recall for score-greedy at budget 4. Its latency is unavailable because the budget-4 result was derived from the budget-8 run. A directly timed SUB-300 run requires the seed rankings, reconstructed graph, and processed SAGE passages. [Timing rules and artifact requirements](https://github.com/OM152002/Budget-Aware-Training-Free-RAG/blob/9ff351a/ANALYSIS_PLAN.md)
