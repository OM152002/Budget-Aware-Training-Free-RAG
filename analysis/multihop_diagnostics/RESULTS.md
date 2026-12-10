# Multi-hop and stopping diagnostics (TEST-1704, B = 4)

Post-hoc, descriptive, computed only from the frozen traversal logs. Gold is used for evaluation only. No statistical tests.

## A. Gold hidden at the first step, then exposed by traversal

Counts are remaining gold passages (gold not already in the seeds), unless marked as questions.

| | SLM (M5) | SAGE-score greedy (M4) |
|---|---|---|
| Questions with remaining gold | 1322 | 1322 |
| Remaining gold passages | 1764 | 1764 |
| Visible in the step-1 top 20 | 326 | 326 |
|   of which retrieved | 180 / 326 (55%) | 135 / 326 (41%) |
| Hidden at step 1 | 1438 | 1438 |
| Hidden, then exposed at a later step | 125 | 110 |
|   newly reachable (not a seed neighbour) | 109 | 95 |
|     of which retrieved | 55 / 109 (50%) | 40 / 95 (42%) |
|   re-ranked into the top 20 (seed neighbour) | 16 | 15 |
|     of which retrieved | 10 / 16 (62%) | 0 / 15 (0%) |
| Questions where hidden gold was exposed later | 122 | 106 |
| Questions where exposed gold was then retrieved | 64 | 40 |
| Check: total new gold retrieved (= T5b) | 245 | 175 |

First step at which hidden gold became visible (SLM): {2: 54, 3: 38, 4: 33}; greedy: {2: 46, 3: 33, 4: 31}.

## B. Stopping

- SLM stops (all questions): 187. Stops with some labelled gold still not retrieved: 113. Of those, stops where that gold was a candidate in the top 20 at the moment of stopping: 19.

## C. Does depth follow need?

Mean expansions and stop rate by post-hoc category (category from T5c; the controller never saw it).

| Category | n | SLM mean expansions | SLM stop rate |
|---|---|---|---|
| all_gold_in_seeds | 382 | 3.539 | 0.162 |
| reachable_filtered | 111 | 3.856 | 0.045 |
| reachable_top20 | 304 | 3.776 | 0.105 |
| unreachable_1hop | 907 | 3.738 | 0.097 |

## Caveats

- 'Newly reachable' uses the reconstructed graph: gold that is not a neighbour of any seed can only enter the candidates through an explored passage.
- 'Re-ranked' gold was a seed neighbour that entered the top 20 later, because the candidate set changed as passages were explored.
- B = 4 caps depth, so section C can show whether stopping tracks need, but not how deep the controller would go without a cap.
- Gold labels mark answer passages, not every passage needed to reach them; 'sufficient' here means 'all labelled gold retrieved'.
