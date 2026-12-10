# Post-hoc baseline: Personalized PageRank expansion (HippoRAG-style)

Added after the midterm review and **outside the frozen experiment plan**. It uses the frozen graph, seeds and duplicate rule, calls no language model, and uses gold only for scoring. Damping 0.5 (HippoRAG's value), fixed before any result was seen and not tuned. p-values are raw sign-test values, not part of any Holm family.

## ID Recall

| Set | B=1 | B=2 | B=4 | B=8 |
|---|---|---|---|---|
| TEST-1704 | 0.2541 | 0.2663 | 0.2773 | 0.3008 |
| NEW-1654 | 0.2538 | 0.2664 | 0.2777 | 0.3019 |
| SUB-300 | 0.2319 | 0.2461 | 0.2533 | 0.2707 |

## Paired differences (reference method minus PPR)

| Comparison | Reference recall | Δ [95% CI] | W/T/L | raw p |
|---|---|---|---|---|
| M4 SAGE-score greedy - PPR | TEST-1704 B=1 | 0.2653 | +0.0112 [+0.0031, +0.0192] | 43/1632/29 | 0.12 |
| M1 flat - PPR | TEST-1704 B=1 | 0.2712 | +0.0170 [+0.0081, +0.0264] | 54/1621/29 | 0.008 |
| M2 SAGE one-shot - PPR | TEST-1704 B=1 | 0.2653 | +0.0111 [+0.0030, +0.0192] | 41/1635/28 | 0.15 |
| M4 SAGE-score greedy - PPR | TEST-1704 B=2 | 0.2866 | +0.0202 [+0.0095, +0.0312] | 77/1581/46 | 0.0066 |
| M1 flat - PPR | TEST-1704 B=2 | 0.2957 | +0.0294 [+0.0173, +0.0414] | 96/1558/50 | 0.00018 |
| M2 SAGE one-shot - PPR | TEST-1704 B=2 | 0.2828 | +0.0164 [+0.0063, +0.0266] | 69/1591/44 | 0.024 |
| M5 SLM - PPR | TEST-1704 B=4 | 0.3609 | +0.0836 [+0.0689, +0.0982] | 186/1485/33 | 4.5e-27 |
| M4 SAGE-score greedy - PPR | TEST-1704 B=4 | 0.3207 | +0.0433 [+0.0309, +0.0561] | 125/1531/48 | 4.2e-09 |
| M1 flat - PPR | TEST-1704 B=4 | 0.3341 | +0.0568 [+0.0424, +0.0714] | 161/1489/54 | 1.5e-13 |
| M2 SAGE one-shot - PPR | TEST-1704 B=4 | 0.3109 | +0.0336 [+0.0214, +0.0461] | 107/1547/50 | 6.3e-06 |
| M4 SAGE-score greedy - PPR | TEST-1704 B=8 | 0.3558 | +0.0550 [+0.0406, +0.0698] | 163/1479/62 | 1.2e-11 |
| M1 flat - PPR | TEST-1704 B=8 | 0.3872 | +0.0863 [+0.0695, +0.1038] | 230/1409/65 | 8.9e-23 |
| M2 SAGE one-shot - PPR | TEST-1704 B=8 | 0.3467 | +0.0458 [+0.0322, +0.0598] | 142/1502/60 | 7.6e-09 |
| M4 SAGE-score greedy - PPR | NEW-1654 B=1 | 0.2651 | +0.0113 [+0.0033, +0.0195] | 42/1585/27 | 0.091 |
| M1 flat - PPR | NEW-1654 B=1 | 0.2706 | +0.0168 [+0.0079, +0.0261] | 52/1575/27 | 0.0066 |
| M2 SAGE one-shot - PPR | NEW-1654 B=1 | 0.2651 | +0.0113 [+0.0033, +0.0196] | 40/1588/26 | 0.11 |
| M4 SAGE-score greedy - PPR | NEW-1654 B=2 | 0.2861 | +0.0198 [+0.0090, +0.0308] | 74/1536/44 | 0.0073 |
| M1 flat - PPR | NEW-1654 B=2 | 0.2953 | +0.0289 [+0.0167, +0.0412] | 93/1513/48 | 0.00019 |
| M2 SAGE one-shot - PPR | NEW-1654 B=2 | 0.2829 | +0.0165 [+0.0064, +0.0269] | 67/1545/42 | 0.021 |
| M5 SLM - PPR | NEW-1654 B=4 | 0.3607 | +0.0831 [+0.0683, +0.0980] | 180/1442/32 | 3.3e-26 |
| M4 SAGE-score greedy - PPR | NEW-1654 B=4 | 0.3201 | +0.0424 [+0.0292, +0.0558] | 120/1487/47 | 1.5e-08 |
| M1 flat - PPR | NEW-1654 B=4 | 0.3345 | +0.0568 [+0.0423, +0.0715] | 157/1445/52 | 1.9e-13 |
| M2 SAGE one-shot - PPR | NEW-1654 B=4 | 0.3109 | +0.0332 [+0.0207, +0.0460] | 104/1501/49 | 1e-05 |
| M4 SAGE-score greedy - PPR | NEW-1654 B=8 | 0.3557 | +0.0538 [+0.0387, +0.0691] | 157/1436/61 | 6.1e-11 |
| M1 flat - PPR | NEW-1654 B=8 | 0.3871 | +0.0852 [+0.0681, +0.1027] | 223/1367/64 | 8.8e-22 |
| M2 SAGE one-shot - PPR | NEW-1654 B=8 | 0.3464 | +0.0445 [+0.0304, +0.0590] | 137/1457/60 | 4.2e-08 |
| M5 SLM - PPR | SUB-300 B=1 | 0.2820 | +0.0501 [+0.0258, +0.0761] | 20/275/5 | 0.0041 |
| M4 SAGE-score greedy - PPR | SUB-300 B=1 | 0.2563 | +0.0245 [+0.0069, +0.0450] | 11/284/5 | 0.21 |
| M1 flat - PPR | SUB-300 B=1 | 0.2632 | +0.0314 [+0.0111, +0.0544] | 11/285/4 | 0.12 |
| M2 SAGE one-shot - PPR | SUB-300 B=1 | 0.2513 | +0.0195 [+0.0031, +0.0383] | 9/286/5 | 0.42 |
| M5 SLM - PPR | SUB-300 B=2 | 0.2970 | +0.0509 [+0.0239, +0.0797] | 19/275/6 | 0.015 |
| M4 SAGE-score greedy - PPR | SUB-300 B=2 | 0.2722 | +0.0261 [+0.0031, +0.0512] | 13/280/7 | 0.26 |
| M1 flat - PPR | SUB-300 B=2 | 0.2853 | +0.0392 [+0.0100, +0.0689] | 19/272/9 | 0.087 |
| M2 SAGE one-shot - PPR | SUB-300 B=2 | 0.2620 | +0.0159 [-0.0047, +0.0379] | 9/284/7 | 0.8 |
| M5 SLM - PPR | SUB-300 B=4 | 0.3437 | +0.0904 [+0.0551, +0.1279] | 32/261/7 | 7e-05 |
| M4 SAGE-score greedy - PPR | SUB-300 B=4 | 0.2961 | +0.0428 [+0.0161, +0.0714] | 18/275/7 | 0.043 |
| M1 flat - PPR | SUB-300 B=4 | 0.3214 | +0.0681 [+0.0344, +0.1033] | 29/262/9 | 0.0017 |
| M2 SAGE one-shot - PPR | SUB-300 B=4 | 0.2906 | +0.0373 [+0.0111, +0.0651] | 16/277/7 | 0.093 |
| M5 SLM - PPR | SUB-300 B=8 | 0.3770 | +0.1063 [+0.0676, +0.1474] | 40/251/9 | 9.3e-06 |
| M4 SAGE-score greedy - PPR | SUB-300 B=8 | 0.3441 | +0.0734 [+0.0362, +0.1114] | 31/257/12 | 0.0054 |
| M1 flat - PPR | SUB-300 B=8 | 0.3764 | +0.1057 [+0.0652, +0.1483] | 42/249/9 | 3.4e-06 |
| M2 SAGE one-shot - PPR | SUB-300 B=8 | 0.3252 | +0.0545 [+0.0222, +0.0878] | 24/266/10 | 0.024 |

## TEST-1704, B=4

- Mean latency per question: 17 ms (graph PageRank only, on CPU).
- New gold found: 95 one hop from the seeds, 1 two or more hops away.
- ID Recall by post-hoc category: all_gold_in_seeds (n=382) 1.0000; reachable_filtered (n=111) 0.1126; reachable_top20 (n=304) 0.2197; unreachable_1hop (n=907) 0.0124.
