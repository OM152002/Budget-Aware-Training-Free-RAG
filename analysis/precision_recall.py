"""Post-hoc ID precision/recall for M0–M5, without changing frozen experiments.

Run: python analysis/precision_recall.py
The public checkout supports pooled (micro) slot precision and ID recall.
If canonical per_question.jsonl is available, also compute exact set-based
precision and macro precision. Uses only the standard library.
"""
import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent.parent
METHODS = {"M0": "Seeds only", "M1": "Flat retrieval", "M2": "SAGE one-shot (faithful)",
           "M3": "Random (3-seed mean)", "M4": "SAGE-score greedy", "M5": "SLM controller"}
POPS = ("TEST-1704", "NEW-1654", "SUB-300")


def jsonl(path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def ratio(a, b):
    return a / b if b else 0.0


def f1(p, r):
    return ratio(2 * p * r, p + r)


def counts(gold, retrieved):
    """Distinct gold IDs count once; repeated retrievals consume slots."""
    g, r = set(gold), set(retrieved)
    require(bool(g), "gold set must not be empty")
    return len(g & r), len(g), len(r), len(retrieved)


def verify(path, manifest):
    expected = manifest["outputs_sha256"][path.name]
    data = path.read_bytes()
    # Git on Windows may convert LF to CRLF when checking out text files.
    # Accept only an exact hash or a hash after CRLF-to-LF normalization.
    require(hashlib.sha256(data).hexdigest() == expected or
            hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest() == expected,
            f"Scoring-manifest hash mismatch: {path}")


def key(row):
    return (row["method"], row["variant"], row["B"], row["comparison"], row["random_seed"])


def keep(row):
    return row["method"] in METHODS and (row["method"] != "M2" or row["variant"] == "faithful")


def close(a, b):
    return math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-10)


def calculate(root=ROOT):
    scores = root / "analysis" / "scores"
    manifest = json.loads((scores / "scoring_manifest.json").read_text(encoding="utf-8"))
    for name in ("question_info.jsonl", "aggregates.json"):
        verify(scores / name, manifest)
    info = {}
    for row in jsonl(scores / "question_info.jsonl"):
        q = row["query_id"]
        require(q not in info, f"Duplicate question {q}")
        require(len(set(row["gold"])) == row["n_gold"] > 0, f"Invalid gold {q}")
        require(len(row["seeds"]) == len(set(row["seeds"])) == 3, f"Invalid seeds {q}")
        info[q] = row
    populations = {p: {q for q, r in info.items() if r[f"in_{p}"]} for p in POPS}
    for p, qs in populations.items():
        require(len(qs) == manifest["populations"][p], f"Population mismatch {p}")
    raw_path = scores / "per_question.jsonl"
    raw = defaultdict(dict)
    has_raw = raw_path.exists()
    if has_raw:
        verify(raw_path, manifest)
        for row in jsonl(raw_path):
            if not keep(row):
                continue
            k, q = key(row), row["query_id"]
            require(q in info and q not in raw[k], f"Unknown/duplicate record: {k}, {q}")
            retrieved = row["retrieved_nodes"]
            require(retrieved[:3] == info[q]["seeds"], f"Seed mismatch {k}, {q}")
            c = counts(info[q]["gold"], retrieved)
            require(close(ratio(c[0], c[1]), row["id_recall"]), f"Recall mismatch {k}, {q}")
            require(c[3] == 3 + row["expansions"], f"Length mismatch {k}, {q}")
            raw[k][q] = c
    rows = []
    for a in json.loads((scores / "aggregates.json").read_text(encoding="utf-8")):
        if not keep(a):
            continue
        k = key(a)
        qs = sorted(populations[a["population"]])
        n = len(qs)
        require(n == a["n"], f"Coverage mismatch {k}")
        seed_counts = [counts(info[q]["gold"], info[q]["seeds"]) for q in qs]
        seed_tp = sum(c[0] for c in seed_counts)
        gold = sum(c[1] for c in seed_counts)
        require(close(mean(ratio(c[0], c[1]) for c in seed_counts), a["id_seed_recall"]), f"Seed recall mismatch {k}")
        expansion_slots = round(n * a["expansions_mean"])
        new_gold = round(a["new_gold_total"])
        require(close(expansion_slots, n * a["expansions_mean"]) and close(new_gold, a["new_gold_total"]), f"Noninteger count {k}")
        tp, slots = seed_tp + new_gold, 3 * n + expansion_slots
        require(0 <= tp <= min(gold, slots), f"Invalid counts {k}")
        cs = None
        if has_raw:
            require(set(qs) <= raw[k].keys(), f"Missing records {k}")
            cs = [raw[k][q] for q in qs]
            require((sum(c[0] for c in cs), sum(c[1] for c in cs), sum(c[3] for c in cs)) == (tp, gold, slots), f"Aggregate count mismatch {k}")
            require(close(mean(ratio(c[0], c[1]) for c in cs), a["id_recall"]), f"Aggregate recall mismatch {k}")
        elif a["method"] == "M0":
            cs = seed_counts
        p, r = ratio(tp, slots), ratio(tp, gold)
        # A distinct-ID denominator is only claimed when the actual IDs are present.
        set_p = ratio(tp, sum(c[2] for c in cs)) if cs is not None else None
        macro_p = mean(ratio(c[0], c[2]) for c in cs) if cs is not None else None
        rows.append(dict(method=a["method"], population=a["population"], B=a["B"],
                         comparison=a["comparison"], random_seed=a["random_seed"], n=n,
                         true_positives=tp, retrieved_slots=slots, gold_ids=gold,
                         micro_slot_precision=p, micro_recall=r, micro_slot_f1=f1(p, r),
                         macro_recall=a["id_recall"], micro_set_precision=set_p,
                         macro_set_precision=macro_p,
                         macro_slot_precision=mean(ratio(c[0], c[3]) for c in cs) if cs is not None else None,
                         duplicate_slots=sum(c[3]-c[2] for c in cs) if cs is not None else None))
    # Equal-weight mean of seed-level metrics, not a ratio of averaged counts.
    grouped = defaultdict(list)
    for r in rows:
        if r["method"] == "M3":
            grouped[(r["population"], r["B"], r["comparison"])].append(r)
    for group, rs in grouped.items():
        require({r["random_seed"] for r in rs} == {0, 1, 2} and len(rs) == 3, f"Incomplete random seeds {group}")
        m = dict(rs[0], random_seed="mean")
        for field in ("true_positives", "retrieved_slots", "gold_ids", "micro_slot_precision", "micro_recall",
                      "micro_slot_f1", "macro_recall", "micro_set_precision", "macro_set_precision",
                      "macro_slot_precision", "duplicate_slots"):
            m[field] = mean(r[field] for r in rs) if all(r[field] is not None for r in rs) else None
        rows.append(m)
    return rows, has_raw


def display(rows, population, budget, comparison):
    selected = {r["method"]: r for r in rows if r["population"] == population
                and r["random_seed"] in (None, "mean") and
                ((r["B"] == budget and r["comparison"] == comparison) or
                 (r["method"] == "M0" and r["B"] == 0) or
                 (r["method"] == "M5" and r["B"] == budget and comparison == "matched_M5_B4" and r["comparison"] == "max_budget"))}
    return [selected[m] for m in METHODS if m in selected]


def fmt(v):
    return "—" if v is None else f"{v:.4f}"


def report(rows, has_raw):
    lines = ["# Precision versus recall: M0–M5", "",
             "Post-hoc retrieval evaluation using the frozen ID-based gold labels. M0–M4 are baselines; M5 is the proposed method.", "",
             "## Methodology", "",
             "For each question, G is the set of gold chunk IDs, R is the retrieved list, TP = |G ∩ set(R)|. Each gold ID is credited at most once.", "",
             "- Micro slot precision = ΣTP / Σlen(R); repeated retrieval slots count toward the cost but cannot earn extra credit.",
             "- Micro recall = ΣTP / Σ|G|; macro recall = mean(TP / |G|), the existing project's primary recall metric.",
             "- Micro slot F1 = harmonic mean of micro slot precision and micro recall (for M3, mean of seed-level F1).",
             "- Standard set precision = TP / |set(R)|; micro pools counts, macro averages the question-level ratios.",
             "- Counts from committed data: TP = seed gold hits + `new_gold_total`; retrieved slots = 3n + n × `expansions_mean`. The latter is verified to represent an integer count for each individual run.",
             "- M3 averages metrics independently across seeds 0, 1, 2; M2 uses its faithful variant. All comparisons share the same question population. M0 uses B=0 and is repeated as a reference; M5's own B=4 run is the reference in matched-expansion comparisons.", "",
             "**Data availability:** " + ("Canonical per-question scores are available and hash-verified; exact set and macro precision are included." if has_raw else "The public checkout excludes `analysis/scores/per_question.jsonl`. Micro slot precision and both recall variants are exactly recoverable from the committed aggregates and gold/seed IDs. Standard set precision equals slot precision if retrieved IDs are unique; this cannot be independently checked for all runs from the public files. Exact set and macro precision are therefore unavailable except for M0. Restore the original per-question scores to calculate them; no estimates are substituted."), "",
             "## Results", "", "All values are proportions (0–1); higher is better. F1 compares micro metrics with the same averaging scheme. Missing methods were not evaluated on that population/budget.", ""]
    for pop in POPS:
        for comparison, budget in [("max_budget", b) for b in (4, 1, 2, 8)] + [("matched_M5_B4", 4)]:
            rs = display(rows, pop, budget, comparison)
            if len(rs) <= 1:
                continue
            lines += [f"### {pop} — B={budget}, {'maximum budget' if comparison == 'max_budget' else 'matched expansions'} (n={rs[0]['n']})", "",
                      "| Method | Micro slot precision | Micro recall | Micro slot F1 | Macro recall | Micro set precision | Macro set precision |",
                      "|---|---:|---:|---:|---:|---:|---:|"]
            for r in rs:
                lines.append("| " + " | ".join([r["method"] + " " + METHODS[r["method"]]] + [fmt(r[k]) for k in ("micro_slot_precision", "micro_recall", "micro_slot_f1", "macro_recall", "micro_set_precision", "macro_set_precision")]) + " |")
            lines.append("")
    main = display(rows, "TEST-1704", 4, "max_budget")
    by = {r["method"]: r for r in main}
    best_p = max(main, key=lambda r: r["micro_slot_precision"])
    best_r = max(main, key=lambda r: r["micro_recall"])
    best_f = max(main, key=lambda r: r["micro_slot_f1"])
    lines += ["## Interpretation", "",
              f"- On TEST-1704 at B=4, {best_p['method']} has the highest micro slot precision ({fmt(best_p['micro_slot_precision'])}); {best_r['method']} has the highest micro recall ({fmt(best_r['micro_recall'])}); {best_f['method']} has the highest micro slot F1 ({fmt(best_f['micro_slot_f1'])}).",
              f"- M5 compared with M0: micro recall changes from {fmt(by['M0']['micro_recall'])} to {fmt(by['M5']['micro_recall'])}, and slot precision from {fmt(by['M0']['micro_slot_precision'])} to {fmt(by['M5']['micro_slot_precision'])}. More retrieved evidence can dilute precision even when it improves recall.",
              "- The budget sweep is a comparison of discrete operating points, not a confidence-threshold PR curve. No average precision, PR-AUC, or significance claims are made.",
              "- Gold IDs are annotated evidence, not a complete relevance judgment; unannotated but useful passages count as non-gold. This is retrieval precision, not answer-generation accuracy.", "",
              "## Reproduce", "", "From the repository root:", "", "```bash", "python analysis/precision_recall.py", "python -m unittest discover -s analysis -p test_precision_recall.py", "```", "",
              "Inputs: `analysis/scores/question_info.jsonl`, `aggregates.json`, `scoring_manifest.json`, and optionally the original `per_question.jsonl`. Outputs: this Markdown report and `analysis/precision_recall/results.csv` (all available conditions and individual M3 seeds). Frozen artifacts are not modified.", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    rows, has_raw = calculate(args.root)
    out = args.root / "analysis" / "precision_recall"
    out.mkdir(parents=True, exist_ok=True)
    with (out / "results.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (args.root / "PRECISION_RECALL.md").write_text(report(rows, has_raw), encoding="utf-8")
    print(f"Wrote {len(rows)} conditions; canonical per-question scores present: {has_raw}")


if __name__ == "__main__":
    main()
