"""Print comparison tables from the frozen T3a results. Uses only the Python standard library."""

import argparse
import csv
from decimal import Decimal
from pathlib import Path


METHODS = {
    "M0": "Seeds only",
    "M1": "Flat retrieval",
    "M2": "SAGE one-shot",
    "M3_mean": "Random traversal",
    "M4": "Score-greedy",
    "M5": "SLM traversal",
}
DEFAULT_TARGETS = tuple(map(Decimal, ("0.30", "0.33", "0.35", "0.38")))


def load_sweep(path):
    """Read only the budget-sweep panel on the common 300-question subset."""
    with path.open(encoding="utf-8", newline="") as source:
        return [row for row in csv.DictReader(source) if row["panel"] == "a SUB-300"]


def method(row):
    return row["condition"].split("|", 1)[0]


def metric(row, column, places):
    value = row[column]
    return f"{Decimal(value):,.{places}f}" if value else "—"


def fastest_at_recall(timed_rows, target):
    eligible = [row for row in timed_rows if Decimal(row["id_recall"]) >= target]
    # Equal timings favor higher recall, then the smaller nominal budget.
    return min(eligible, default=None, key=lambda row: (
        Decimal(row["total_latency_s_mean"]),
        -Decimal(row["id_recall"]),
        int(row["B"]),
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path(__file__).with_name("T3.csv"))
    parser.add_argument("--targets", type=Decimal, nargs="+", default=DEFAULT_TARGETS)
    args = parser.parse_args()
    if any(not target.is_finite() or not 0 <= target <= 1 for target in args.targets):
        parser.error("each recall target must be between 0 and 1")

    rows = load_sweep(args.source)
    if not rows or any(row["population"] != "SUB-300" or row["n"] != "300" for row in rows):
        parser.error("expected the frozen T3a panel on SUB-300")
    timed_rows = [row for row in rows if row["total_latency_s_mean"]]

    print("# Retrieval quality and cost on SUB-300\n")
    print("## Same-budget comparison\n")
    print("| Budget | Method | Mean ID Recall | Passages added | SLM calls | SLM tokens | Latency (s) |")
    print("|---:|:---|---:|---:|---:|---:|---:|")
    for row in rows:
        if method(row) in ("M2", "M4", "M5"):
            cells = [row["B"], METHODS[method(row)], metric(row, "id_recall", 4),
                     metric(row, "expansions_mean", 2), metric(row, "slm_calls_mean", 2),
                     metric(row, "total_tokens_mean", 0), metric(row, "total_latency_s_mean", 2)]
            print("| " + " | ".join(cells) + " |")
    print("\nCost values are means per question. A dash indicates unavailable timing.")
    print("The timings cover the retrieval stage after the shared seed retrieval.")

    print("\n## Fastest measured setting by recall target\n")
    print("| Minimum mean ID Recall | Setting | Budget | Observed recall | Latency (s) |")
    print("|---:|:---|---:|---:|---:|")
    for target in args.targets:
        row = fastest_at_recall(timed_rows, target)
        if row is None:
            print(f"| {target:f} | No measured setting reached target | — | — | — |")
            continue
        print(f"| {target:f} | {METHODS[method(row)]} | {row['B']} | "
              f"{metric(row, 'id_recall', 4)} | {metric(row, 'total_latency_s_mean', 2)} |")

    coverage = ", ".join(METHODS[code] for code in METHODS if any(method(row) == code for row in timed_rows))
    print(f"\nMethods with at least one reported timing ({len(timed_rows)} settings): {coverage}.")
    print("Targets use the source precision and the results are descriptive.")


if __name__ == "__main__":
    main()
