"""Post-hoc multi-hop and stopping diagnostics from the frozen B=4 traversal logs (TEST-1704).

Reads only logged outputs; runs no model and changes no frozen file. Gold is used here
for evaluation only (the controller never saw it).

Inputs
  experiments/runs/E1_slm_B4_new1654/results.jsonl         M5 on NEW-1654 (per-step top_m logged)
  adaptive_traversal/runs/heldout50_k3_m20_B4_v2/*.jsonl   M5 on the other 50 TEST-1704 questions
  experiments/runs/E2_baselines_B8_test1704/results.jsonl  M4 (B=8 run; first 4 steps = B=4, exact prefix)
  analysis/scores/question_info.jsonl                      gold, seeds, category
  traversal_adapter/cache/graph.pkl                        adjacency, to tell "newly reachable" from "re-ranked"

Definitions (per remaining gold passage g, i.e. gold not already in the seeds)
  visible at step t   g is a top-20 candidate at step t (representative ID; collapsed duplicate members not counted)
  hidden at step 1    g not visible at step 1
  exposed later       hidden at step 1 and visible at some later step
    newly reachable   ...and g is not a graph neighbour of any seed (exposed only through an explored node)
    re-ranked         ...and g is a seed neighbour (it was there at step 1 but outside the top 20)
  recovered           g is in the final retrieved set (same ID-based rule as ID Recall)

Run: .venv-sage/bin/python -P -s analysis/multihop_diagnostics.py
Writes: analysis/multihop_diagnostics/results.json and RESULTS.md
"""
import json
import pickle
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "analysis" / "multihop_diagnostics"
B = 4


def jsonl(p):
    with open(p) as f:
        return [json.loads(l) for l in f if l.strip()]


def real(steps):
    """Drop terminal marker records (no candidates were shown)."""
    return [s for s in steps if "top_m" in s]


def visible(step):
    """Candidate IDs shown at this step. M4 logs plain IDs; M5 logs dicts. Representatives only, for both."""
    return {c if isinstance(c, str) else c["chunk_id"] for c in step["top_m"]}


def load():
    info = {r["query_id"]: r for r in jsonl(ROOT / "analysis/scores/question_info.jsonl") if r["in_TEST-1704"]}
    slm = {}
    for r in jsonl(ROOT / "experiments/runs/E1_slm_B4_new1654/results.jsonl"):
        slm[r["query_id"]] = dict(retrieved=r["retrieved_nodes"], steps=r["steps"], term=r["termination_reason"])
    ho_steps = {}
    for s in jsonl(ROOT / "adaptive_traversal/runs/heldout50_k3_m20_B4_v2/steps.jsonl"):
        ho_steps.setdefault(s["query_id"], []).append(s)
    for r in jsonl(ROOT / "adaptive_traversal/runs/heldout50_k3_m20_B4_v2/results.jsonl"):
        slm[r["query_id"]] = dict(retrieved=r["retrieved_nodes"], steps=sorted(ho_steps[r["query_id"]], key=lambda s: s["step"]),
                                  term=r["termination_reason"])
    m4 = {}
    for r in jsonl(ROOT / "experiments/runs/E2_baselines_B8_test1704/results.jsonl"):
        g = r["M4"]
        steps = [s for s in g["steps"] if s["step"] <= B]
        m4[r["query_id"]] = dict(retrieved=g["retrieved_nodes"][: len(g["seed_nodes"]) + len(steps)], steps=steps,
                                 term="BUDGET_EXHAUSTED" if len(steps) == B else g["termination_reason"])
    assert set(slm) == set(info) == set(m4), (len(slm), len(info), len(m4))
    with open(ROOT / "traversal_adapter/cache/graph.pkl", "rb") as f:
        adj = pickle.load(f)["data"]["adj"]
    return info, slm, m4, adj


def analyse(name, runs, info, adj):
    c = Counter()
    per_cat = {}
    exposure_steps = Counter()
    stop_rows = []
    for q, run in runs.items():
        qi = info[q]
        seeds = set(qi["seeds"])
        assert run["retrieved"][: len(qi["seeds"])] == qi["seeds"], q
        rem = [g for g in qi["gold"] if g not in seeds]
        retrieved = set(run["retrieved"])
        vis = [visible(s) for s in real(run["steps"])]
        seed_nb = set().union(*(adj.get(s, {}).keys() for s in seeds))
        # depth by category (adaptivity check)
        d = per_cat.setdefault(qi["category"], Counter())
        d["n"] += 1
        d["expansions"] += len(run["retrieved"]) - len(seeds)
        d["stopped"] += run["term"] == "SLM_STOP"
        c["new_gold_recovered"] += sum(g in retrieved for g in rem)
        # gold in view when the controller stopped
        if run["term"] == "SLM_STOP":
            last = vis[-1] if vis else set()
            pending = [g for g in rem if g not in retrieved]
            stop_rows.append(dict(qid=q, gold_in_view=any(g in last for g in pending), pending=bool(pending)))
        if not rem:
            continue
        c["q_with_remaining_gold"] += 1
        q_hidden = q_exposed = q_recovered_exposed = False
        for g in rem:
            c["remaining_gold"] += 1
            in1 = bool(vis) and g in vis[0]
            later = [i + 1 for i, v in enumerate(vis[1:], start=1) if g in v]
            got = g in retrieved
            if in1:
                c["visible_step1"] += 1
                c["visible_step1_recovered"] += got
                continue
            c["hidden_step1"] += 1
            q_hidden = True
            if not later:
                continue
            q_exposed = True
            kind = "re_ranked" if g in seed_nb else "newly_reachable"
            c[f"exposed_{kind}"] += 1
            exposure_steps[later[0]] += 1
            if got:
                c[f"exposed_{kind}_recovered"] += 1
                q_recovered_exposed = True
        c["q_hidden_step1"] += q_hidden
        c["q_exposed_later"] += q_exposed
        c["q_recovered_exposed"] += q_recovered_exposed
    out = dict(method=name, counts=dict(c), exposure_first_step=dict(sorted(exposure_steps.items())))
    out["depth_by_category"] = {k: dict(n=v["n"], mean_expansions=round(v["expansions"] / v["n"], 3),
                                         stop_rate=round(v["stopped"] / v["n"], 3)) for k, v in sorted(per_cat.items())}
    out["stops"] = dict(n=len(stop_rows), with_gold_pending=sum(r["pending"] for r in stop_rows),
                        with_pending_gold_in_view=sum(r["gold_in_view"] for r in stop_rows))
    return out


def fmt_md(res):
    s, g = res["M5"], res["M4"]
    sc, gc = s["counts"], g["counts"]
    pct = lambda a, b: f"{a} / {b} ({100 * a / b:.0f}%)" if b else "0"
    L = ["# Multi-hop and stopping diagnostics (TEST-1704, B = 4)", "",
         "Post-hoc, descriptive, computed only from the frozen traversal logs. Gold is used for evaluation only. No statistical tests.", "",
         "## A. Gold hidden at the first step, then exposed by traversal", "",
         "Counts are remaining gold passages (gold not already in the seeds), unless marked as questions.", "",
         "| | SLM (M5) | SAGE-score greedy (M4) |", "|---|---|---|",
         f"| Questions with remaining gold | {sc['q_with_remaining_gold']} | {gc['q_with_remaining_gold']} |",
         f"| Remaining gold passages | {sc['remaining_gold']} | {gc['remaining_gold']} |",
         f"| Visible in the step-1 top 20 | {sc['visible_step1']} | {gc['visible_step1']} |",
         f"|   of which retrieved | {pct(sc['visible_step1_recovered'], sc['visible_step1'])} | {pct(gc['visible_step1_recovered'], gc['visible_step1'])} |",
         f"| Hidden at step 1 | {sc['hidden_step1']} | {gc['hidden_step1']} |",
         f"| Hidden, then exposed at a later step | {sc.get('exposed_newly_reachable',0)+sc.get('exposed_re_ranked',0)} | {gc.get('exposed_newly_reachable',0)+gc.get('exposed_re_ranked',0)} |",
         f"|   newly reachable (not a seed neighbour) | {sc.get('exposed_newly_reachable',0)} | {gc.get('exposed_newly_reachable',0)} |",
         f"|     of which retrieved | {pct(sc.get('exposed_newly_reachable_recovered',0), sc.get('exposed_newly_reachable',0))} | {pct(gc.get('exposed_newly_reachable_recovered',0), gc.get('exposed_newly_reachable',0))} |",
         f"|   re-ranked into the top 20 (seed neighbour) | {sc.get('exposed_re_ranked',0)} | {gc.get('exposed_re_ranked',0)} |",
         f"|     of which retrieved | {pct(sc.get('exposed_re_ranked_recovered',0), sc.get('exposed_re_ranked',0))} | {pct(gc.get('exposed_re_ranked_recovered',0), gc.get('exposed_re_ranked',0))} |",
         f"| Questions where hidden gold was exposed later | {sc['q_exposed_later']} | {gc['q_exposed_later']} |",
         f"| Questions where exposed gold was then retrieved | {sc['q_recovered_exposed']} | {gc['q_recovered_exposed']} |",
         f"| Check: total new gold retrieved (= T5b) | {sc['new_gold_recovered']} | {gc['new_gold_recovered']} |", "",
         f"First step at which hidden gold became visible (SLM): {s['exposure_first_step']}; greedy: {g['exposure_first_step']}.", "",
         "## B. Stopping", "",
         f"- SLM stops (all questions): {s['stops']['n']}. Stops with some labelled gold still not retrieved: {s['stops']['with_gold_pending']}. "
         f"Of those, stops where that gold was a candidate in the top 20 at the moment of stopping: {s['stops']['with_pending_gold_in_view']}.", "",
         "## C. Does depth follow need?", "",
         "Mean expansions and stop rate by post-hoc category (category from T5c; the controller never saw it).", "",
         "| Category | n | SLM mean expansions | SLM stop rate |", "|---|---|---|---|"]
    for k, v in s["depth_by_category"].items():
        L.append(f"| {k} | {v['n']} | {v['mean_expansions']} | {v['stop_rate']} |")
    L += ["", "## Caveats", "",
          "- 'Newly reachable' uses the reconstructed graph: gold that is not a neighbour of any seed can only enter the candidates through an explored passage.",
          "- 'Re-ranked' gold was a seed neighbour that entered the top 20 later, because the candidate set changed as passages were explored.",
          "- B = 4 caps depth, so section C can show whether stopping tracks need, but not how deep the controller would go without a cap.",
          "- Gold labels mark answer passages, not every passage needed to reach them; 'sufficient' here means 'all labelled gold retrieved'.", ""]
    return "\n".join(L)


def main():
    info, slm, m4, adj = load()
    res = {"M5": analyse("M5", slm, info, adj), "M4": analyse("M4", m4, info, adj)}
    OUT.mkdir(exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(res, indent=1))
    (OUT / "RESULTS.md").write_text(fmt_md(res))
    print(fmt_md(res))


if __name__ == "__main__":
    main()
