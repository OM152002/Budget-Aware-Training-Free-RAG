"""Post-hoc baseline: Personalized PageRank (PPR) expansion from the seeds, HippoRAG-style.

Added after the midterm review, OUTSIDE the frozen experiment plan. It changes no frozen file and
calls no language model. Gold labels are used only for scoring, after retrieval.

Method (fixed before looking at any result):
  - graph: the frozen reconstructed graph (traversal_adapter/cache/graph.pkl), unweighted and undirected,
    as in every other graph method (SAGE does not use the edge weight for selection);
  - personalization: uniform over the same 3 Fusion-A seeds every method uses;
  - damping 0.5 (the value used by HippoRAG), power iteration to L1 change < 1e-10,
    dangling mass returned to the personalization vector;
  - selection: rank all non-seed passages by PPR score (ties: chunk_id), skip any passage whose normalized
    text equals a passage already in the evidence (the same duplicate rule as M4/M5), take the top B;
  - B = 1, 2, 4, 8 (prefix-nested).
Scoring: ID Recall exactly as analysis/score.py (|gold in retrieved| / n_gold), checked against the canonical
M0 and M4 recalls before any PPR number is reported. Paired statistics as in analysis/stats.py
(10,000 bootstrap resamples, seed 20261102, exact two-sided sign test, ties dropped); NOT part of any
frozen Holm family, so raw sign-test p-values are reported.

Run: OMP_NUM_THREADS=1 .venv-sage/bin/python -P -s analysis/ppr_baseline.py
Writes analysis/ppr_baseline/{per_question.jsonl, results.json}; RESULTS.md is a formatted copy of results.json.
"""
import json
import pickle
import sys
import time
from math import comb
from fractions import Fraction
from pathlib import Path

import numpy as np
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "adaptive_traversal"))
OUT = ROOT / "analysis" / "ppr_baseline"
DAMPING, TOL, MAX_IT = 0.5, 1e-10, 200
BUDGETS = (1, 2, 4, 8)
SEED, N_BOOT = 20261102, 10_000


def normalize_text(t):  # identical to adaptive_traversal/traversal.py::normalize_text
    return " ".join(t.lower().split())


def jsonl(p):
    with open(p) as f:
        return [json.loads(l) for l in f if l.strip()]


def sign_test(w, l):  # identical to analysis/stats.py
    n = w + l
    if n == 0:
        return 1.0
    tail = sum(comb(n, k) for k in range(min(w, l) + 1))
    return float(min(Fraction(1), Fraction(2 * tail, 2 ** n)))


def main():
    with open(ROOT / "traversal_adapter/cache/graph.pkl", "rb") as f:
        adj = pickle.load(f)["data"]["adj"]
    with open(ROOT / "traversal_adapter/cache/chunks.pkl", "rb") as f:
        chunks = pickle.load(f)["data"]
    text = {c: normalize_text(v[0]) for c, v in chunks.items()}
    nodes = sorted(adj)
    ix = {n: i for i, n in enumerate(nodes)}
    rows, cols = [], []
    for s, nb in adj.items():
        for t in nb:
            rows.append(ix[s]); cols.append(ix[t])
    N = len(nodes)
    A = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(N, N))
    deg = np.asarray(A.sum(axis=1)).ravel()
    dangling = deg == 0
    inv = np.where(dangling, 0.0, 1.0 / np.maximum(deg, 1))
    PT = (sp.diags(inv) @ A).T.tocsr()  # column-stochastic transpose for r <- d * P^T r
    order_tiebreak = np.array(nodes)

    info = {r["query_id"]: r for r in jsonl(ROOT / "analysis/scores/question_info.jsonl") if r["in_TEST-1704"]}
    sets = {k: v["ids"] for k, v in json.loads((ROOT / "experiments/question_sets.json").read_text())["sets"].items()}

    per_q, lat = [], []
    for q, qi in info.items():
        t0 = time.perf_counter()
        seeds = qi["seeds"]
        p = np.zeros(N)
        for s in seeds:
            p[ix[s]] += 1.0 / len(seeds)
        r = p.copy()
        for _ in range(MAX_IT):
            nr = DAMPING * (PT @ r + r[dangling].sum() * p) + (1 - DAMPING) * p
            done = np.abs(nr - r).sum() < TOL
            r = nr
            if done:
                break
        order = np.lexsort((order_tiebreak, -r))  # score desc, then chunk_id asc
        ev_text = {text[s] for s in seeds}
        chosen = []
        seedset = set(seeds)
        for i in order:
            c = nodes[i]
            if c in seedset or text[c] in ev_text:
                continue
            chosen.append(c); ev_text.add(text[c])
            if len(chosen) == max(BUDGETS):
                break
        lat.append(time.perf_counter() - t0)
        gold = set(qi["gold"])
        seed_nb = set().union(*(adj[s].keys() for s in seeds))
        rec = dict(query_id=q, category=qi["category"], selected=chosen)
        for B in BUDGETS:
            got = gold & (seedset | set(chosen[:B]))
            new = gold & set(chosen[:B])
            rec[f"id_recall_B{B}"] = len(got) / qi["n_gold"]
            rec[f"new_gold_hop1_B{B}"] = len(new & seed_nb)
            rec[f"new_gold_hop2plus_B{B}"] = len(new - seed_nb)
        per_q.append(rec)
    PQ = {r["query_id"]: r for r in per_q}

    # --- canonical recalls for checks and paired comparisons
    canon = {}
    for x in jsonl(ROOT / "analysis/scores/per_question.jsonl"):
        key = (x["method"], x["variant"], x["B"], x["comparison"], x["random_seed"])
        canon.setdefault(key, {})[x["query_id"]] = x["id_recall"]
    # check our recall function on M0 (seeds only): must equal canonical exactly
    for q, qi in info.items():
        mine = len(set(qi["gold"]) & set(qi["seeds"])) / qi["n_gold"]
        assert abs(mine - canon[("M0", None, 0, "max_budget", None)][q]) < 1e-12, q

    refs = {"M5 SLM": lambda B: ("M5", None, B, "max_budget", None),
            "M4 SAGE-score greedy": lambda B: ("M4", None, B, "max_budget", None),
            "M1 flat": lambda B: ("M1", None, B, "max_budget", None),
            "M2 SAGE one-shot": lambda B: ("M2", "faithful", B, "max_budget", None)}

    def compare(ref_key, B, pop):
        qs = sets[pop]
        ref = canon.get(ref_key)
        if ref is None or not all(q in ref for q in qs):
            return None
        a = np.array([ref[q] for q in qs]); b = np.array([PQ[q][f"id_recall_B{B}"] for q in qs])
        d = a - b
        idx = np.random.default_rng(SEED).integers(0, len(d), size=(N_BOOT, len(d)))
        bm = d[idx].mean(axis=1)
        w, l = int((d > 1e-12).sum()), int((d < -1e-12).sum())
        return dict(delta=float(d.mean()), ci=[float(np.percentile(bm, 2.5)), float(np.percentile(bm, 97.5))],
                    wins=w, ties=len(d) - w - l, losses=l, p_sign_raw=sign_test(w, l), ref_recall=float(a.mean()))

    res = dict(config=dict(damping=DAMPING, tol=TOL, budgets=BUDGETS, dedup="evidence-text, as M4/M5",
                           note="post hoc, outside frozen plan; raw p-values, no Holm family"),
               latency_s_mean=float(np.mean(lat)), recall={}, comparisons={}, by_category_B4={}, hops_B4={})
    for pop in ("TEST-1704", "NEW-1654", "SUB-300"):
        for B in BUDGETS:
            res["recall"][f"{pop} B={B}"] = float(np.mean([PQ[q][f"id_recall_B{B}"] for q in sets[pop]]))
            for name, f in refs.items():
                c = compare(f(B), B, pop)
                if c:
                    res["comparisons"][f"{name} - PPR | {pop} B={B}"] = c
    for cat in sorted({r["category"] for r in per_q}):
        res["by_category_B4"][cat] = dict(n=sum(r["category"] == cat for r in per_q),
                                          ppr=float(np.mean([r["id_recall_B4"] for r in per_q if r["category"] == cat])))
    res["hops_B4"] = dict(hop1=sum(r["new_gold_hop1_B4"] for r in per_q), hop2plus=sum(r["new_gold_hop2plus_B4"] for r in per_q))

    OUT.mkdir(exist_ok=True)
    with open(OUT / "per_question.jsonl", "w") as f:
        for r in per_q:
            f.write(json.dumps(r) + "\n")
    (OUT / "results.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "comparisons"}, indent=1))
    for k, v in res["comparisons"].items():
        if "M5" in k or "B=4" in k:
            print(f"{k:45s} ref={v['ref_recall']:.4f} d={v['delta']:+.4f} [{v['ci'][0]:+.4f},{v['ci'][1]:+.4f}] "
                  f"W/T/L {v['wins']}/{v['ties']}/{v['losses']} p={v['p_sign_raw']:.2g}")


if __name__ == "__main__":
    main()
