# Budget-Aware Training-Free RAG

**Can a small language model, with no training, decide which documents to read next and when to stop?**

Multi-hop questions often need evidence that a single search doesn't return. The answer may sit one or two links away in a graph of related passages. Following every link is expensive, and a fixed rule follows the wrong ones. This project gives that decision to a small pretrained language model (SLM). The SLM looks at the question, the evidence gathered so far and a short list of neighbouring passages. At each step it either **explores one passage** or **stops**, under a fixed budget of how many passages it may add.

No fine-tuning and no reinforcement learning are involved: the model is used off the shelf.

> CSE 576 · Project C · built on [SAGE](https://github.com/CoRAL-ASU/sage) (Structure-Aware Graph Expansion) · OTT-QA documents · Qwen3-4B-Instruct (4-bit, MLX), running locally on an M3 MacBook Air

---

## How it works

```mermaid
flowchart LR
    Q[Question] --> S[Seed retrieval<br/>top-3 passages]
    S --> N[Graph neighbours<br/>of the evidence]
    N --> F[SAGE pre-filter<br/>top-20 candidates]
    F --> C{SLM controller}
    C -- "EXPLORE one" --> E[Add to evidence<br/>budget − 1]
    E --> N
    C -- STOP --> R[Retrieved evidence]
    E -. budget used up .-> R
```

1. **Seeds.** A hybrid dense + BM25 search (SAGE's own) finds three starting passages.
2. **Candidates.** The graph neighbours of everything retrieved so far are ranked by SAGE's similarity score, and the top 20 are shown to the model.
3. **Decision.** The SLM replies with a single structured action: `{"action": "EXPLORE", "node_id": "A3"}` or `{"action": "STOP"}`.
4. **Repeat** until the model stops, the budget runs out, or there's nothing left to explore.

Every method we compare uses the same graph, the same seeds and the same candidate lists. The only thing that changes is **who picks the next passage**.

## What we compared

| | Method | How it picks the next passage |
|---|---|---|
| **M5** | **SLM controller (ours)** | The model chooses, and can stop early |
| M4 | SAGE-score greedy | Always takes the top-ranked candidate |
| M3 | Random | A random candidate from the top 20 |
| M2 | Original SAGE expansion | Adds the best-scoring neighbours of the seeds in one shot |
| M1 | Flat retrieval | Ignores the graph and takes more search results |
| M0 | Seeds only | No expansion |

We also removed one piece of the controller at a time: its **history**, the **budget** shown to it, and its ability to **stop**.

## Findings

<p align="center">
  <img src="analysis/figures/F1.png" alt="Recall versus budget for every method" width="880">
</p>

**1. The model picks better passages than the fixed rules.**
- With a budget of 4 passages, the SLM found more of the gold evidence than every baseline:
  - **0.36 recall**, against 0.33 for flat search, 0.32 for SAGE-score greedy, 0.31 for SAGE's original expansion, and 0.27 for random.
- It held on a set of 1,654 questions we had never scored before.
- It often passes over the pre-filter's top choice (only about 40% of its picks are rank 1), and on balance those choices pay off.
- Most of the gain comes from questions where the gold passage is close by: there, its recall is 0.53 against 0.38 for the score-based rule.

**2. It also follows chains beyond direct neighbours.** It retrieved more gold passages two or more hops from the seeds than the score-based traversal did.

**3. Stopping saves effort, at a very small price.**
- The model stopped early on about 1 in 9 questions, using about 7% fewer expansions and 9% fewer tokens.
- Forcing it to keep going recovered gold on only 9 of those 187 questions.
- But stopping isn't a precise "I have enough" signal: only about 40% of stops happened with all the gold already found.

**4. On the frontier for passages added, but slow in wall-clock time.**
- More budget keeps helping: recall rises from 0.28 to 0.38 as the budget grows from 1 to 8.
- At every budget we tested, the SLM sits on the recall-versus-passages-added Pareto frontier.
- Its inference cost makes it much less competitive in wall-clock time: about 36 s per question at budget 4 on a laptop. A score-based traversal with twice the budget reaches the same recall in about a third of the time.

**5. Two controller inputs didn't show a measurable effect.** Removing the traversal history, or hiding the remaining budget, changed recall by less than our 300-question ablation set can resolve.

**6. It's reliable.** Thousands of decisions produced zero malformed or invalid outputs.

**Where this falls short**
- **Absolute recall stays low.** For about half the questions, none of the remaining gold is reachable within one hop of the seeds, and no traversal policy can fix that.
- **Flat search is a strong baseline.** It stays close to the SLM, and on the 300-question budget sweep the difference between them isn't resolved.
- **The evidence base is narrow:** one dataset, one model and one prompt.

The paired statistics, per-budget comparisons and every caveat are in [`RESULTS_INTERPRETATION.md`](RESULTS_INTERPRETATION.md).

## Repository guide

| Read this | For |
|---|---|
| [`RESULTS_INTERPRETATION.md`](RESULTS_INTERPRETATION.md) | The full findings, organised by research question |
| [`analysis/tables/TABLES.md`](analysis/tables/TABLES.md) · [`analysis/figures/`](analysis/figures/) | Tables T1–T6 and figures F1–F5 |
| [`EXPERIMENT_PLAN.md`](EXPERIMENT_PLAN.md) · [`ANALYSIS_PLAN.md`](ANALYSIS_PLAN.md) | What was run, and how it was scored and tested |
| [`Project_C_Updated_Phase_Wise_PRD.md`](Project_C_Updated_Phase_Wise_PRD.md) | Project scope and research questions |
| [`quality-cost-analysis/`](quality-cost-analysis/) | Recall versus inference cost, and one traced example |

<details>
<summary><b>Code layout</b></summary>

| Directory | Contents |
|---|---|
| `graph_reconstruction/` | Rebuilds SAGE's document graph on CPU (21,742 passages, ~397k edges) |
| `seed_retrieval/` | SAGE's hybrid seed search |
| `traversal_adapter/` | Node, neighbour and seed lookup over the graph |
| `candidate_prefilter/` | SAGE's similarity pre-filter |
| `slm_controller/` | Prompt, output parser, MLX backend |
| `adaptive_traversal/` | The traversal loop and the pilot runs |
| `baselines/` | Score-greedy and random traversal |
| `experiments/` | Frozen experiment registry, resumable runner, ablations, run manifests |
| `analysis/` | Integrity checks → scoring → statistics → tables → figures |

</details>

## Dependencies

- **Hardware.** The SLM runs through [MLX](https://github.com/ml-explore/mlx), so the controller needs an Apple silicon Mac. Everything else runs on CPU. Our runs used an M3 MacBook Air.
- **Python 3.13.1** with the pinned packages in [`requirements.txt`](requirements.txt). It also pins the packages the imported SAGE modules needed in our environment; SAGE's full `requirements.txt` was not installed.
- **SAGE code.** [CoRAL-ASU/sage](https://github.com/CoRAL-ASU/sage) at commit `405d5f5`, cloned into `sage/` and used unmodified.
- **Model.** [`mlx-community/Qwen3-4B-Instruct-2507-4bit`](https://huggingface.co/mlx-community/Qwen3-4B-Instruct-2507-4bit) at revision `50d4277`. `mlx-lm` downloads it on first use. Decoding is greedy.

```bash
git clone https://github.com/OM152002/Budget-Aware-Training-Free-RAG.git
cd Budget-Aware-Training-Free-RAG
git clone https://github.com/CoRAL-ASU/sage.git sage && git -C sage checkout 405d5f5
python3.13 -m venv .venv-sage
.venv-sage/bin/pip install -r requirements.txt
```

## Data access

| What | Where it comes from | Where it goes |
|---|---|---|
| OTT-QA document chunks and gold labels, as processed by the SAGE authors | Hugging Face dataset [`prasham1515/SAGE`](https://huggingface.co/datasets/prasham1515/SAGE) | `sage_hf_artifacts/raw/`, with `docs_chunks_1.zip` extracted to `sage_hf_artifacts/extracted/docs_chunks_1/` |
| Reconstructed document graph (21,742 nodes, 396,897 edges) | Rebuilt from the chunks with `graph_reconstruction/build_graph.py` (about 6 minutes on CPU) | `graph_reconstruction/runs/docgraph_k200_q99_20261023/` |
| Seed rankings | Rebuilt with `seed_retrieval/run_seeds.py` | `seed_retrieval/runs/seeds_fusionA_top100_seed0_runA/` |

The question sets (TEST-1704, NEW-1654, SUB-300, DEV-24) are frozen in [`experiments/question_sets.json`](experiments/question_sets.json). The graph, the seed rankings and the per-question experiment outputs are left out of the repository for size. The team can share them on request.

## How to reproduce the results

Run all commands from the repository root. The graph and seed steps need `export OMP_NUM_THREADS=1 PYTHONHASHSEED=0`.

**1. Check the committed results (no large files needed).** The final tables and figures are committed. These checks confirm they are complete and match their manifests, and that every number in [`RESULTS_INTERPRETATION.md`](RESULTS_INTERPRETATION.md) traces back to them:

```bash
python -m analysis.check_report_assets
.venv-sage/bin/python -P -s analysis/verify_interpretation.py
```

**2. Rebuild the inputs.** See [`graph_reconstruction/README.md`](graph_reconstruction/README.md) and [`seed_retrieval/README.md`](seed_retrieval/README.md) for each step.

```bash
.venv-sage/bin/python -I graph_reconstruction/build_graph.py graph_reconstruction/runs/<new_dir>
.venv-sage/bin/python -P -s seed_retrieval/run_seeds.py seed_retrieval/runs/<new_dir>
```

**3. Run the experiments.** [`experiments/README.md`](experiments/README.md) lists every experiment (E1–E4c) and its command. Each run resumes if interrupted, and it refuses to start if any frozen file has changed. For example, the main SLM run:

```bash
.venv-sage/bin/python -P -s experiments/run_experiment.py E1 experiments/runs/E1_slm_B4_new1654
```

**4. Score and analyse.** Each step checks the hashes of the step before it.

```bash
.venv-sage/bin/python -P -s analysis/integrity_checks.py
.venv-sage/bin/python -P -s analysis/score.py
.venv-sage/bin/python -P -s analysis/stats.py
.venv-sage/bin/python -P -s analysis/tables.py
.venv-sage/bin/python -P -s analysis/figures.py
```

Without the large files, the analysis scripts stop at their input checks. All methods, prompts and settings were frozen before the final runs; [`experiments/FROZEN.json`](experiments/FROZEN.json) records the hashes of the code, data, model and libraries.

## License and copyright

© 2026 Om Patel, Divy Mukeshbhai Bhanderi, Krushik Hareshbhai Rakholia, David Close, Sai Rithwik Reddy Chirra

Developed as a course project for **CSE 576: Topics in NLP, Fall 2026**, at **Arizona State University**. Course instructor: **Dr. Vivek Gupta**.

The code and documentation in this repository are released under the [MIT License](LICENSE). This covers our own source code, scripts, tests, analysis outputs, tables, figures and write-ups.

Third-party components keep their own licenses and are not covered by our license:

| Component | License | How we use it |
|---|---|---|
| [SAGE](https://github.com/CoRAL-ASU/sage) code | MIT | Imported unmodified at runtime. Not redistributed here |
| [SAGE processed artifacts](https://huggingface.co/datasets/prasham1515/SAGE) | Apache 2.0 | Corpus and gold labels. Not redistributed here |
| [OTT-QA](https://github.com/wenhuchen/OTT-QA) | MIT. Its passages come from Wikipedia, whose text is available under CC BY-SA | Questions, chunk IDs and short passage excerpts appear in some committed run logs |
| [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) (MLX 4-bit conversion) | Apache 2.0 | Controller model, downloaded at run time. Not redistributed here |
