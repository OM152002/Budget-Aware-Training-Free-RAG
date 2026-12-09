# Reproducibility Guide

This guide describes how to reconstruct the retrieval inputs and run the frozen experiments on Linux. The original experiments used Python 3.13.1, MLX, and an Apple M3 MacBook Air. Exact reproduction requires the original data artifacts, model, code, and dependency versions; numerical results may still differ across hardware.

## 1. Environment setup

Clone the repositories and check out the documented revisions. Run subsequent commands from the project root.

```bash
git clone https://github.com/OM152002/Budget-Aware-Training-Free-RAG.git
cd Budget-Aware-Training-Free-RAG
git checkout de2f1088f8da0a6192d53c4fd625f8c4c9c84a30
git clone https://github.com/CoRAL-ASU/sage.git sage
git -C sage checkout 405d5f5
```

Use Python 3.13.1. For Linux with an NVIDIA GPU and CUDA 12-compatible driver, install the CUDA variant of MLX. If the host has glibc older than 2.35, first enter a compatible container. For example, using Apptainer and a Debian 12 image:

```bash
apptainer pull python313.sif docker://python:3.13.1-bookworm
apptainer shell --nv --cleanenv --bind "$PWD:$PWD" python313.sif
```

Ensure the project and Hugging Face cache are accessible inside the container. Preserve any GPU visibility restrictions imposed by the host when entering the container. On a compatible host, the container is optional.

Create a new virtual environment using the Python installation in the selected environment (do not reuse a host virtual environment inside the container).

```bash
python3.13 -m venv .venv-sage
source .venv-sage/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt 'mlx[cuda12]==0.32.4' \
    'nvidia-cuda-runtime-cu12==12.9.*' \
    'nvidia-cuda-cccl-cu12==12.9.*' rank-bm25==0.2.2
python -m pip check
export OMP_NUM_THREADS=1 PYTHONHASHSEED=0
```

## 2. Graph reconstruction

Download the SAGE-processed OTT-QA artifacts from [prasham1515/SAGE](https://huggingface.co/datasets/prasham1515/SAGE):

```bash
mkdir -p sage_hf_artifacts/{raw,extracted}
for file in docs_chunks_1.zip table_chunks_with_metadata.json \
    bm25_only_results.csv dense_sparse_average_results.csv; do
    curl -fL "https://huggingface.co/datasets/prasham1515/SAGE/resolve/main/$file" \
        -o "sage_hf_artifacts/raw/$file"
done
unzip sage_hf_artifacts/raw/docs_chunks_1.zip -d sage_hf_artifacts/extracted
find sage_hf_artifacts/extracted/docs_chunks_1 -maxdepth 1 -name '*.json' | wc -l
```

The extracted corpus should contain 21,742 JSON files. Rebuild the document-only graph on CPU, using a new run directory to avoid stale caches:

```bash
CUDA_VISIBLE_DEVICES='' python -I graph_reconstruction/build_graph.py \
    graph_reconstruction/runs/repro_linux
python -I graph_reconstruction/verify_graph.py \
    graph_reconstruction/runs/repro_linux
```

The graph builder uses 200 nearest neighbors and SAGE's 99th-percentile similarity and entity rules. The original graph contained 21,742 nodes and 396,897 edges. Check `build_summary.json` and `verification_report.json` (`ALL_PASS` should be `true`). This verifies the reconstructed graph against its own similarity calculations, not against the frozen graph.

The generated files needed downstream are `output/indexing_filtered.csv` and `output/analysis_cache/knowledge_graph/unique_edges_*.json`. Link them to the paths expected by the frozen implementation:

```bash
GRAPH=graph_reconstruction/runs/repro_linux/output
EXPECTED=graph_reconstruction/runs/docgraph_k200_q99_20261023/output
mkdir -p "$EXPECTED/analysis_cache/knowledge_graph"
ln -s "$(realpath "$GRAPH/indexing_filtered.csv")" "$EXPECTED/indexing_filtered.csv"
ln -s "$(realpath "$GRAPH"/analysis_cache/knowledge_graph/unique_edges_*.json)" \
    "$EXPECTED/analysis_cache/knowledge_graph/unique_edges_20261023_053523.json"
```

Skip links for files already present; do not overwrite frozen artifacts. If the original graph and index are available, place them directly at the expected paths instead of using regenerated files.

## 3. Passage ranking generation

Generate the top-100 passage rankings using SAGE's Fusion A hybrid retrieval. The seed retrieval scripts require the graph's node index at the path established above. Use `-P -s`, not `-I`, because isolated mode ignores `PYTHONHASHSEED`.

```bash
python -P -s seed_retrieval/validate_seed.py seed_retrieval/runs/validation_linux
python -P -s seed_retrieval/run_seeds.py seed_retrieval/runs/repro_linux_A
```

Check `validation_report.json` (`PASS` should be `true`). The generated ranking contains 2,212 questions, of which 1,728 have document gold annotations. Each question should have 100 ranked passages. The files are `seeds_top100.csv`, `seeds_top100_scores.jsonl`, and `config.json`.

Optionally, repeat the generation to check determinism:

```bash
python -P -s seed_retrieval/run_seeds.py seed_retrieval/runs/repro_linux_B
python -P -s seed_retrieval/evaluate_seeds.py \
    seed_retrieval/runs/repro_linux_A seed_retrieval/runs/repro_linux_B
```

Link both ranking files to the expected paths (or place the original frozen files there if available):

```bash
SEEDS=seed_retrieval/runs/repro_linux_A
EXPECTED=seed_retrieval/runs/seeds_fusionA_top100_seed0_runA
mkdir -p "$EXPECTED"
for file in seeds_top100.csv seeds_top100_scores.jsonl; do
    ln -s "$(realpath "$SEEDS/$file")" "$EXPECTED/$file"
done
```

Skip links if the intended files already exist. Compare the artifact fingerprints against `experiments/FROZEN.json`, using the same hashing functions as the experiment runner:

```bash
python - <<'PY'
import json
from pathlib import Path
from experiments.runner import sha256_file, sha256_dir

frozen = json.loads(Path('experiments/FROZEN.json').read_text())
for name, expected in frozen['artifacts'].items():
    p = Path(name)
    actual = (sha256_dir(p) if p.is_dir() else sha256_file(p)) if p.exists() else None
    print('MATCH' if actual == expected else 'MISMATCH', name, actual)
PY
```

Hash mismatches do not necessarily indicate different retrieval behavior. Compare graph edges, seed IDs, ranking order, and scores against the original artifacts before claiming equivalence.

## 4. Traversal validation

Verify frozen source code and run the unit and integration tests:

```bash
python -P -s experiments/run_experiment.py --verify-frozen
python -P -s slm_controller/test_parser.py
python -P -s traversal_adapter/test_unknown_node.py
python -P -s adaptive_traversal/test_traversal.py
python -P -s experiments/test_runner.py
python -P -s experiments/test_ablations.py
```

Verify the candidate prefilter on a reduced sample of five questions:

```bash
python -P -s candidate_prefilter/verify_prefilter.py \
    candidate_prefilter/runs/verify_repro_linux_n5 --n 5
```

Check `verification.json`: `V2_vs_sage_get_graph_neighbors` should report `PASS: true` and zero real mismatches. The cache-equivalence check may fail because small numerical differences can alter rankings; the frozen experiments use cache-free scoring. For the original verification workload, use `--n 60` with a different, new run directory. The five-question check is a smoke test, not a replacement for the full validation.

## 5. SLM setup

For CUDA inference, configure the installed CUDA headers. This is necessary for MLX's runtime kernel compilation. Repeat these exports whenever entering a new shell or container.

```bash
export CUDA_HOME="$(python -c 'from importlib.metadata import distribution; print(distribution("nvidia-cuda-runtime-cu12").locate_file("nvidia/cuda_runtime"))')"
export CUDA_PATH="$CUDA_HOME"
ls "$CUDA_HOME/include/cuda_runtime.h"
nvidia-smi
python - <<'PY'
import mlx.core as mx
print(mx.default_device())
y = mx.sum(mx.array([1, 2, 3]), stream=mx.gpu)
mx.eval(y)
assert y.item() == 6
PY
```

Download the exact frozen 4-bit Qwen model revision and verify its four recorded file hashes. The model must be available even for baseline experiments because the runner fingerprints it for every run.

```bash
python - <<'PY'
import hashlib
import json
from pathlib import Path
from huggingface_hub import snapshot_download

model = json.loads(Path('experiments/FROZEN.json').read_text())['model']
snapshot = Path(snapshot_download(repo_id=model['repo'], revision=model['revision']))
for name, expected in model['files'].items():
    with (snapshot / name).open('rb') as f:
        actual = hashlib.file_digest(f, 'sha256').hexdigest()
    assert actual == expected, f'Hash mismatch: {name}'
    print('MATCH', name)
PY
python -m pip freeze > environment_linux.txt
```

The frozen controller uses `mlx-community/Qwen3-4B-Instruct-2507-4bit` at revision `50d4277`, prompt v2, greedy decoding, three initial seeds, at most 20 candidates, and a main budget of four expansions.

## 6. Preliminary experiment execution

Run one baseline question, then the ten-question E0 reproducibility experiment:

```bash
python -P -s experiments/run_experiment.py E2 experiments/runs/repro_smoke_E2 --max-questions 1
python -P -s experiments/run_experiment.py E0 experiments/runs/repro_E0 --max-questions 1
python -P -s experiments/run_experiment.py E0 experiments/runs/repro_E0
python -P -s experiments/verify_e0.py experiments/runs/repro_E0
```

The second E0 invocation resumes the first. Inspect `results.jsonl`, `progress.json`, `manifest.json`, and `e0_verification.json`. Exact reproduction requires ten matching question records (excluding timing), identical raw controller outputs, and `ALL_PASS: true`. Compare the manifest fingerprints against the frozen reference as well:

```bash
python - <<'PY'
import json
from pathlib import Path
f = json.loads(Path('experiments/FROZEN.json').read_text())
m = json.loads(Path('experiments/runs/repro_E0/manifest.json').read_text())
for key, actual in m['fingerprints'].items():
    expected = f[key]
    print(key, 'MATCH' if actual == expected else 'MISMATCH')
    if isinstance(actual, dict) and isinstance(expected, dict):
        for name, value in actual.items():
            if value != expected.get(name):
                print('  MISMATCH:', name)
PY
```

If exact verification fails, compare initial seeds, candidate lists, prefilter scores, raw model outputs, and final retrieved passages separately. Do not modify the frozen code or relax the strict verifier to obtain a passing result.

## 7. Full experiment execution

The following commands reproduce the experiment registry in `experiments/README.md`. They were not executed as part of the Linux reproduction attempt. Use a separate working copy for a full rerun to preserve the original report assets. Retain the canonical run-directory names because later experiments and analysis depend on them.

Before starting a **new** full rerun, move the existing canonical run directories (including committed manifests) to a backup location. Do this once only, not when resuming:

```bash
python - <<'PY'
import json
from pathlib import Path
from shutil import move
runs = Path('experiments/runs')
backup = Path('original_experiment_runs')
backup.mkdir(exist_ok=False)
for name in json.loads(Path('experiments/FROZEN.json').read_text())['canonical_run_dirs'].values():
    if (runs / name).exists():
        move(str(runs / name), str(backup / name))
PY
```

Run in the following order:

```bash
set -e
run() { python -P -s experiments/run_experiment.py "$1" "experiments/runs/$2"; }
run E2 E2_baselines_B8_test1704
run E2r E2r_random_B4_test1704
run E2r8 E2r8_random_B8_sub300
run E1 E1_slm_B4_new1654
run E4a_B4 E4a_B4_nostop_test1704
run E3_B1 E3_B1_slm_sub300
run E3_B2 E3_B2_slm_sub300
run E3_B8 E3_B8_slm_sub300
run E4c E4c_nobudget_B8_sub300
run E4b E4b_nohistory_B4_sub300
run E4a_B8 E4a_B8_nostop_sub300
```

E4a_B4 depends on E1 and the committed PILOT-50 held-out results; E4a_B8 depends on E3_B8. The main B=4 results combine E1 with the original PILOT-50 records. Retain `adaptive_traversal/runs/heldout50_k3_m20_B4_v2/` and `baselines/runs/heldout50_baselines/` unchanged. Thus, the frozen experiment plan reuses original pilot records rather than independently regenerating every question.

An interrupted run can be resumed with the same command and identical fingerprints. The original full experiments were estimated to require approximately 52 hours in total; actual runtime depends on hardware.

## 8. Results and analysis

After all canonical runs are complete, execute the analysis pipeline from the same environment:

```bash
set -e
python -P -s analysis/integrity_checks.py
python -P -s analysis/score.py
python -P -s analysis/stats.py
python -P -s analysis/tables.py
python -P -s analysis/figures.py
```

Each stage validates its inputs. The integrity check requires complete question sets, matching run manifests and agreement with the committed held-out records. If regenerated inputs or inference decisions cause an integrity failure, investigate it before continuing; do not bypass the checks. Compare the regenerated tables and figures with the committed originals. These analysis commands have not been independently validated end-to-end on Linux.

## 9. Reproducibility findings

The graph and passage rankings were regenerated on Linux. A five-question prefilter verification was performed, and E0 completed all ten questions using MLX on an NVIDIA A100 GPU inside a Python 3.13.1 Debian 12 Apptainer container. The experiment successfully resumed after the first question. No frozen method or runner code was modified.

The reconstructed graph passed all internal verification checks and contained 21,742 nodes and 396,831 edges, compared with 21,742 nodes and 396,897 edges in the original graph. Seed retrieval validation also passed. The prefilter verification produced zero real mismatches against SAGE across 30 comparison cases. However, cached and cache-free rankings were identical in only 13 of 15 cases, with a maximum absolute score difference of approximately 1.43 × 10⁻⁷. The frozen experiments use cache-free scoring.

The E0 manifest matched the frozen method code, runner code, Python version, model fingerprint, and all seven recorded library versions. Three artifact hashes differed: the reconstructed graph, seed CSV, and seed score JSONL.

| E0 comparison | Agreement |
|---|---:|
| Initial seed lists | 9/10 |
| Ordered final retrieved passages | 7/10 |
| Budget consumption, controller call counts, and termination reasons | 10/10 |
| Strict record equality excluding timing and evaluation fields | 0/10 |

Seven questions differed only in their recorded traversal steps. Three questions produced different final retrieved passages, including one that began with different initial seeds. Raw controller outputs were not identical across the complete experiment. The strict E0 verification therefore returned `ALL_PASS: false`.

The differences in graph edge counts and initial seed lists establish that the artifact discrepancies extend beyond file serialization. Although all recorded library versions and model fingerprints matched, the available evidence does not isolate the effects of graph reconstruction, seed retrieval, numerical precision, or hardware-dependent inference on the observed discrepancies.

The Linux experiment demonstrates successful cross-platform execution and partial behavioral reproducibility. Exact reproduction and agreement on aggregate recall remain unverified. Further work should compare the frozen and regenerated artifacts structurally, rerun E0 using the original frozen graph and passage rankings, and evaluate the effect of the observed discrepancies on retrieval effectiveness. Full-scale experiment execution and analysis remain unverified on Linux.
