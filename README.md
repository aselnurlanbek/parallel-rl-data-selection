# parallel-rl-data-selection

GPU-accelerated clustering and distributed reinforcement learning for selecting LLM fine-tuning data.

Research question: does synchronous Ray evaluation shorten RL-based data selection on AG News while preserving the test quality of the final model? See [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md).

Reference: Jha, A., Gupta, H., & Nandi, A. (2025). *RL-Guided Data Selection for Language Model Finetuning.* arXiv:2509.25850.

## Results

Measured on one RTX 3090 with three search seeds; test scores are macro-F1 after retraining on the selected 5% subset. Full tables: [reports/results.md](reports/results.md) (clean pool), [reports/noise20/results.md](reports/noise20/results.md) (uniform noise) and [reports/noise_structured/results.md](reports/noise_structured/results.md) (structured noise).

- **Speed:** two Ray workers sharing the one GPU finish a 100-trial search 1.15× faster than one worker (113 → 99 min), with trial-for-trial identical rewards and the same winner. This measures contention; the one-GPU-per-worker speedup needs a second GPU and is not measured.
- **Clean pool:** RL selection ties with random selection. RL winners score 92.13 ± 0.28 (weights) and 91.94 ± 0.33 (quota), random-search winners 92.10 ± 0.23, one random subset 92.17 ± 0.07, the full pool 94.59.
- **Uniform label noise (20%):** RL and random search tie again (88.64 ± 0.61 against 88.70 ± 0.73); both beat one random subset (87.91 ± 0.39).
- **Structured label noise (40% in half of the clusters):** RL is ahead of random search on average, 88.04 ± 1.05 (quota) and 87.00 ± 1.08 (weights) against 86.08 ± 1.41, and ahead on two of three seeds. The gain is about the size of the spread.

## Setup

```bash
conda env create -f environment.yml
conda activate parallel-rl-ds
```

PyTorch is pinned to the CUDA 12.8 build (needs NVIDIA driver ≥ 570).

## Days 1–2: splits and pilot trial

```bash
# Build deterministic splits: pool (115k), val (5k, stratified), official test (7.6k)
python -m parallel_rl_data_selection.data

# Time LoRA trials on one GPU for every (train_steps, seed) in configs/pilot.yaml
python -m parallel_rl_data_selection.pilot

# Any config key can be overridden with dotted syntax
python -m parallel_rl_data_selection.pilot "pilot.train_steps=[100,200,400]" train.batch_size=32
```

The pilot appends one JSON record per trial to `results/pilot/trials.jsonl` (validation macro-F1 and accuracy, setup/train/eval seconds, peak GPU memory, timestamps, subset hash) and writes `results/pilot/summary.json`, which includes the number of trials that fit in `pilot.search_budget_hours` on one and two workers. Use it to fill in the fixed-settings table in the plan.

Quick CPU smoke run (about a minute):

```bash
python -m parallel_rl_data_selection.pilot "pilot.train_steps=[3]" train.batch_size=4 \
    train.max_eval_examples=64 pilot.output=results/smoke_cpu/trials.jsonl
```

## Days 3–5: clustering and single-worker search

```bash
# Embed the pool with all-MiniLM-L6-v2 and run PyTorch mini-batch k-means (k=32).
# Cached in data/embeddings and data/clusters, keyed by example ID; timings in each meta.json.
python -m parallel_rl_data_selection.cluster

# Cluster-policy REINFORCE search and the size-matched random-search baseline (one worker).
python -m parallel_rl_data_selection.search --method rl
python -m parallel_rl_data_selection.search --method random
```

Each run writes `results/search/<run>_seed<seed>_<evaluator>/` with `trials.jsonl` (per-cluster counts or chosen clusters, log probabilities, reward, timings per candidate), `updates.jsonl` (rewards, policy entropy, top clusters per update), `candidates/` (example IDs), `winner.json` and `summary.json`. `<run>` is `rl-weights`, `rl` (quota construction) or `random`. Both methods use identical trial seeds, subset size, training steps and budget. The pilot-derived values in `configs/search.yaml` (training steps, trial budget, reference score) come from `results/pilot/summary.json`; re-run the pilot and update them on different hardware.

`search.construction` sets how the RL policy turns cluster preferences into a subset:

- `weights` (default): the policy holds one log-weight per cluster, starting at the cluster's share of the pool. Each candidate perturbs the log-weights with Gaussian noise (`search.weight_sigma`) and draws examples from every cluster in proportion to the perturbed weights. The starting policy is therefore uniform random sampling, and no cluster is left out. The run also saves `policy_subset.json`, one subset drawn from the final learned weights, which the final evaluation scores next to the validation winner.
- `quota`: the policy picks clusters, and each chosen cluster contributes `search.examples_per_cluster` random examples (default 360, about 16 of 32 clusters per 5% subset). The first results used this. On AG News it skews labels, because clusters are 83% single-label, and its subsets scored below random ones on average. Pass `search.construction=quota` to reproduce those runs (`rl_seed*`).

Quick CPU smoke run of the search (a few minutes):

```bash
python -m parallel_rl_data_selection.search --method rl --force train.subset_size=64 \
    search.examples_per_cluster=8 search.train_steps=3 search.batch_size=2 search.num_updates=2 \
    train.batch_size=4 train.max_eval_examples=64 search.output_dir=results/smoke_cpu/search
```

## Days 6–8: synchronous Ray evaluation

Each Ray worker is a persistent actor that reserves `parallel.gpus_per_worker` GPUs, loads the base model once, and runs trials on request with a fresh LoRA adapter each time. The evaluator hands the next candidate to whichever worker frees up and returns once the whole batch is done; the policy updates once per batch.

```bash
# Search with Ray workers (output: results/search/<method>_seed<seed>_ray<N>/)
python -m parallel_rl_data_selection.search --method rl --evaluator ray --workers 1
python -m parallel_rl_data_selection.search --method rl --evaluator ray --workers 2

# Replay one fixed candidate set on 1 and 2 workers: reward agreement, overlap, speedup
python -m parallel_rl_data_selection.replay
```

`results/replay/seed<seed>/report.json` reports, per worker count: evaluation wall time and speedup (worker startup excluded and timed separately), max per-candidate reward difference against `replay.tolerance` (0.5 macro-F1 points), timestamp overlap, worker idle time and dispatch latency. `updates.jsonl` in each search run also logs per-batch idle time and overlap.

Ray refuses to start more workers than there are GPUs. To run two workers on one GPU set `parallel.gpus_per_worker=0.5`; that measures contention, not the one-GPU-per-worker speedup.

### Workers on a second machine

`parallel.address` joins a running Ray cluster instead of starting Ray locally, so a second worker can use the GPU of another PC on the same network. Each worker loads the splits from its own disk, so the second machine needs the same setup at the same absolute path:

```bash
# On the second PC: same repo commit at the same path as on the first, same conda env.
conda env create -f environment.yml && conda activate parallel-rl-ds
# From the first PC, copy the splits (the only data the workers read):
rsync -a data/splits/ <user>@<second-pc>:<same-repo-path>/data/splits/

# Ray requires token authentication once the head listens on the network. Create the token
# on the first PC, copy it to the second, and set RAY_AUTH_MODE=token in every shell that
# runs a ray or search/replay command below.
ray get-auth-token --generate                          # first PC, writes ~/.ray/auth_token
scp ~/.ray/auth_token <user>@<second-pc>:.ray/auth_token   # second PC: mkdir -p ~/.ray first
export RAY_AUTH_MODE=token                             # both PCs

# First PC (head), then second PC:
ray start --head --port=6379 --num-gpus=1
ray start --address=<first-pc-ip>:6379 --num-gpus=1
ray status                      # on the first PC: should list 2 nodes and 2 GPUs

# First PC: check the cluster without the model, then run the real search.
python -m parallel_rl_data_selection.replay --runner synthetic parallel.address=auto parallel.gpus_per_worker=0 synthetic.trial_s=2
python -m parallel_rl_data_selection.search --method rl --evaluator ray --workers 2 parallel.address=auto

ray stop                        # on both PCs when done
```

Cluster runs go to `<run>_seed<seed>_ray<N>_cluster/`, so they do not overwrite single-machine runs, and the report compares each with the one-worker run of the same method and seed. Both machines need matching Python and Ray versions and a firewall that lets them reach each other. With different GPU models every batch waits for the slower card, so the speedup is below 2×.

Model-free check of the Ray path on any machine (2 s sleep per trial):

```bash
python -m parallel_rl_data_selection.replay --runner synthetic parallel.gpus_per_worker=0 synthetic.trial_s=2
```

## Days 9–10: final evaluation and report

```bash
# Retrain every search winner, one single random subset, and the full pool with the final
# recipe (final.* in configs/search.yaml) and score on the official test set.
# Resumable: (source, seed) pairs already in results/final/records.jsonl are skipped.
python -m parallel_rl_data_selection.final
python -m parallel_rl_data_selection.final --runs results/search/rl_seed0_ray1 --skip-full

# Collect preprocessing, search, speedup, replay and test results
python -m parallel_rl_data_selection.report     # -> reports/results.md, reports/results.json
```

## Demo

Runs every stage on a 4,000-example pool with tiny trials (`configs/demo.yaml`); CPU is enough and the numbers are not results.

The demo's data is bundled in `sample_data/`: a 4,000-example pool, 400 validation examples and the 7,600-example test split of AG News (`fancyzhx/ag_news` on Hugging Face) as Parquet files with columns `id, text, label`, plus the manifest. `scripts/demo.sh` copies it to `data/demo/splits/`, so the demo does not download the dataset; the models are still downloaded on first use. The full experiment downloads AG News itself.

```bash
conda activate parallel-rl-ds
bash scripts/demo.sh      # -> results/demo/report/results.md
```

## Full experiment

```bash
python -m parallel_rl_data_selection.pilot                     # check the pilot-derived values in configs/search.yaml
python -m parallel_rl_data_selection.cluster --force           # re-time embedding/clustering on GPU
for seed in 0 1 2; do
  python -m parallel_rl_data_selection.search --method rl --evaluator ray --workers 1 search.seed=$seed
  python -m parallel_rl_data_selection.search --method rl --evaluator ray --workers 2 search.seed=$seed   # needs 2 GPUs
  python -m parallel_rl_data_selection.search --method random --evaluator ray --workers 1 search.seed=$seed
done
python -m parallel_rl_data_selection.replay
python -m parallel_rl_data_selection.final
python -m parallel_rl_data_selection.report
```

### Optional label-noise condition

`configs/noise.yaml` repeats the search on a copy of the pool with 20% of labels flipped uniformly to a different class (`data.label_noise`). Validation and test stay clean. The pool's IDs are unchanged, so the clean pool's embeddings are reused; splits, clusters and results go to `data/noise20/` and `results/noise20/`.

```bash
N="--config configs/noise.yaml"
python -m parallel_rl_data_selection.cluster $N
python -m parallel_rl_data_selection.search $N --method rl --evaluator ray --workers 1
python -m parallel_rl_data_selection.search $N --method random --evaluator ray --workers 1
python -m parallel_rl_data_selection.final $N
python -m parallel_rl_data_selection.report $N --out reports/noise20
```

`configs/noise_structured.yaml` instead confines the noise to a random half of the clusters (40% of labels flipped there, none elsewhere, about 19% of the pool). With uniform noise every cluster is equally noisy, so a cluster-level policy has nothing to find; here it can learn to draw less from the noisy clusters. The report shows the policy's weight on the noisy clusters at the start and end of each search. It reuses the clean pool's embeddings and clusters, so run the clean `cluster` step first.

```bash
N="--config configs/noise_structured.yaml"
python -m parallel_rl_data_selection.search $N --method rl --evaluator ray --workers 1
python -m parallel_rl_data_selection.search $N --method random --evaluator ray --workers 1
python -m parallel_rl_data_selection.final $N
python -m parallel_rl_data_selection.report $N --out reports/noise_structured
```

`search.seed` varies policy sampling, the random baseline and trial seeds; the top-level `seed` fixes the splits and clusters and should stay the same across compared runs.

## Tests

```bash
pytest            # all tests; test_trial.py downloads the Qwen3 tokenizer
pytest -m "not network"
```

## Layout

- `src/parallel_rl_data_selection/` — `data.py` (splits), `trial.py` (one LoRA trial, reusable as a persistent worker), `pilot.py` (day 1–2 timing pilot), `embed.py` and `cluster.py` (cached embeddings and k-means), `policy.py` (weight and quota cluster policies, subset construction, REINFORCE), `search.py` (synchronous search runner and evaluator interface), `parallel.py` (Ray workers and evaluator), `replay.py` (1 vs N worker replay), `config.py`.
- `sample_data/` — small AG News splits used by the demo.
- `configs/` — experiment settings (`search.yaml` inherits from `pilot.yaml`; `noise.yaml`, `noise_structured.yaml` and `demo.yaml` inherit from `search.yaml`).
- `tests/` — split isolation, trial reproducibility and adapter reset, k-means, exact subset size, without-replacement log probabilities, REINFORCE learning on a synthetic reward, trial-budget parity between methods, and Ray result order, overlap, speedup and GPU over-subscription refusal.
- `reports/` — timing and quality tables.
