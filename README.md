# parallel-rl-data-selection

GPU-accelerated clustering and distributed reinforcement learning for selecting LLM fine-tuning data.

Research question: does synchronous Ray evaluation shorten RL-based data selection on AG News while preserving the test quality of the final model? See [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md).

Reference: Jha, A., Gupta, H., & Nandi, A. (2025). *RL-Guided Data Selection for Language Model Finetuning.* arXiv:2509.25850.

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

## Tests

```bash
pytest            # all tests; test_trial.py downloads the Qwen3 tokenizer
pytest -m "not network"
```

## Layout

- `src/parallel_rl_data_selection/` — `data.py` (splits), `trial.py` (one LoRA trial, reusable as a persistent worker), `pilot.py` (day 1–2 timing pilot), `config.py`.
- `configs/` — experiment settings.
- `tests/` — split isolation and determinism, trial reproducibility and adapter reset.
- `reports/` — timing and quality tables.
