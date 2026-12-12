# Slide outline: Parallel RL data selection for LLM fine-tuning

One `##` section per slide. "Say:" lines are speaker notes, not slide text.
All numbers come from `reports/results.md`, `reports/noise20/results.md` and `reports/noise_structured/results.md`.

---

## 1. Title

**Parallel RL-based data selection for LLM fine-tuning**
GPU-accelerated clustering + distributed (Ray) reinforcement learning on AG News

- Reference: Jha, Gupta & Nandi (2025), *RL-Guided Data Selection for Language Model Finetuning*, arXiv:2509.25850
- Repository: `parallel-rl-data-selection`

---

## 2. Problem and research question

- Fine-tuning on all data is expensive; a well-chosen 5% subset may be enough.
- RL can learn which parts of the data to pick, but every reward is a full fine-tuning run, so the search is slow.
- **Question:** does synchronous parallel evaluation with Ray shorten RL-based data selection while preserving the test quality of the final model?

Say: the bottleneck is the trial, not the policy. Each trial takes about a minute on a GPU and a search needs 100 of them.

---

## 3. Midterm feedback and how it was addressed

> TODO: fill in from your own feedback in the attachment (4 Nov midterm). One row per point.

| Feedback | What changed | Where to see it |
| --- | --- | --- |
| (feedback point 1) | (change made) | (slide / result) |
| (feedback point 2) | (change made) | (slide / result) |

Say: if there was no individual feedback, replace this with one line: "No individual feedback; the project followed the midterm plan", and list what was added beyond it (label-noise conditions, weights construction, two-machine support).

---

## 4. Pipeline

1. **Split** AG News: pool 115,000 / validation 5,000 / official test 7,600
2. **Embed** the pool with `all-MiniLM-L6-v2` on GPU (22.0 s)
3. **Cluster** with PyTorch mini-batch k-means, k = 32 (0.77 s)
4. **Search:** a REINFORCE policy over clusters proposes 5% subsets (5,750 examples)
5. **Trial:** LoRA fine-tune Qwen3-0.6B for 300 steps on the subset; reward = validation macro-F1
6. **Final:** retrain on the winning subset (3 epochs, 3 seeds), score on the test set

(Draw this as a left-to-right diagram.)

---

## 5. The RL policy

- One learnable value per cluster; 4 candidates per update, 25 updates = **100 trials per search**
- Reward: validation macro-F1; advantage = reward minus the batch mean
- Two ways to build a subset:
  - **Quota:** the policy picks clusters, 360 random examples from each (about 16 of 32 clusters per subset)
  - **Weights:** draw from every cluster in proportion to learned weights; the starting policy equals uniform random sampling
- Baselines, same size and same trial budget: **random search** (100 random subsets, best on validation wins), **one random subset**, **full pool**

Say: compared with the paper we use a sparse reward from a real LoRA trial and a much smaller budget (100 trials against about 500 episodes).

---

## 6. Parallel design (Ray)

- Each worker is a persistent Ray actor: it loads the base model once and gets a fresh LoRA adapter per trial
- Synchronous scheduler: one batch of 4 candidates goes to the workers, the policy updates when the whole batch is back
- Same candidates, same seeds, same batch size with 1 or N workers, so the search result does not depend on the worker count
- `parallel.address` joins a Ray cluster, so a worker can use the GPU of a second PC

(Diagram: policy → batch of 4 → worker 1 / worker 2 → rewards → policy update.)

---

## 7. What I reused and what I built

| Reused (existing work) | Built in this project |
| --- | --- |
| Idea of cluster-level RL data selection (Jha et al., 2025) | REINFORCE cluster policy with a sparse reward from real LoRA trials |
| AG News dataset | Deterministic pool / validation / test splits with stable example IDs |
| Qwen3-0.6B, `all-MiniLM-L6-v2` (pretrained models) | Two subset constructions: quota and weights |
| PyTorch, Transformers, PEFT (LoRA) | Mini-batch k-means on GPU written in PyTorch |
| Ray (actors, task scheduling) | Persistent trial workers with a fresh adapter per trial; synchronous batch evaluator |
| scikit-learn (metrics) | 1-vs-N worker replay check, two-machine cluster support |
| | Uniform and structured label-noise conditions, final evaluation, report generator, tests |

**What my parts achieved**

- Parallel evaluator: 1.15× faster search on one shared GPU, with identical trials and winner
- Weights construction: removes the quota construction's starting deficit (0.909 against 0.913 validation macro-F1 for random subsets)
- Structured-noise experiment: RL beats random search by about 1–2 test points
- GPU preprocessing: 115,000 examples embedded in 22.0 s and clustered in 0.77 s

Say: the libraries give me training and scheduling primitives; the selection method, the evaluation protocol and the experiments are mine.

---

## 8. Experimental setup

| Setting | Value |
| --- | --- |
| Hardware | one RTX 3090 (24 GB) |
| Model | Qwen3-0.6B + LoRA (r = 16), sequence classification |
| Trial | 300 steps, batch 16, about 67 s, 5.5 GB peak GPU memory |
| Search | 100 trials, about 112 min on one worker |
| Repeats | 3 search seeds per method, 3 retraining seeds per winner |
| Conditions | clean pool, 20% uniform label noise, structured label noise |

- 27 searches of 100 trials in total (12 clean, 6 uniform noise, 9 structured noise)

---

## 9. Result 1: speed

| Seed | 1 worker | 2 workers, one shared GPU | Speedup | Same trials and winner |
| --- | --- | --- | --- | --- |
| 0 | 113.0 min | 98.7 min | 1.15× | yes |
| 1 | 113.8 min | 99.1 min | 1.15× | yes |
| 2 | 113.2 min | 98.8 min | 1.15× | yes |

- Two workers sharing one GPU: each trial slows from 68 s to 118 s, so the net gain is only 1.15×
- Scheduler overhead is negligible: with a synthetic 2 s trial, two workers give exactly 2.00×
- **Limitation:** the one-GPU-per-worker speedup needs a second GPU and is not measured

Say: this measures GPU contention. The synthetic run shows the Ray layer itself scales; the GPU is the limit.

> Placeholder if the second-GPU run finishes: add a row "2 workers, one GPU each (two PCs)" with its wall time and speedup, and remove the limitation bullet.

---

## 10. Result 2: parallelism does not change the outcome

- 1-worker and 2-worker searches produce trial-for-trial identical rewards and the same winner on all 3 seeds
- Replay of 8 fixed candidates: max reward difference 0.00 points (tolerance 0.5), 99% of trial time overlapped
- Final test scores of the 1-worker and 2-worker winners are identical (for example seed 0: 91.93 ± 0.20 both)

Say: this answers the "preserving quality" half of the research question: yes.

---

## 11. Result 3: clean pool

Test macro-F1 (%), mean ± std over 3 search seeds:

| Method | Test macro-F1 |
| --- | --- |
| Full pool (115,000 examples) | 94.59 |
| One random 5% subset | 92.17 ± 0.07 |
| Random search winner | 92.10 ± 0.23 |
| RL winner (weights) | 92.13 ± 0.28 |
| RL winner (quota) | 91.94 ± 0.33 |

- RL ties with random selection: differences are smaller than the spread
- 5% of the data loses only about 2.4 points against the full pool
- Expected: AG News is clean and balanced, and the paper also finds no gain on clean datasets

---

## 12. Result 4: uniform label noise (20% of pool labels flipped)

| Method | Test macro-F1 |
| --- | --- |
| Full pool | 93.47 |
| One random 5% subset | 87.91 ± 0.39 |
| Random search winner | 88.70 ± 0.73 |
| RL winner (quota) | 88.64 ± 0.61 |

- RL and random search tie again; both beat a single random subset by about 0.8 points
- Reason: every cluster is equally noisy, so a cluster-level policy has nothing to find

---

## 13. Result 5: structured label noise (40% flipped in half of the clusters)

| Method | Test macro-F1 | Seed 0 | Seed 1 | Seed 2 |
| --- | --- | --- | --- | --- |
| Full pool | 93.56 | | | |
| One random 5% subset | 85.31 ± 0.36 | | | |
| Random search winner | 86.08 ± 1.41 | 85.70 | 87.69 | 84.84 |
| RL winner (weights) | 87.00 ± 1.08 | 87.14 | 85.97 | 87.90 |
| RL winner (quota) | 88.04 ± 1.05 | 88.32 | 87.06 | 88.74 |

- RL is ahead of random search on average (+1.96 quota, +0.92 weights) and on 2 of 3 seeds
- The policy learns to avoid noisy clusters: its weight on them falls from 50% to 31–42% (quota) and from 47% to 32–44% (weights)
- Caveat: the gain is about the size of the spread, with only 3 seeds

(Bar chart with error bars works well here.)

---

## 14. Discussion

- **When RL helps:** only when clusters differ in quality. Clean or uniformly noisy data: no gain over random search.
- **Reward noise:** two trial seeds on the same subset differ by about 0.4 points, which is as large as the differences between candidates on clean data. 100 trials is a small budget for this signal.
- **Parallel speed:** sharing one GPU gives 1.15×; real scaling needs one GPU per worker. The synchronous design also waits for the slowest trial in each batch.

---

## 15. Limitations and future work

- Two-GPU speedup not measured (cluster support is implemented and tested with a synthetic runner)
- One dataset, one model, 3 seeds, 100 trials per search
- Next: one GPU per worker on 2+ machines, asynchronous policy updates, 4 and 8 workers, a naturally noisy dataset, larger trial budget

---

## 16. Conclusion

- Built a full pipeline: GPU embedding and clustering, REINFORCE subset selection, Ray-parallel LoRA trials, final test evaluation
- Parallel evaluation keeps results identical: same trials, same winner, same test score
- Speedup on one shared GPU is 1.15×; the scheduler itself scales 2.00× when the GPU is not the limit
- RL selection matches random selection on clean data and shows a gain of about 1–2 points under structured label noise

---

## Appendix: how to run the program

**Setup**

```bash
git clone <repository-url> && cd parallel-rl-data-selection
conda env create -f environment.yml
conda activate parallel-rl-ds
```

**Quick demo (CPU is enough, a few minutes, every stage on a 4,000-example pool)**

```bash
bash scripts/demo.sh          # -> results/demo/report/results.md
```

**Full experiment (one GPU, about 1.9 h per search)**

```bash
python -m parallel_rl_data_selection.data        # splits
python -m parallel_rl_data_selection.cluster     # embeddings + k-means
python -m parallel_rl_data_selection.search --method rl --evaluator ray --workers 1
python -m parallel_rl_data_selection.search --method random --evaluator ray --workers 1
python -m parallel_rl_data_selection.replay      # 1 vs 2 worker check
python -m parallel_rl_data_selection.final       # retrain winners, test scores
python -m parallel_rl_data_selection.report      # -> reports/results.md
```

**Two workers**

```bash
# one shared GPU
python -m parallel_rl_data_selection.search --method rl --evaluator ray --workers 2 parallel.gpus_per_worker=0.5
# two PCs, one GPU each (same repo path, splits and ~/.ray/auth_token on both)
RAY_AUTH_MODE=token ray start --head --port=6379 --num-gpus=1            # PC 1
RAY_AUTH_MODE=token ray start --address=<pc1-ip>:6379 --num-gpus=1       # PC 2
RAY_AUTH_MODE=token python -m parallel_rl_data_selection.search --method rl --evaluator ray --workers 2 parallel.address=auto
```

- Data: the demo uses the bundled `sample_data/`; the full experiment downloads AG News from Hugging Face on the first run
- Tests: `pytest -m "not network"`
