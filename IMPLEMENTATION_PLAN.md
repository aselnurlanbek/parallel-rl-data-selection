# Two-week implementation plan

**GitHub repository:** `parallel-rl-data-selection`

**Repository description:** GPU-accelerated clustering and distributed reinforcement learning for selecting LLM fine-tuning data.

**Reference:** Jha, A., Gupta, H., & Nandi, A. (2025). *RL-Guided Data Selection for Language Model Finetuning.* arXiv:2509.25850.

## Research question

Does synchronous Ray evaluation shorten RL-based data selection on AG News while preserving the test quality of the final model?

The two-week implementation uses a fixed AG News training pool, `all-MiniLM-L6-v2` embeddings, PyTorch mini-batch k-means, REINFORCE for subset selection, and short LoRA fine-tuning trials on `Qwen3-0.6B`. The primary comparison uses one versus two GPU workers. Async updates, DBpedia-14, and four- and eight-worker scaling are follow-up work.

### Relation to the reference paper

The paper uses a dense per-step reward from a small proxy model (change in proxy loss when a cluster is added), 64 k-means clusters, DQN/PPO/CLIMB-Disc, and about 500 episodes. This plan instead uses a sparse terminal reward from a full LoRA trial and REINFORCE, with a much smaller trial budget, and it focuses on evaluation throughput rather than selection quality alone. The paper's gains over random selection appear mainly on noisy datasets (MetaHate, GooglePlay) and not on clean ones (ANLI, MMLU). AG News is clean and balanced, so the plan expects RL and random search to land close together on the clean pool and adds an optional label-noise condition where selection has real signal to find.

## Fixed settings (defaults, confirmed or adjusted by the day 1–2 pilot)

| Setting | Default | Notes |
| --- | --- | --- |
| Training pool | AG News train minus validation split (~115k) | Stable example IDs |
| Validation split | 5,000 examples, stratified by label, carved from AG News train | Large enough that reward noise does not swamp candidate differences |
| Test split | Official AG News test (7,600) | Used only for final evaluation |
| Clusters | k = 32 (pilot may try 16) | Fewer arms than the paper's 64, because the trial budget is far smaller |
| Subset size | 5% of pool (~5,750 examples) | Matches the paper's budget; pilot may shrink it for runtime |
| Classifier | `AutoModelForSequenceClassification` on Qwen3-0.6B + LoRA | Faster than generative labels and gives macro-F1 directly |
| Candidate batch per policy update | 4 (6–8 if budget allows) | Fixed across all runs |
| Replay tolerance | ≤ 0.5 macro-F1 points per trial | GPU training is not bit-exact |
| Training steps per trial | 300 (batch size 16, ~0.83 epochs) | Pilot: 64 s per trial (55 s training, 9 s validation), validation macro-F1 0.912 |
| Trial budget per search | 100 (25 updates × 4 candidates) | ~1.8 h on one worker; 224 trials would fit in 4 h |
| Peak GPU memory per trial | 5.5 GB | Two workers fit on one 24 GB GPU for the contention experiment |

### Pilot measurements (RTX 3090, one random 5% subset, trial seeds 0 and 1)

| Training steps | Validation macro-F1 (two seeds) | Seconds per trial | Trials in 4 h, one worker |
| --- | --- | --- | --- |
| 150 | 0.8957, 0.8972 | 37 | 385 |
| 300 | 0.9103, 0.9142 | 64 | 224 |

The two seeds at 300 steps differ by 0.4 macro-F1 points on the same subset. That is close to the 0.5-point replay tolerance and is the noise floor that subset differences have to exceed. It comes from two trials, so it is a first look, not an estimate.

## Schedule

| Days | Work | Completion check |
| --- | --- | --- |
| 1–2 | Create deterministic train-pool and validation splits. Reserve the official test split. Implement one LoRA classification trial and measure runtime and peak GPU memory. Use those measurements to set the subset size, training steps, cluster count, and total trial budget. | One pilot config produces a validation score and a timing record on one GPU. The fixed-settings table is updated with the measured values. |
| 3–5 | Cache embeddings and cluster assignments keyed by stable example IDs. Implement the cluster policy, fixed-budget subset construction, REINFORCE updates with a batch-mean baseline, and a size-matched random baseline. Run the complete search with one GPU worker. | The run saves candidate IDs, validation rewards, policy entropy per update, and the winning subset. |
| 6–8 | Evaluate candidates with two synchronous Ray workers, reserving one GPU per worker. Each worker is a persistent actor that keeps the base model loaded. Reuse the same evaluator and fixed candidate batch size per policy update. Replay a predetermined candidate batch on one and two workers. | Both runs complete the same number of trials. Replayed rewards agree within 0.5 macro-F1 points, and trial timestamps confirm overlap. |
| 9–10 | Run the final comparisons, including the cheap baselines. Retrain on the selected subsets, evaluate on the official test set, and package commands, configs, and results. If time remains, repeat RL vs. random search on the label-noise pool. | A small demo runs from a fresh checkout. The report and slides include search timings, overhead breakdown, and final test scores. |

## Implementation details

1. **Data and clustering.** Store stable example IDs and split membership. Embed only the training pool with batched GPU inference. Save each embedding and its cluster assignment keyed by example ID. Record cluster sizes and per-cluster label distributions.

2. **Subset policy.** The policy is a vector of k state-independent logits. Construct a subset as follows:
   - A cluster is *eligible* if it has not been chosen yet and still has unused examples.
   - Sample eligible clusters one at a time without replacement. At each step, compute the probability with a softmax over the **remaining eligible clusters only**, so the log probability matches the actual sampling distribution (Plackett–Luce).
   - Each chosen cluster contributes a fixed quota of distinct examples drawn at random with the trial seed (`search.examples_per_cluster`, default 360), until the next cluster would exceed the subset size. The last cluster contributes only the remainder. Every subset therefore has exactly the fixed size. A quota is needed because AG News clusters at k = 32 hold 1.4k–9k examples (median 3.3k) and are 83% single-label on average: whole clusters would put only one to three label-skewed clusters in a 5% subset. With the quota, about 16 of 32 clusters enter each subset, as in the paper's per-cluster subsampling.
   - Log the ordered cluster choices, the per-step log probabilities, the example IDs, and the seed.

   **Revision after the first results (weights construction, now the default).** The quota construction above leaves about half of the clusters out of every subset. Its subsets scored below uniform random ones on average (0.909 against 0.913 validation macro-F1 on the clean pool), so the search started behind the baseline. The replacement keeps one log-weight per cluster, initialised to the cluster's share of the pool:
   - A candidate samples log-weights from a Gaussian centred on the policy's (fixed standard deviation `search.weight_sigma`) and draws examples from every cluster in proportion to the softmax of the sample. Every subset still has exactly the fixed size.
   - The log probability is the Gaussian density of the sampled log-weights, so REINFORCE applies unchanged. The regulariser is the KL divergence from the pool shares instead of an entropy bonus.
   - The unperturbed starting policy is uniform random sampling of the pool. One subset drawn from the final policy is evaluated alongside the validation winner.

3. **Policy update (REINFORCE).**
   - Reward for candidate *i*: validation macro-F1 of its trial.
   - Advantage: reward minus the **mean reward of the current candidate batch**, optionally divided by the batch standard deviation. The fixed reference score is kept only for reporting.
   - Gradient: sum over candidates of advantage × sum of per-step log probabilities. Use Adam on the logits, plus a small entropy bonus to avoid early collapse.
   - Log policy entropy and the top-k cluster probabilities after every update, so the report can show whether the policy moved away from uniform. With a small trial budget it may not, and the report must say so.

4. **Trial evaluator.** Each Ray worker is a persistent actor that loads the base Qwen3-0.6B classifier once. Each trial resets to a fresh LoRA adapter, classification head, and optimizer, trains for a fixed number of steps with a fixed trial seed and deterministic flags (`torch.use_deterministic_algorithms` where supported, fixed data order), and evaluates on the full validation split. Log the validation macro-F1, accuracy, trial seed, worker ID, start/end timestamps, and time split into setup, training, and evaluation.

5. **Synchronous scheduler.** Generate a fixed batch of candidates from one policy snapshot. Evaluate the batch serially with one worker or concurrently with two, then apply one policy update after the full batch returns. Keep the batch size fixed across runs. Log idle time per worker, so time lost waiting for the slowest trial in each batch is visible.

6. **Baselines.** All are size-matched to the RL subset:
   - **Random search:** uniform random subsets with the same candidate budget as RL; validation picks the winner.
   - **Single random subset:** one uniform random subset, no search.
   - **Full data:** one LoRA run on the full training pool with the final recipe (one seed is enough; it is an upper reference, not a compared method).

7. **Final evaluation.** Pick each search run's winning subset using validation results. Because validation is used both for rewards and for winner selection, the winner's validation score is optimistically biased. Retrain each winner from a fresh initialization using the same final recipe, then report official test accuracy and macro-F1. Never use the test split during search.

8. **Optional label-noise condition.** Make a noisy copy of the training pool by flipping 20% of labels uniformly to a different class, using a fixed seed. Keep validation and test clean. Re-run clustering assignment (embeddings are unchanged) and repeat RL vs. random search with an identical budget. This tests whether selection helps where the paper found it helps.

   **Revision: structured noise.** Uniform flips make every cluster about equally noisy, so a cluster-level policy cannot avoid them, and RL tied with random search there (88.64 against 88.70 test macro-F1 over three seeds). `configs/noise_structured.yaml` flips 40% of labels inside a random half of the clusters and none elsewhere, about 19% of the pool, so clusters differ in quality.

## Measurements and fallback

- Record search wall-clock time, completed trials, and speedup calculated as one-worker time divided by two-worker time. With synchronous batches the ideal is close to 2×, capped by the slowest trial per batch, so also report per-trial overhead (setup, Ray scheduling, idle waiting). Time embeddings and clustering separately so preprocessing cost is visible.
- Report test accuracy and macro-F1 for one-worker RL, two-worker RL, random search, a single random subset, and full data. Report policy entropy curves for the RL runs. Aim for three seeds if the pilot budget allows. With one seed, present the results as a pilot and leave quality preservation unconfirmed.
- The current development machine has one RTX 3090 (24 GB). On it, the one-GPU fallback below applies: validate the Ray path with one worker, and optionally run two workers sharing the GPU (`parallel.gpus_per_worker=0.5`) as a clearly labeled contention experiment. The one-vs-two-GPU speedup needs a second GPU.
- If compute is tight, drop the label-noise condition first, then the full-data baseline. Reduce the sampled pool or trial budget equally across compared methods. If only one GPU is available, complete the reference experiment and validate the Ray path with one worker. Leave multi-GPU speedup unmeasured.

## Repository layout

- `src/parallel_rl_data_selection/` — data preparation, embeddings, clustering, training, policy, and search runners.
- `configs/` — pilot and final experiment settings.
- `tests/` — checks for split isolation, fixed subset size, correct without-replacement log probabilities, and trial-budget parity across methods.
- `reports/` — timing and quality tables with links to experiment configurations.
- `README.md` — setup, demo, and experiment commands.
