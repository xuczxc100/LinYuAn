# Experiment Protocol

## Principles

- Define one hypothesis and one primary metric before running each experiment.
- Keep task generation, train/validation/test split, seeds, hyperparameters, and code revision recorded.
- Use held-out episodes and report variability across seeds, not only the best run.
- Include simple baselines and ablations; compare equal data and comparable capacity where practical.
- Preserve failed runs and negative results; never select only favorable examples.
- Do not infer human-like psychological traits or consciousness from task scores or activation visualizations.

## Initial experiment: delayed association

Run the deterministic harness:

```bash
PYTHONPATH=src python -m lyacore.benchmarks.delayed_association --episodes 200 --vocab-size 16 --num-pairs 8 --max-delay 12 --seed 2026
```

The current harness generates an episode-local random key/value mapping, inserts a chosen number of distractor association writes on non-query keys, and then queries the target key. The basic `delayed_association` CLI evaluates fixed policies over generated episodes; `--symbol-offset` only shifts symbol IDs and does not create a train/test split. The GRU experiment CLI does use disjoint episode seed ranges, but shares the same symbol vocabulary and does not test held-out-symbol generalization. Current non-neural policies are constant no-context, random chance, and explicit-memory upper bound; the explicit-memory policy is an algorithmic oracle, not a neural model.

Observed run (200 episodes, seed 2026, vocab 16, 8 pairs, delay 0–12): constant no-context 10/200 (0.050), random 9/200 (0.045), explicit-memory 200/200 (1.000). These are harness sanity results from one deterministic run, not evidence of neural learning. Delay-bucket results are emitted in JSON by the CLI.

## M2 GRU pilot (five CPU seeds)

Run one seed with the fixed pilot configuration:

```bash
PYTHONPATH=src python -m lyacore.neural.associative_rnn --train-count 256 --test-count 128 --vocab-size 8 --num-pairs 4 --max-delay 6 --hidden-size 32 --epochs 12 --learning-rate 0.003 --seed 2026 --device cpu
```

Five runs used model seeds 2026–2030. With this configuration, the episode-seed block is `seed × (train_count + test_count)`; training uses the next 256 seeds and testing the following 128. Thus the five train/test sets do not reuse episode seeds across runs. The same symbol vocabulary is used in every split, so this is not held-out-symbol or out-of-distribution generalization. Results below were reproduced from source revision `e7f3f39692dd786afc2572367526ea1f1083a31d` on CPU with PyTorch 2.14.1+cpu.

To reproduce all five runs, execute the documented CLI once per model seed (2026 through 2030) with the configuration above. Each report includes the exact train/test episode seed ranges.

| Policy | Accuracy by seed | Mean ± sample SD |
|---|---|---:|
| Constant no-context | 0.078, 0.109, 0.141, 0.133, 0.109 | 0.114 ± 0.024 |
| Random chance | 0.164, 0.156, 0.156, 0.094, 0.094 | 0.133 ± 0.036 |
| Explicit-memory upper bound | 1.000 each seed | 1.000 ± 0.000 |
| Trained GRU | 0.219, 0.203, 0.219, 0.250, 0.219 | 0.222 ± 0.017 |

The GRU's training loss decreased in all five runs, and its mean score exceeded the simple no-context baselines in this one configuration. It remained far below the algorithmic explicit-memory upper bound. This is a pilot on one synthetic task, not evidence of general reasoning, robust memory, personality, or emotion. Results need broader configurations, capacity-matched controls, uncertainty analysis, and trained plasticity/memory ablations before drawing stronger conclusions. The current GRU does not implement the fast-plasticity trace from `core.py` as a learned mechanism.

## Remaining experiment plan

Hypothesis: an explicit memory or fast plasticity trace improves retrieval of novel within-episode associations as delay grows, relative to a stateless baseline.

Task: generate random symbol pairs per episode. Present key/value associations, insert variable-length competing associations on non-query keys, then query the target key. Use disjoint episode seed ranges for train/test; held-out symbol/task partitions are a future extension. Random seeds and generator version must be saved.

Conditions: constant and random policies, explicit-memory algorithmic upper bound, trained GRU, and future trainable fast-plasticity and learned-memory variants. Keep task/input schema and training episode budget fixed. If capacity differs, report parameter counts and include a capacity-matched control.

Primary metric: exact query accuracy by delay bucket. Secondary metrics: calibration, update norm, state/trace norm, wall-clock/runtime, memory use, and retention after a second sequential task.

Report: per-seed results, aggregate mean and dispersion, confidence intervals where justified, ablations, failures, and exact reproduction command. Do not call this general reasoning or personality evaluation.

## Run records

Store non-sensitive run metadata under `runs/` only when explicitly generated; do not commit raw user interactions or credentials. Each record should identify commit, config hash, dataset generator version, seed, device, dependency versions, metrics, and checkpoint digest.
