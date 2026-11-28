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

The current harness generates an episode-local random key/value mapping, inserts a chosen number of distractor association writes on non-query keys, and then queries the target key. `--symbol-offset` only shifts the generated symbol IDs; it does not create a train/test split or establish held-out-symbol generalization. A future learned-model evaluation must construct separate training and test sets and verify their symbol/task separation. Current policies are constant no-context, random chance, and explicit-memory upper bound. The explicit-memory policy is an algorithmic oracle, not a neural model.

Observed run (200 episodes, seed 2026, vocab 16, 8 pairs, delay 0–12): constant no-context 10/200 (0.050), random 9/200 (0.045), explicit-memory 200/200 (1.000). These are harness sanity results from one deterministic run, not evidence of neural learning. Delay-bucket results are emitted in JSON by the CLI. The trainable recurrent, fast-plasticity, and explicit-memory learned variants remain to be implemented and compared.

Hypothesis: an explicit memory or fast plasticity trace improves retrieval of novel within-episode associations as delay grows, relative to a stateless baseline.

Task: generate random symbol pairs per episode. Present key/value associations, insert variable-length competing associations on non-query keys, then query the target key. The current harness does not implement a train/test split. Future learned-model experiments must define and verify held-out symbols/tasks; random seeds and generator version must be saved.

Conditions: stateless MLP; recurrent state; recurrent plus explicit memory; recurrent plus plastic trace. Keep the observation/action schema and training data budget fixed. If capacity differs, report parameter counts and include a capacity-matched control.

Primary metric: exact query accuracy by delay bucket. Secondary metrics: calibration, update norm, state/trace norm, wall-clock/runtime, memory use, and retention after a second sequential task.

Report: per-seed results, aggregate mean and dispersion, confidence intervals where justified, ablations, failures, and exact reproduction command. Do not call this general reasoning or personality evaluation.

## Run records

Store non-sensitive run metadata under `runs/` only when explicitly generated; do not commit raw user interactions or credentials. Each record should identify commit, config hash, dataset generator version, seed, device, dependency versions, metrics, and checkpoint digest.
