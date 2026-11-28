# Experiment Protocol

## Principles

- Define one hypothesis and one primary metric before running each experiment.
- Keep task generation, train/validation/test split, seeds, hyperparameters, and code revision recorded.
- Use held-out episodes and report variability across seeds, not only the best run.
- Include simple baselines and ablations; compare equal data and comparable capacity where practical.
- Preserve failed runs and negative results; never select only favorable examples.
- Do not infer human-like psychological traits or consciousness from task scores or activation visualizations.

## Initial experiment: delayed association

Hypothesis: an explicit memory or fast plasticity trace improves retrieval of novel within-episode associations as delay grows, relative to a stateless baseline.

Task: generate random symbol pairs per episode. Show a key and associated value, insert variable-length distractor sequences, then query the key. Symbols used in test episodes are held out from training. Random seeds and generator version must be saved.

Conditions: stateless MLP; recurrent state; recurrent plus explicit memory; recurrent plus plastic trace. Keep the observation/action schema and training data budget fixed. If capacity differs, report parameter counts and include a capacity-matched control.

Primary metric: exact query accuracy by delay bucket. Secondary metrics: calibration, update norm, state/trace norm, wall-clock/runtime, memory use, and retention after a second sequential task.

Report: per-seed results, aggregate mean and dispersion, confidence intervals where justified, ablations, failures, and exact reproduction command. Do not call this general reasoning or personality evaluation.

## Run records

Store non-sensitive run metadata under `runs/` only when explicitly generated; do not commit raw user interactions or credentials. Each record should identify commit, config hash, dataset generator version, seed, device, dependency versions, metrics, and checkpoint digest.
