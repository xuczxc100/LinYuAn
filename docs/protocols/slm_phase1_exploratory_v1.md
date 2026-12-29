# SLM Phase 1 representation attribution — Exploratory protocol v1

Frozen before any optimizer step. Exploratory only: it cannot satisfy or replace any M3 gate.

## Question
Do frozen SmolLM2-135M (revision `93efa2f…`) last-layer hidden states support a trainable readout on a latest-write lookup better than the same architecture with random weights?

## Data
Keys are 4 distinct letters from A–H, values are digits 0–7. An episode writes each key once, then 4 further writes to randomly chosen keys, then queries one key: `A=3;C=5;...;C=1;C?`. Target: the latest value of the queried key (8 classes, chance 0.125, explicit-memory oracle 1.0). Model seeds 5100–5107. Each seed has 1024 train and 512 test episodes from its own PRNG stream; texts are unique across train and test of that seed. Any duplicate or label conflict aborts before the first optimizer step.

## Arms (same episodes per seed)
1. `pretrained`: frozen pretrained backbone, hidden state of the final token.
2. `random`: `LlamaModel(config)` initialised with the model seed, frozen, same extraction.
3. `shuffled`: pretrained backbone, token order permuted by a per-episode seeded permutation.
4. `tokens`: no backbone; one-hot of token id at each position, fed to the readout.
5. `gru`: 64-unit GRU over token ids, trained end to end on the same episodes.

Readout for arms 1–4: standardise on train statistics, then linear(in,128) → tanh → linear(128,8). All arms: Adam 1e-3, batch 64, 30 epochs, no early stopping, no tuning. Arm 4 and 5 differ in parameter count; counts are reported and no capacity-matched claim is made against them.

## Outcomes and rule
Primary: per-seed test accuracy `pretrained − random`, paired; 10,000-draw percentile bootstrap 95% CI over the 8 seeds. "Supported (exploratory)" only if mean > 0, CI lower bound > 0 and at least 7/8 seeds positive. Otherwise "not supported". All arm accuracies and NLL are reported per seed; secondary contrasts are descriptive.

## Execution
`scripts/isolated_run.py`, model and code mounted read-only, no network, 6 CPUs, 8 GB, 30-minute wall limit. One run. A crash or limit stop is reported; a rerun is allowed only for a defect that produced no test metrics, and is recorded.
