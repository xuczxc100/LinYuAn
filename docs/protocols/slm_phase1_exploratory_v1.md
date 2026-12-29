# SLM Phase 1 representation attribution — Exploratory protocol v1

Frozen before any optimizer step (revised once after pre-run independent review, with zero optimizer steps and no test metrics). Exploratory only: it cannot satisfy or replace any M3 gate.

## Question
Do frozen SmolLM2-135M (revision `93efa2f097d58c2a74874c7e644dbc9b0cee75a2`) last-layer hidden states support a trainable readout on a latest-write lookup better than the same architecture with random weights?

## Data
Keys are 4 distinct letters from A–H, values are digits 0–7. An episode writes each key once, then 4 further writes to randomly chosen keys, then queries one key: `A=3;C=5;...;C=1;C?`. Target: the latest value of the queried key (8 classes, chance 0.125, explicit-memory oracle 1.0). Model seeds 5100–5107. Each seed has 1024 train and 512 test episodes from its own PRNG stream; texts are unique across train and test of that seed. Any duplicate or label conflict aborts before the first optimizer step.

## Arms (same episodes per seed)
1. `pretrained`: frozen pretrained backbone, hidden state of the final token.
2. `random`: `LlamaModel(config)` initialised with the model seed, frozen, same extraction.
3. `shuffled`: pretrained backbone, the 8 writes in a per-episode seeded random order, query suffix kept last. The label is unchanged, so this arm cannot know which write was latest.
4. `tokens`: no backbone; one-hot of token id at each position, fed to the readout.
5. `gru`: 64-unit GRU over token ids, trained end to end on the same episodes.

Readout for arms 1–4: standardise on train statistics, then linear(in,128) → tanh → linear(128,8). All arms: Adam 1e-3, batch 64, 30 epochs, no early stopping, no tuning. Arm 4 and 5 differ in parameter count; counts are reported and no capacity-matched claim is made against them.

## Outcomes and rules
Per seed, every arm's test accuracy and NLL, plus three heuristics on the same test split: value of the last write, most frequent value (ties: most recent), first write of the queried key. Intervals are 10,000-draw percentile bootstraps over the 8 seeds of paired accuracy differences. A contrast passes only if mean > 0, CI lower bound > 0 and at least 7/8 seeds positive.
- **A. Representation better than random** (exploratory): `pretrained − random` passes.
- **B. Supports latest-write lookup** (exploratory): A passes and `pretrained` also passes against each of the three heuristics.
The 8 seeds vary data, readout and random backbone; there is one pretrained checkpoint, so nothing generalises to other pretrained models. Secondary contrasts are descriptive. Partial output from an interrupted run is descriptive only and supports no decision.

## Execution
`scripts/isolated_run.py`, model and code mounted read-only, no network, 6 CPUs, 8 GB, 90-minute wall limit, evidence directory written by the supervisor. Non-finite features, loss or logits abort. One run. A crash or limit stop is reported; a rerun is allowed only for a defect that produced no test metrics, and is recorded.

## Frozen inputs
- sandbox/slm_data.py: `8c8a1a6d2de98464893a2a624f6ddc60342aa9e809e7ceb3450121da19e82845`
- model manifest `SHA256SUMS`: `8436aaec0a9d023d17552220fa42006ecb7f660dfbb12c8783a606d9e5a6b4a4`
- sandbox/slm_phase1.py: `052df6719ce82e00f4496bddcaed1fe9b4410b40780cf023f6b85cfacbaeceb0`
- image ID (run by ID, not tag): `sha256:d4bf079659822feced08d48c5208d260ac5323faa276dd0b856dd6b53a0aca71`
