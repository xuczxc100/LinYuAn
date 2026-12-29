# SLM Phase 1 result (2026-12-29) — Exploratory

One run of `docs/protocols/slm_phase1_exploratory_v1.md` at commit `40592fe`, after independent pre-run review. Evidence: `run.json` (argv, image ID, input digests, container inspect), `stdout` (per-seed records and final contrasts), `stderr`. Duration 1632.62 s.

Mean test accuracy over 8 seeds:

| Arm | Accuracy |
|---|---:|
| `pretrained` | 0.325 |
| `random` | 0.195 |
| `shuffled` | 0.294 |
| `tokens` | 0.291 |
| `gru` | 0.325 |
| `heuristic last_value` | 0.338 |
| `heuristic most_frequent` | 0.356 |
| `heuristic first_write_of_key` | 0.404 |

- **A (representation better than random): passed.** pretrained − random mean +0.130, 95% bootstrap CI [+0.116, +0.145], 8/8 seeds.
- **B (supports latest-write lookup): not supported.** pretrained does not beat any of the three heuristics (vs last value −0.013, most frequent −0.031, first write −0.079).

## Reading
No arm learned latest-write lookup under this data and training budget, including the end-to-end GRU. The token-only and shuffled-order arms sit near the pretrained arm, so A mainly shows that random-weight final-token features are a poor input for this readout; it does not show that pretraining provides state tracking or cognition. The protocol had no positive control showing the task is learnable with 1,024 examples, so the result cannot separate representation limits from an insufficient readout or budget. Training accuracy was not recorded. One pretrained checkpoint, synthetic data, CPU only. No M3 or acceptance gate is affected.

A follow-up needs a new protocol with fresh seeds, a learnability control fixed in advance, and no reuse of these test sets for tuning.
