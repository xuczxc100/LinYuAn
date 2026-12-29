# Latest-write learnability control (2026-12-29) — Exploratory

Protocol `docs/protocols/slm_learnability_v1.md`, commit `7ea7b06`, reviewed before running; three parallel offline containers, one per seed (evidence in `seed*/`).

| Seed | Test accuracy at 4,096 | 16,384 | 65,536 |
|---|---:|---:|---:|
| 5200 | 0.309 | 0.326 | 0.888 |
| 5201 | 0.319 | 0.319 | 0.858 |
| 5202 | 0.294 | 0.317 | 0.779 |

**Not shown learnable:** no tier reached 0.90 on all seeds. Per the frozen rule this line stops; no v2 comparison was run. This is not evidence that the task is unlearnable: accuracy rose sharply at the largest tier, which also had the most optimizer steps. It suggests that Phase 1's 1,024 training examples may have been too few, so arm B cannot separate representation limits from training budget. It does not change the Phase 1 conclusions.
