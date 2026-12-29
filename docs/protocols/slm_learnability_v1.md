# Latest-write learnability control — Exploratory protocol v1

Frozen before any optimizer step. Positive control for SLM Phase 1, which no arm learned. No pretrained model is involved and no Phase 1 test set is reused.

- Data: the Phase 1 generative rule, character tokens, fresh seeds 5200–5202. Per seed one stream of unique episodes: first 2,048 are test, training tiers are prefixes of the rest (4,096; 16,384; 65,536).
- Model: the Phase 1 GRU arm shape (64 units). Adam 1e-3, batch 64, 30 epochs, no early stopping or tuning. Each tier trains from the same initial seed.
- Rule: **learnable** if some tier reaches test accuracy ≥ 0.90 on all 3 seeds; report the smallest such tier. Otherwise "not shown learnable" and this line stops: no larger model, longer training or v2 comparison is run from this protocol.
- Larger tiers also take more optimizer steps; data size and step count are not separated.
- Execution: one `scripts/isolated_run.py` container per seed, run in parallel, 2 CPUs, 4 GB, 45-minute limit, no network. Image ID `sha256:d4bf079659822feced08d48c5208d260ac5323faa276dd0b856dd6b53a0aca71`. One run.
