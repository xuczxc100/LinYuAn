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

Per-delay GRU accuracy by seed (reproduced from the same five CPU runs; each delay bucket has 18 or 19 episodes):

| Delay | Seed 2026 | 2027 | 2028 | 2029 | 2030 | Mean ± sample SD |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.211 | 0.158 | 0.053 | 0.368 | 0.316 | 0.221 ± 0.126 |
| 1 | 0.211 | 0.211 | 0.316 | 0.105 | 0.158 | 0.200 ± 0.078 |
| 2 | 0.222 | 0.111 | 0.167 | 0.278 | 0.222 | 0.200 ± 0.063 |
| 3 | 0.278 | 0.167 | 0.111 | 0.333 | 0.056 | 0.189 ± 0.115 |
| 4 | 0.167 | 0.222 | 0.333 | 0.278 | 0.111 | 0.222 ± 0.088 |
| 5 | 0.167 | 0.111 | 0.222 | 0.222 | 0.167 | 0.178 ± 0.046 |
| 6 | 0.278 | 0.444 | 0.333 | 0.167 | 0.500 | 0.344 ± 0.133 |

The exact source identifier for this per-delay reproduction is `5b6fbc02365bc3abbc6b3352407a06c266201501-srcc089ad5390cad10d409ebcaf0f5ef7e5a8f7fe27cf612da4c2b914bab38550a1`; Python 3.11.15 and PyTorch 2.14.1+cpu were used. The small, noisy buckets show no monotonic accuracy decrease with delay (delay 6 is higher here), so the pooled 22.2% cannot be attributed to delay alone. Combined with the one-seed no-delay, more-data, and longer-training ablations below, this is consistent with a weak learned solution to arbitrary episode-local binding/generalization in this configuration, but does not identify a unique root cause. More repetitions per delay and held-out-symbol/task tests remain needed.

The GRU's training loss decreased in all five runs, and its mean score exceeded the simple no-context baselines in this one configuration. It remained far below the algorithmic explicit-memory upper bound. This is a pilot on one synthetic task, not evidence of general reasoning, robust memory, personality, or emotion. Results need broader configurations, capacity-matched controls, uncertainty analysis, and trained plasticity/memory ablations before drawing stronger conclusions. The current GRU does not implement the fast-plasticity trace from `core.py` as a learned mechanism.

## M2 GRU pilot: review and follow-up ablations

The five-seed pilot used seeds 2026–2030 and non-overlapping train/test episode seed ranges. The independent review found no result-invalidating logic defect; CI passed at reviewed revision `5b6fbc02365bc3abbc6b3352407a06c266201501`. Local reproduction after installing PyTorch 2.14.1+cpu matched the recorded mean (`0.221875`) and sample SD (`0.01712`). The five per-seed test scores are `0.219, 0.203, 0.219, 0.250, 0.219`.

Exploratory one-seed ablations (seed 2026; not preregistered confirmatory evidence):

| Condition | Test accuracy | Train loss start → end |
|---|---:|---:|
| Pilot: 256 train / 128 test, delay 0–6, 12 epochs | 0.219 | 2.091 → 0.353 |
| No distractor delay: same counts, delay 0 only | 0.188 | 2.091 → 0.244 |
| More episodes: 2048 train / 512 test, delay 0–6, 12 epochs | 0.252 | 1.946 → 0.865 |
| More epochs: pilot counts, 60 epochs | 0.219 | 2.091 → 0.0035 |

Interpretation: increasing training episodes gave only a small one-seed gain; training much longer reduced training loss but did not improve held-out accuracy, and removing delay did not solve the task. This supports a generalization/algorithmic-binding limitation in this configuration rather than proving one unique root cause. The task requires a fixed-weight recurrent classifier to learn arbitrary episode-local key/value binding from a final-query loss; the GRU is reset each episode and does not perform explicit online weight updates. The five-seed M2 result therefore cannot establish durable Core learning. M3 tests an explicit fast-weight mechanism against that limitation.

## M3 online plasticity experiment

Command (run for seeds 2026–2030):

```bash
LYACORE_REVISION="$(git rev-parse HEAD)-src$(sha256sum src/lyacore/neural/plasticity.py src/lyacore/neural/continual.py | sha256sum | cut -d' ' -f1)" PYTHONPATH=src .venv/bin/python -m lyacore.neural.plasticity --train-count 128 --test-count 128 --vocab-size 8 --num-pairs 4 --max-delay 6 --hidden-size 16 --epochs 12 --seed 2026
```

The learned controller receives typed synthetic write/distractor observations, the current prediction and target (which define prediction error), recurrent state, and a trainable latent vector. It emits an event gate, learning-rate factor, update magnitude, and per-connection scope. Each event updates episode-local fast weights; meta-training updates slow weights, plasticity parameters, recurrent controller weights, and the latent vector. Immediate state, fast weights, and slow weights are separately inspectable. The task supervises the event gate using synthetic event type; no scenario-to-emotion rules are used. This is an algorithmic plasticity test, not a validated affect or human-personality model. It completes only the online-plasticity substage of M3; the original affect/motivation objective remains proposed and requires separate operationalization and evaluation before M3 can be called complete.

Five independently seeded runs, each with 128 train and 128 held-out episodes, 8 symbols, 4 associations, delays 0–6, and 12 meta-training epochs:

The reproduced runs used Python 3.11.15 and PyTorch 2.14.1+cpu on CPU. Run reports capture the code revision, dependency versions, and exact train/test seed ranges. For the implementation under review, `LYACORE_REVISION` was `5b6fbc02365bc3abbc6b3352407a06c266201501-srcbf57eb131e6a6fb029520bd693f1207863525721b9cb3ed4ba8a6bbe7b9855a5` (baseline commit plus the documented SHA-256 command over the two experiment-module checksums).

| Seed | Fixed-weight readout | Online plasticity |
|---:|---:|---:|
| 2026 | 0.109 | 0.836 |
| 2027 | 0.141 | 0.852 |
| 2028 | 0.094 | 0.852 |
| 2029 | 0.109 | 0.953 |
| 2030 | 0.156 | 0.922 |
| Mean ± sample SD | 0.122 ± 0.026 | 0.883 ± 0.052 |

Paired online-minus-fixed accuracy gains by seed were 0.727, 0.711, 0.758, 0.844, and 0.766 (mean 0.761, sample SD 0.051). A descriptive 95% Student-t interval across only five seed-level differences is 0.697–0.825; this interval does not address task-family generalization or seed-selection uncertainty.

The chance baseline is 0.125 and the explicit-memory oracle is 1.000. At seed 2026 the online model achieved 0.684–1.000 across delay buckets; the fixed-weight model achieved 0.053–0.211. The learned event controller's mean gate on one held-out sequence was 0.99998 for writes and 0.000062 for distractors. In a fixed-seed causal probe with the same query key and same initial trained parameters, history `key 0 → value 1` produced probability 0.532 for value 1, while history `key 0 → value 2` produced probability 0.833 for value 2. The code has no dropout or sampling in inference; these differences arose from the different event-updated fast weights, not runtime randomness. Unit tests additionally hold fast/slow weights fixed while changing recurrent state and verify that the neural controller changes learning rate, magnitude, gate, and update scope without changing the fixed-weight readout.

These results support only narrow episodic association under this synthetic generator. They do not establish general reasoning, persistent personality, subjective emotion, broad generalization, or autonomous cognition. Model capacity is reported in run output (3,891 parameters) and held constant in fixed-vs-online comparisons.

## M4 continual-learning experiment

Command (run for seeds 2026–2030):

```bash
LYACORE_REVISION="$(git rev-parse HEAD)-src$(sha256sum src/lyacore/neural/plasticity.py src/lyacore/neural/continual.py | sha256sum | cut -d' ' -f1)" PYTHONPATH=src .venv/bin/python -m lyacore.neural.continual --train-count 512 --test-count 256 --epochs 8 --seed 2026
```

Two contextual synthetic classification tasks were learned sequentially. Each seed uses disjoint generated train/test offsets. Conditions were naive sequential fine-tuning, 128-entry reservoir replay, diagonal-Fisher EWC (`lambda=10`), and replay+EWC. Reproduced runs used Python 3.11.15, PyTorch 2.14.1+cpu, CPU, and the same revision identifier recorded above. Reported values aggregate five seeds as mean ± sample SD:

| Method | Task A after Task B | Task B | Forgetting on A |
|---|---:|---:|---:|
| Naive sequential | 0.529 ± 0.031 | 0.983 ± 0.016 | 0.448 ± 0.024 |
| Replay | 0.967 ± 0.024 | 0.969 ± 0.012 | 0.009 ± 0.021 |
| EWC | 0.519 ± 0.031 | 0.972 ± 0.014 | 0.458 ± 0.027 |
| Replay + EWC | 0.945 ± 0.030 | 0.950 ± 0.035 | 0.031 ± 0.026 |

Paired reduction in forgetting (naive minus replay) was 0.438 on average (sample SD 0.018; descriptive 95% Student-t interval 0.415–0.461 across five seeds). Treat this as task- and generator-specific pilot evidence, not a population-level guarantee.

Replay materially reduced forgetting in this task. EWC alone did not at the tested coefficient; lambda 100 improved A retention only modestly in the seed-2026 sweep, while lambda 1000 produced a non-finite loss and was rejected. Replay+EWC did not outperform replay alone on these five runs. These negative findings remain in the report; no method is claimed universally superior.

`run_continual_experiment(..., journal=journal)` writes all generated train and test `LearningEvent` samples to `EventJournal` only when the caller passes a journal created with `retain_raw=True`; the default is no raw retention. Files use mode 0600 and support streaming export/deletion; `read_all()` remains a convenience that materializes the entire log. The journal has no disk quota or automatic expiry, so an operator must monitor storage and choose retention. This records the current structured sample schema, not every optimizer update or a general audit trail; the caller remains responsible for consent, retention duration, and deletion of exported copies. `ReplayBuffer` is separately bounded. Checkpoints use canonical JSON, a 64 MiB read/write file cap, model-dimension ceilings, SHA-256 corruption detection, fsync + atomic replacement, model weights, replay entries/RNG, metadata, and CPU Torch RNG state—no pickle. SHA-256 is for accidental corruption detection only, not authenticity. This file-size cap is enforced before writing and before loading, but save currently materializes JSON values before it can measure the final encoded size; it is not a peak-memory cap. A test starts a separate Python process and reloads the model and replay state. Optimizer-state/task-cursor continuation and schema migration across future model versions remain unimplemented; restart recovery currently means restoring the saved model/replay state, not resuming an interrupted training loop.

## M5/M6 protocol and bounded runtime checks

M5 tests the v1 event envelope for strict fields, untrusted deserialization/construction, bounded JSON node/depth/size checks, and immutable proposals. A separate runtime-owned `ApprovalAuthority` issues bounded, one-use tokens bound to a proposal digest; pending approvals are lock-protected and capped, and the policy gate caps argument bytes. Possession of the authority object is itself trusted capability, with no user identity/authentication layer. Keep it unavailable to Core/Gateway callers. This is an in-process API prototype, not an authenticated security boundary, deployed Gateway, or tool executor. M6 accepts only pre-materialized list/tuple input and runs a pure handler in a Linux `fork` worker; `/proc/self/statm` and `resource` rlimits are required, so non-Linux/procfs environments are rejected. The parent can cancel/terminate the worker on a wall-clock deadline, including during event preflight, and the child applies OS address-space and CPU rlimits (not an RSS guarantee). Event count, event bytes, per-result complexity/bytes, worker memory allowance, and maximum time have hard ceilings. Worker progress is maintained as a small shared counter and read after termination, so `processed` includes each event whose result completed validation before failure, deadline, or cancellation. Partial outputs are not returned when a batch stops early. The handler must not perform side effects or spawn subprocesses; the worker is not a sandbox for untrusted native code, and external effects are not rolled back on termination. There is no background/autonomous loop or network access. Topology experiments remain deferred until broader continual-learning evidence and rollback migration tests exist.

## GPU compatibility status

CPU execution is verified using Python 3.11.15 and PyTorch 2.14.1+cpu. The current host has no `nvidia-smi`, no visible NVIDIA device, and no CUDA-enabled Torch build; the GTX 1070 Ti cannot be tested here. A CUDA 12.6 build was documented as a Pascal-compatible candidate for the pinned PyTorch line, but it is not a verified project result. Do not claim GPU compatibility until an actual GTX 1070 Ti run completes.

## Reproducibility and claim limits

All run artifacts should record code revision/dirty state, task generator, configuration, split ranges, seed, device, dependencies, metrics, and checkpoint digest. Train/test task seeds are disjoint per run; held-out-symbol and broader held-out-task generalization remain future work. Report per-seed and delay-bucket metrics; do not infer personality, emotion, consciousness, general reasoning, or human-equivalent cognition from these scores.

## References

- Miconi, T., Stanley, K. O., & Clune, J. (2018). Differentiable plasticity: training plastic neural networks with backpropagation. ICML/PMLR 80. https://proceedings.mlr.press/v80/miconi18a.html
- Kirkpatrick, J. et al. (2017). Overcoming catastrophic forgetting in neural networks. PNAS 114(13). https://arxiv.org/abs/1612.00796
- Rolnick, D. et al. (2019). Experience replay for continual learning. NeurIPS. https://arxiv.org/abs/1811.11682
- PyTorch previous versions and CUDA wheel matrix: https://pytorch.org/get-started/previous-versions/
- NVIDIA CUDA GPU compute-capability table: https://developer.nvidia.com/cuda-gpus
