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

### M3 label-free event-modulation control and held-out delay context

To test whether the update controller depends on the synthetic write/distractor label, a second controller is initialized from the same seed and trained with (1) event-type input replaced by a constant zero in both recurrent and controller inputs, and (2) event-gate label loss set to zero. The model also has a three-component, event-updated modulation state. Its learned recurrent update receives normalized target surprisal, predictive entropy, and absolute prediction error; the state and a trainable three-value slow trait bias feed the update controller. These are task-derived computational signals, not ground-truth affect labels. The only meta-training objective is final query cross-entropy; event contents remain available as observations. This is end-task-supervised meta-learning, not a claim of pure self-supervision or intrinsic motivation. The labelled controller above is retained as an upper comparison. All variants use the same model capacity and training episodes.

Reproduce each run using the M3 command above with `--seed 2026` through `--seed 2030`. Configuration: 128 training episodes, 128 in-distribution test episodes, 128 held-out-context episodes, vocabulary 8, 4 associations, hidden size 16, 12 epochs. Training delays are 0–6; held-out-context delays are 7–13. For each model seed, the generator reserves a stride of 384 episode seeds: 128 train, 128 in-distribution test, then 128 held-out-context; adjacent model seeds use non-overlapping blocks. The five held-out intervals are 778240–778367, 778624–778751, 779008–779135, 779392–779519, and 779776–779903. The test block is independent of both training and held-out-context episodes.

| Condition | Accuracy by model seed 2026–2030 | Mean ± sample SD |
|---|---|---:|
| Label-supervised online controller, in-distribution | 0.906, 0.930, 0.953, 0.930, 0.953 | 0.934 ± 0.020 |
| Label-free online controller, in-distribution | 0.617, 0.727, 0.781, 0.742, 0.586 | 0.691 ± 0.084 |
| Label-free controller, held-out delays 7–13, fixed readout/no updates | 0.156, 0.102, 0.133, 0.125, 0.070 | 0.117 ± 0.033 |
| Label-free controller, held-out delays 7–13, online updates | 0.422, 0.375, 0.422, 0.383, 0.383 | 0.397 ± 0.023 |

On these five seeds, label-free online updates exceed the same model's held-out fixed-readout baseline by 0.280 accuracy points on average (paired sample SD 0.022). This supports task-specific event-level plasticity without an event-type label and transfer to longer delays in this generator only. The report revision was `96535d73038f38c92c4dd45f3ba83f2ac90b661d-dirty-srce354723639fcd6a1716e958490eff730e8e2f43ea0989f376a4c61cdcc9a0da5` (checkpoint source plus working-tree source digest); the working tree was dirty. The held-out score is still far below the explicit-memory oracle, uses the same symbols and association task, and does not establish transfer to held-out symbols or task families. Five seeds are exploratory and do not support broad generalization claims. The learned modulation state is an operationalized task-signal mechanism, but no intrinsic reward/curiosity policy or independent behavioral validation of affect/motivation/personality has been established; consequently M3's affect/motivation gate remains open.

### M3 modulation-state ablation and update-cost regularization follow-up

Root-cause probe: after label-free meta-training, the event gate, learning-rate factor, and update-magnitude factor saturated near their maxima (seed 2026 representative values: gate 0.999994, rate 0.499994 of max 0.5, magnitude 1.999982 of max 2). A same-checkpoint, same-held-out-event post-hoc ablation that disconnected the modulation state changed held-out accuracy by 0 and NLL by only about 0.000003. Source inspection identified a 16-dimensional recurrent-state bypass into the controller, allowing it to ignore the proposed three-dimensional dynamic state. The controller input was narrowed so recurrent history now reaches it through the learned modulation state; an RED/GREEN test verifies that disconnecting this state removes hidden-state influence on update gating.

The task-loss-only gate still saturated in the pilot. A bounded update-energy penalty was added to the meta-objective (`plasticity_cost_weight` times mean event-update norm). A coefficient of `0.5` was selected from an explicitly exploratory sweep on model seed 2026; that seed is not part of the follow-up replication below. This selection is not a preregistered or confirmatory result. Run the five follow-up replications with the M3 command and seeds 2031–2035; the default reports the unregularized label-free baseline, the 0.5-cost condition, a fixed-readout baseline, and a same-checkpoint modulation-state ablation. Source identifier for these runs: `96535d73038f38c92c4dd45f3ba83f2ac90b661d-dirty-srca6bb08de435c8916ee57929a62686494db5587c4653a0735543a1f99d293c9f7` (working tree was dirty).

| Condition | Accuracy by seed 2031–2035 | Mean ± sample SD |
|---|---|---:|
| Label-free, no update-cost penalty | 0.383, 0.375, 0.336, 0.352, 0.453 | 0.380 ± 0.045 |
| Update-cost regularized, modulation enabled | 0.867, 0.852, 0.406, 0.852, 0.445 | 0.684 ± 0.237 |
| Same regularized checkpoint, modulation disconnected | 0.438, 0.391, 0.273, 0.336, 0.453 | 0.378 ± 0.074 |
| Same regularized checkpoint, no event updates | 0.164, 0.172, 0.141, 0.094, 0.109 | 0.136 ± 0.034 |

Regularization improved held-out accuracy by a paired mean of 0.305 (sample SD 0.251) over the unregularized label-free controller, but one seed was nearly neutral and another remained much weaker than the other three. The modulation-enabled model beat its same-checkpoint ablation on four of five seeds; one seed was slightly worse. Mean held-out NLL was 1.238 ± 0.500 with modulation and 1.843 ± 0.205 when disconnected, with similarly heterogeneous per-seed effects. These five seeds do not establish a stable improvement or a validated affect/motivation construct. The update-cost penalty addresses gate saturation but introduces a tunable coefficient; broader independent replication and an explicit curiosity/intrinsic-reward task are still required. Therefore this follow-up does **not** pass the M3 affect/motivation gate.

### Historical M3 delayed-association modulation gate (not affect/motivation validation)

This earlier experiment predates the later affect/motivation module. Its computational-only proxy was a three-dimensional recurrent modulation state updated from normalized target surprisal, predictive entropy, and absolute prediction error; a trainable slow trait-bias vector initialized/conditioned it. The internal learning-progress reward was the reduction in normalized target surprisal immediately after an event's fast-weight update; it was a task-internal predictive objective, not an emotion label. Update-energy regularization penalized mean update norm. No event-type labels, external personality evaluator, fixed scenario-to-emotion rules, or real-world user data were used in that condition. This narrowly operationalized task-value/learning-priority for one synthetic delayed-association task; it did not validate subjective affect or human personality.

The historical, predeclared narrow modulation gate was: use 10 fresh model seeds 2060–2069 and disjoint per-seed train / in-distribution test / held-out-delay test blocks (128 each; stride 384); same architecture/configuration (vocabulary 8, four associations, training delay 0–6, held-out delay 7–13, hidden 16, 12 epochs), no event labels, update-cost weight 0.5, learning-progress reward weight 0.1. Compare modulation-enabled online updates with (a) the same trained checkpoint and same held-out episodes but modulation disconnected, and (b) the same checkpoint with no event updates. The narrow gate passes only if: (1) modulation-enabled held-out accuracy exceeds the state-disconnected ablation in at least 8/10 seeds and the paired mean gain is at least 0.10; (2) it exceeds the no-update fixed readout in at least 8/10 seeds and the paired mean gain is at least 0.20; and (3) mean held-out NLL is lower than the state-disconnected ablation. Report all seed-level values, sample SD, paired effects, and exact source/dependency/device metadata. If any condition fails, the narrow result remains open; do not retune on these seeds or relabel the failure. These are task-level engineering research gates, not clinical or psychological validation.

The independent block uses the same regularized `meta_train`/`evaluate` path and episode generator as `run_experiment`, executed once per seed to avoid spending compute on the unregularized and label-supervised branches that are not part of this preregistered comparison. It uses exact separate train/test/held-out episode-seed intervals; no interval is reused across adjacent seeds. The concrete invocation parameters are `train_count=test_count=128`, `vocab_size=8`, `num_pairs=4`, `max_delay=6`, `hidden_size=16`, `epochs=12`, `plasticity_cost_weight=0.5`, `intrinsic_reward_weight=0.1`; set `torch.manual_seed(seed)`, use `train_start=seed*384`, test/held-out starts `+128`/`+256`, and evaluate full, fixed, and same-checkpoint state-off conditions on the held-out set. Any threshold or model change after observing these results requires a new independent seed block.

Independent confirmation seeds 2060–2069 (all 128 held-out episodes per seed):

| Seed | Modulation online acc | Modulation NLL | Fixed acc | State-off acc | State-off NLL |
|---:|---:|---:|---:|---:|---:|
| 2060 | 0.656250 | 1.207566 | 0.101562 | 0.460938 | 1.826767 |
| 2061 | 0.843750 | 0.777187 | 0.125000 | 0.453125 | 1.694317 |
| 2062 | 0.507812 | 1.456988 | 0.148438 | 0.406250 | 1.666834 |
| 2063 | 0.664062 | 1.250213 | 0.093750 | 0.265625 | 2.127214 |
| 2064 | 0.875000 | 0.716304 | 0.125000 | 0.390625 | 1.706121 |
| 2065 | 0.835938 | 0.795818 | 0.125000 | 0.453125 | 1.658540 |
| 2066 | 0.390625 | 1.753631 | 0.109375 | 0.375000 | 1.754983 |
| 2067 | 0.421875 | 1.679887 | 0.109375 | 0.445312 | 1.662653 |
| 2068 | 0.812500 | 0.871591 | 0.125000 | 0.437500 | 1.727825 |
| 2069 | 0.554688 | 1.463352 | 0.109375 | 0.406250 | 1.827772 |

Across seeds, modulation online accuracy was `0.656250 ± 0.181845` (mean ± sample SD), same-checkpoint state-off accuracy `0.409375 ± 0.058487`, and fixed readout `0.117188 ± 0.015625`. Paired modulation-minus-state-off accuracy gain was `0.246875 ± 0.181030`, positive on 9/10 seeds; paired gain over fixed readout was `0.539062 ± 0.179026`, positive on 10/10. Mean NLL was `1.197254 ± 0.388537` with modulation and `1.765303 ± 0.141556` state-off; paired state-off-minus-modulation NLL was `0.568049 ± 0.394570`, positive on 9/10. All three predeclared operational gates pass. This is evidence for a causal contribution of the learned dynamic modulation pathway to this held-out-delay synthetic task under this configuration, not evidence for human affect, personality, intrinsic curiosity in general, or broad cognition. The seeds are independent episode blocks, but the coefficient was selected using earlier exploratory seed 2026; these results confirm the predeclared effect thresholds, not a preregistered study.

Run provenance: checkpoint base `96535d73038f38c92c4dd45f3ba83f2ac90b661d`; dirty source identifier `96535d73038f38c92c4dd45f3ba83f2ac90b661d-dirty-srcacd6d8dd5f4c928cf647fbb7f33725578a68a2ae15c0ebd175e15d8e5231ef74`; Python `3.11.15`, PyTorch `2.14.1+cpu`, CPU. `torch.cuda.is_available()` was false, CUDA build version is `None`, device count 0, and `nvidia-smi` is not installed; GTX 1070 Ti compatibility is not verified.

## M3 affect/motivation module audit and policy-shift diagnostic (gate open)

The current Core prototype contains trainable computational proxies, not validated psychological constructs:

- Affect: a 2-unit GRU state estimates valence from detached per-event learning-progress proxy and arousal from detached normalized predictive entropy. Its parameters are trained by an explicit proxy-regression loss; these targets are generated by the synthetic prediction task and do not establish subjective affect.
- Motivation: a 3-unit GRU receives recurrent cognition, affect, surprisal/uncertainty, learning progress, and the trainable trait vector. A trainable reward head predicts learning progress. In the corrected v2 architecture, a learned 3-logit gate contribution modulates Core's three cognitive-module weights; there is no independent action-class output from the motivation network. This is an internal prediction/learning-priority objective, not a demonstrated general curiosity mechanism.
- Personality: a trainable 3-value parameter vector conditions affect/motivation/update-control pathways and the learned cognitive-module gate. The gate combines slow association prior, event-local episodic fast memory, and recurrent cognition; Core's `decide` method is the sole final decision path.
- Online learning boundary: each observed event differentiably updates episode-local fast weights using the neural controller (`fast ← fast + gate × rate × magnitude × scope × keyᵀ × prediction_error`). Recurrent affect/motivation/hidden states update within the episode. Slow `nn.Parameter`s, including personality and network weights, are changed by the across-episode Adam meta-training loop—not by an optimizer step during evaluation. Therefore online adaptation is verified at the event-local fast-weight/state level; persistent online slow-weight learning is not implemented.
- Matched same-checkpoint ablations cover affect, motivation, personality, cross-module coupling, episodic fast memory, and fixed weights. Probability contrasts, paired accuracy/NLL, event update traces, parameter-group L2 deltas, fast/hidden reset probes, and fixed-weight/state RNG probes are recorded.

Important validity finding: the present `latest_write_association` benchmark changes the target policy while omitting any observable task-context marker. This makes the policy ambiguous, not a valid held-out task-family test. A deterministic cross-generator overlap probe found the same observed episode at training seed 3220 and held-out seed 0—pairs `((3, 0), (1, 1))`, distractor `((1, 3),)`, query key `1`—with the ignore-distractor target `1` but latest-write target `3`. Thus the same input can have contradictory labels. The 20-seed run over 2060–2079 is retained as a policy-shift diagnostic only; even a high or low score cannot establish novel-task generalization. No acceptance gate is to be weakened or retroactively tuned. A valid follow-up must provide an observable task cue or a feedback/demonstration protocol that makes the rule inferable, and must freeze the new benchmark and metric before confirmatory seeds.

Root-cause correction: the v1 `motivation_action_head` produced direct class logits that were added outside the Core's cognitive-module gate. A controlled 3-seed diagnostic on the same checkpoints zeroed only that output layer while leaving motivational state and gate inputs intact; in-family accuracy rose from `0.477/0.594/0.648` to `0.867/0.914/0.945`. Full motivation ablation was similar (`0.859/0.906/0.875`). This isolates the direct action head—not the learned motivational state—as the dominant source of harm in this pilot. The model was changed so motivation contributes learned module-selection logits to the Core gate, and the final action distribution is formed only from Core's weighted cognitive logits. A separate 3-seed v2 pilot showed full-minus-motivation-off in-family accuracy `+0.063/+0.070/+0.047`; on the ambiguous policy-shift episodes the effects were negative. These small, previously inspected seeds are exploratory only and are excluded from confirmation.

### Frozen v2 motivation confirmation protocol (before new seeds)

Use fresh model seeds `2200–2219`, each with 128 train, 128 in-family test, and 128 ambiguous policy-shift diagnostic episodes; vocabulary 8, four associations, hidden size 16, 12 epochs, learning rate 0.01, update-energy coefficient 0.5, intrinsic reward weight 0.1, no event-type input or event-type loss. The primary endpoint is paired in-family online accuracy difference `full − motivation_off` on the same held-out episodes and trained checkpoint. The operational-function gate is: mean paired difference > 0, percentile bootstrap 95% CI lower bound > 0, and at least 16/20 seeds positive. Report NLL, all other ablations, parameter deltas, event update traces, and fast/hidden/RNG controls as secondary outcomes without tuning or changing the gate. Seeds, episode generation, configuration, and source SHA-256 are recorded before and during the run. Passing this gate would support only the defined synthetic in-family motivational module's contribution; it does not close M3's separate unseen-task-family generalization gate. The policy-shift set remains diagnostic only because its labels are ambiguous.

Frozen launch provenance for this confirmation: executable model source `src/lyacore/neural/plasticity.py` SHA-256 `9ce97d417034bef1d55051c0c04467e41319a080f9f3e77ca147a0b54712cddb`; runner `scripts/run_m3_v2_motivation_confirm.py` SHA-256 `5c6672977bd8b2468747cfcb076f792e745f2a9271d43f949bf669f0479e0254`. The runner copy used for launch has the same SHA-256. It runs CPU with one Torch thread, records each completed seed as a flushed JSONL line under the Hermes scratch directory, and writes the aggregate to `docs/results/m3_task_family_2200_2219_v2.json` only after all 20 seeds complete. Launch command: `PYTHONPATH=src .venv/bin/python /root/.hermes/cache/scratch/run_m3_v2_motivation_confirm.py`. This is a v2 in-family confirmation plus an explicitly ambiguous policy-shift diagnostic, not a valid unseen-task-family benchmark.

Current status: affect/motivation/personality have trainable parameters and online state/fast-weight paths; tests verify their code paths and Core's single final decision aggregation. The frozen 20-seed v2 in-family motivation gate has passed (full−motivation_off +0.05625, bootstrap 95% CI [+0.03516, +0.07695], 17/20 seeds positive). Affect and personality have measurable but limited secondary effects; their in-family accuracy benefits are not established. A valid unseen-task-family benchmark is still required before M3 can be accepted. No human affect/personality, consciousness, or general-cognition claim is supported.

### Feedback-based task-rule transfer interface and exploratory pilot

The method review found that the previous `AssociationEpisode` interface could not fairly test a new task rule: it had neither a task descriptor nor a feedback event, and the latest-write diagnostic could give contradictory labels for the same observable input. The Core now has a distinct trainable `feedback_cell` and task-local `task_state`. A demonstration is processed through the ordinary Core event path; its query key, predicted distribution, and revealed correct answer are then delivered as a typed feedback vector to the learned recurrent feedback cell. The resulting task state conditions the existing Core cognitive-module gate; Core still performs the sole final action aggregation. This task state is separate from the episode-local recurrent hidden state and event-local fast weights. `meta_train_feedback_tasks` trains the feedback pathway across tasks; evaluation feedback updates task state but does not run an optimizer step on slow parameters.

The exploratory transfer benchmark trains only on `first_write` and `max_value` task rules and evaluates a held-out `latest_write` rule. The rule name is not passed to the model. Every latest-write episode contains a query-key overwrite, so its target differs from first-write; the support demonstrations expose only observed episodes and revealed answers. Training and evaluation episodes use disjoint seeds. The generator also rejects any repeated observable signature `(initial writes, distractor writes, query key)` across every training task, held-out support example, and held-out query, eliminating both exact train/test duplicates and cross-rule contradictory labels; a bounded deterministic retry range is allocated per episode. Evaluation answers are used only for scoring. The run artifact stores the exact generated dataset manifest after scoring plus a canonical observable-signature digest. Tests verify deterministic target generation, collision rejection, seed checks, no evaluation-label leakage, trainable feedback parameters, task-state influence through Core, and paired ablation execution.

The pre-de-duplication exploratory pilot (`..._v2.json`, seeds 3500–3502; 10 training tasks, 4 support demonstrations, 4 training queries per task, 5 epochs, 32 held-out queries) is retained for history but is superseded because it did not enforce global observable-signature uniqueness. The corrected generator pilot reuses those exploratory seed labels only for diagnostic feasibility, not confirmation: `docs/results/m3_feedback_transfer_pilot_3500_3502_v3.json`. It yields full accuracies `0.15625, 0.06250, 0.12500`, feedback-off accuracies exactly the same, and zero paired accuracy differences for all three seeds; mean full accuracy is `0.11458` (below the `0.125` chance baseline). NLL and weight/state traces are recorded, but these three seeds are non-confirmatory and excluded from the frozen gate. This is negative feasibility evidence, not a reason to change the 20-seed threshold.

#### Frozen feedback-transfer confirmation protocol (before seeds 3600–3619)

- Fresh model seeds: 3600–3619. Training task families: first-write and max-value only; held-out family: latest-write. Use 40 meta-training tasks, 4 labeled demonstrations and 4 query episodes per training task, 10 epochs, vocabulary 8, 4 pairs, hidden size 16, learning rate 0.01, and 128 held-out evaluation queries per seed. One CPU Torch thread; no GPU claim.
- Held-out support and evaluation episode seeds are disjoint from all meta-training episodes and from each other. Model seed `s` uses base `s × 1,000,000 + 10,000`; training-task seed slots are separated by 10,000 and reserve at most 1,024 candidate values each, while the held-out slot begins at base + 500,000 and reserves at most 16,896. Thus adjacent model-seed blocks cannot overlap. Within a model seed, reject exact duplicate observable signatures across all families/splits (max 128 deterministic candidates per episode). Require at least one query-key overwrite in every held-out episode and assert latest-write target differs from first-write target. Evaluate no task-name/context field; only observed episode streams and revealed support answers reach Core.
- Paired conditions use the same trained checkpoint, support demonstrations, and held-out queries: full; feedback-off; affect-off; motivation-off; personality-off; coupling-off; episodic-memory-off; plus feedback-enabled fixed event weights. Include uniform-random chance and exact latest-write oracle baselines. Record exact generated datasets (targets are post-run provenance, not model inputs), per-episode predictions/accuracy/NLL, paired contrasts, per-condition task-state/fast/hidden norms, per-epoch parameter-group norms and before/after/delta values, unique-signature digest, and source/protocol/runner hashes.
- Generalization gate: full mean held-out accuracy must exceed 1/8 with seed-bootstrap 95% CI lower bound above 1/8; full-minus-feedback-off accuracy must have mean >0, seed-bootstrap 95% CI lower bound >0, and at least 16/20 positive seeds. Online-learning gate: full-minus-feedback-enabled-fixed-weights accuracy must meet the same paired criteria. These gates are necessary, not sufficient for overall M3.
- Module-benefit gate for affect, motivation, and personality on this held-out family: each full-minus-module-off accuracy difference must have mean >0, seed-bootstrap 95% CI lower bound >0, and at least 16/20 positive seeds. If any gate fails, report the negative/uncertain result and keep M3 open; do not tune thresholds on these seeds.
- The 3500–3502 pilot is excluded. The prior 2200–2219 in-family motivation confirmation remains a separate result. Passing the new benchmark does not validate human psychological constructs or close any M4–M6 security/recovery limitation.

#### Frozen feedback-transfer confirmation result (seeds 3600–3619; M3 still open)

The frozen CPU confirmation completed all 20 fresh model seeds and 2,560 held-out latest-write queries. Runtime: Python 3.11.15, PyTorch 2.14.1+cpu, CPU, one Torch thread; CUDA unavailable. Every run used 40 first-write/max-value meta-training tasks, four labeled demonstrations plus four query episodes per training task, 10 Adam epochs at 0.01, vocabulary 8, four key-value pairs, hidden size 16, four latest-write support demonstrations, and 128 held-out latest-write queries. The exact seed-by-seed datasets, predictions, NLL, per-condition deltas, parameter-group norm histories, and state norms are preserved in `docs/results/m3_feedback_transfer_confirm_3600_3619_v1.json` (11,869,245 bytes; SHA-256 `7d6a841a3f05acb42a052d035df6a6fbd53cb08709c74311b1fd691e4429bdf0`). Protocol SHA-256 `3ad71b31a0785d92048fc6b253c63ba9f28a2f835d648b9b98c738ed31219906`; source SHA-256s: `plasticity.py` `2d331575e743277fdb170246c769a33ce0dd59d36ef23ecc36c830b6221e5034`, `feedback_transfer.py` `58a923c0517b954145dde405aca27b7e54bf01ec5d0c1c6d9b593f2269086b37`, runner `run_m3_feedback_transfer_confirm.py` `a9487d9d779fc4830034cea9562abab9f05f6c5da12a4fc8a36faba4ee1b14cd`. Artifact checks independently confirmed exact seeds, all 20 run records, disjoint per-run training/evaluation seeds, 9,040 globally unique observable episodes, and all 2,560 held-out targets differing from their initial query-key write.

| Condition | Held-out accuracy, mean ± sample SD | NLL, mean ± sample SD |
|---|---:|---:|
| Full | 0.631641 ± 0.050266 | 1.393386 ± 0.193710 |
| Feedback off | 0.432422 ± 0.219867 | 2.095340 ± 1.405995 |
| Feedback enabled, event fast-weight updates off | 0.115625 ± 0.036521 | 2.134198 ± 0.168451 |
| Affect off | 0.627734 ± 0.055026 | 1.405095 ± 0.229233 |
| Motivation off | 0.632031 ± 0.046731 | 1.372807 ± 0.129403 |
| Personality off | 0.627344 ± 0.061573 | 1.406093 ± 0.234870 |
| Cross-module coupling off | 0.147266 ± 0.085966 | 2.386781 ± 0.274704 |
| Episodic fast memory off | 0.115625 ± 0.036521 | 5.137508 ± 1.682160 |

The frozen held-out generalization criterion passed: full mean accuracy was `0.631641`; per-seed bootstrap 95% CI `[0.608984, 0.651953]`. Relative to uniform chance `1/8`, the mean advantage was `+0.506641`, 95% CI `[+0.483203, +0.526563]`. The feedback contribution gate passed: full-minus-feedback-off accuracy `+0.199219`, 95% CI `[+0.106641, +0.299609]`, positive on 17/20 seeds (paired NLL improvement `+0.701954`, 20/20 positive). The online fast-weight gate also passed: full-minus-fixed-event-weights `+0.516016`, 95% CI `[+0.490234, +0.538281]`, positive on 20/20 (paired NLL improvement `+0.740813`, 20/20 positive). These results support feedback-conditioned Core adaptation and event-level online fast-weight learning on this synthetic held-out rule, not zero-shot transfer or broad task generalization.

The required module-benefit gates did not pass. Affect-off contrast was `+0.003906`, CI `[+0.000391, +0.008594]`, but positive on only 4/20 seeds; motivation-off was `−0.000391`, CI `[−0.002734, +0.002344]`, positive on 2/20; personality-off was `+0.004297`, CI `[0, +0.012500]`, positive on 2/20. NLL contrasts are secondary and do not override the predeclared accuracy/16-of-20 criteria. Thus these modules have trainable parameters and measurable small probability/NLL effects in some conditions, but this benchmark does not establish the required stable accuracy contribution of affect, motivation, or personality. M3 remains open; no thresholds were changed after the results.

Across the 20 runs every tracked slow parameter group had a nonzero meta-training L2 change. Mean before → after (mean L2 delta ± sample SD): affect network `5.430816 → 6.133817` (`0.703001 ± 0.345544`); motivation network `6.148904 → 6.732745` (`0.583841 ± 0.352064`); personality `0 → 0.376575` (`0.376575 ± 0.137182`); cognitive gate `2.545416 → 5.873527` (`3.328112 ± 0.603298`); recurrent cognition `6.146614 → 10.042178` (`3.895564 ± 1.754855`); update controller `5.394791 → 16.221594` (`10.826803 ± 1.460654`); slow association `0 → 6.698722` (`6.698722 ± 0.726727`); plasticity scale `4 → 10.342365` (`6.342365 ± 0.404730`); task-feedback network `6.491375 → 11.381030` (`4.889655 ± 1.265252`). These are parameter-group norms across meta-training, not evaluation-time slow-weight updates. Evaluation-time task-local feedback state and event-local fast weights are separately traced; full-condition mean L2 norms across held-out queries were task state `2.590492`, fast weights `2.011974`, and recurrent hidden state `3.163848`. The fixed-weight comparison holds learned slow parameters and task feedback path constant while disabling event fast-weight updates. Same-seed regression tests confirm deterministic replay; no evaluation dropout or random sampling is used. Prior v2 intervention probes are separately reported above and should not be conflated with these new state norms.

Gate interpretation: held-out score and the feedback/online-plasticity contrasts satisfy their frozen synthetic-task criteria; affect/motivation/personality contribution gates fail; overall M3 acceptance therefore fails/remains open. M4 has synthetic replay/EWC evidence only; M5 is a protocol/policy contract, not deployed authentication or tool execution; M6 is a bounded Linux fork runner, not a sandbox or network/filesystem isolation boundary. No production safety, GTX 1070 Ti, human psychological construct, consciousness, or general cognitive capability claim is supported.

#### Checkpoint-replay provenance limitation

The post-confirmation replay artifact `docs/results/m3_feedback_transfer_weight_replay_3600_3619_v1.json` completed 20 deterministic recomputations and its runner matched the recorded episode seeds, dataset manifests, conditions/predictions, and paired deltas. It is not evidence of byte-identical original checkpoints: the original confirmation artifact contains no initial/trained state-dict hashes or tensors, and the replay's `feedback_transfer.py` SHA-256 (`9cd9e9dee19f72adfd83499eb2cd2891517e4e55de1287b53b11f21f23c45a27`) differs from the confirmation's recorded SHA-256 (`58a923c0517b954145dde405aca27b7e54bf01ec5d0c1c6d9b593f2269086b37`). `plasticity.py` matches. Therefore the replay's newly recorded checkpoint hashes describe the replayed current implementation only; they cannot establish original-run weight identity or exact original parameter evolution. The corrected replay driver now rejects shared-source mismatches before starting any recomputation and reports checkpoint-hash verification as unavailable when the reference artifact lacks those hashes. No source-identical replay has been run; M3 gate values above remain those of the original confirmation artifact.

### 20-seed CPU policy-shift diagnostic (2060–2079; v1 direct-action-head architecture, not a generalization result)

The resumable CPU run completed all 20 seeds, with 128 train, 128 in-family test, and 128 policy-shift episodes per seed; vocabulary 8; four associations; hidden size 16; 12 epochs; learning rate 0.01; update-energy coefficient 0.5; intrinsic reward weight 0.1; affect and reward-prediction loss weights 0.1. Train/in-family/held-out episode blocks use a stride of 384 and are disjoint by generated seed. The complete per-seed episodes’ metrics, delay buckets, update traces, parameter deltas, and paired contrasts are in `docs/results/m3_task_family_2060_2079_v1_direct_action_head.json`. All aggregate values below are mean ± sample SD; bootstrap intervals resample the 20 seeds (10,000 draws).

- In-family online accuracy: `0.576953 ± 0.089840`. Under the ambiguous latest-write policy shift, full-model accuracy was `0.359375 ± 0.084865` (chance `0.125`; 19/20 seeds above chance); fixed-weight readout was `0.152734 ± 0.043274`. Full minus fixed accuracy was `+0.206641`, 95% bootstrap CI `[+0.170313, +0.239453]`, positive on 19/20 seeds. These are descriptive results on the policy-shift distribution only, not held-out-task-family evidence.
- Affect ablation: `affect_off` accuracy `0.389453 ± 0.076053`; full-minus-ablation `−0.030078`, CI `[−0.066406, +0.001953]`; probability L1 `0.216505`, CI `[0.174517, 0.261918]`. Affect changes outputs, but no accuracy/NLL benefit is established here.
- Motivation ablation: `motivation_off` accuracy `0.653516 ± 0.105770`; full-minus-ablation `−0.294141`, CI `[−0.324609, −0.263672]`, with the ablation better in all 20 seeds. The matched output probability L1 was `0.777159 ± 0.051243`; NLL difference (ablation minus full) was `−0.877135`, CI `[−0.975742, −0.781123]`. The motivation pathway is decisively behaviorally active and harmful on this policy-shift diagnostic; this is a negative finding requiring root-cause analysis, not evidence it is generally harmful.
- Personality ablation: `personality_off` accuracy `0.356641 ± 0.085253`; full-minus-ablation `+0.002734`, CI `[−0.000391, +0.005859]`. Probability L1 was `0.015121`, CI `[0.007889, 0.024197]`, and mean argmax changes were `1.8/128` episodes. Personality's parameter group changed in all 20 seeds (`delta L2 0.112570 ± 0.115611`), and its removal measurably but weakly changes decision probabilities; no accuracy benefit is established.
- Coupling ablation: probability L1 `0.584732 ± 0.072705`, but full-minus-ablation accuracy `+0.042969`, CI `[−0.010938, +0.087891]`; the pathway changes many choices, while outcome benefit remains uncertain.
- Episodic-memory ablation: full-minus-ablation accuracy `+0.202344`, CI `[+0.166406, +0.233594]`, positive in 19/20 seeds. This is the clearest functional benefit in this diagnostic, alongside online fast-weight adaptation over fixed weights.
- Mean across-seed parameter-group delta L2: slow association `6.824398`; plasticity scale `20.598011`; personality `0.112570`; affect network `5.657443`; motivation network `8.199398`; cognitive gate `7.299459`; recurrent cognition `23.668715`; update controller `18.494596` (each group changed in all 20 seeds). Per-seed values are retained in the JSON artifact.
- Causal probes: fast-weight update L2 `1.352215 ± 0.252738`; resetting fast weights while keeping the final recurrent state changed output probability L1 by `0.569741 ± 0.362046`; resetting generic recurrent hidden state while keeping fast weights changed it by only `0.0000468 ± 0.0001871` in the chosen probe. Fixed weights/states with a changed RNG seed yielded exactly `0.0` probability L1, consistent with a deterministic decision path. This does not show that every hidden or affect/motivation state is irrelevant; it shows the specific generic hidden-state reset probe had negligible final-readout impact.

Interpretation (v1 direct-action-head architecture only): online fast weights and episodic memory helped on this generator; affect did not show benefit, and the then-current motivation pathway was substantially detrimental on this policy-shift condition; personality had a small probability-level effect but no accuracy gain. A later 3-seed root-cause probe isolated the bypassing direct action head as a major source of the v1 harm; v2 removes that head and routes motivation through Core's learned cognitive-module gate. The v1 result must not be generalized to v2. Because the held-out rule is not identifiable from observations and exact contradictory-label overlaps exist, none of these values closes the unseen-task generalization gate. The v1 run's exact dirty-source digest was not captured at launch; the report records its base HEAD and transparently flags this provenance gap.

### 20-seed v2 motivation confirmation (2200–2219; in-family only; M3 still open)

The frozen CPU run completed all 20 fresh model seeds. Each seed used 128 training, 128 in-family test, and 128 latest-write policy-shift diagnostic episodes (vocabulary 8, four associations, hidden size 16, 12 epochs, learning rate 0.01, update-energy coefficient 0.5, intrinsic-reward weight 0.1). Each seed's three contiguous 128-episode blocks are disjoint, and adjacent seeds have non-overlapping blocks; the JSON artifact retains exact ranges. The model code SHA-256 is `9ce97d417034bef1d55051c0c04467e41319a080f9f3e77ca147a0b54712cddb`, runner SHA-256 is `5c6672977bd8b2468747cfcb076f792e745f2a9271d43f949bf669f0479e0254`; Python 3.11.15, PyTorch 2.14.1+cpu, CPU, CUDA unavailable. Result artifact: `docs/results/m3_task_family_2200_2219_v2.json` (497,421 bytes, SHA-256 `136b31765d5b16c338ed338e2d46172dcc7d031d1438d21bd6d662ff5a811e66`). It includes all per-seed scores, ablation contrasts, trained parameter-group L2 evolution, per-event traces, causal probes, split ranges, and source/config metadata.

Predeclared primary endpoint was same-checkpoint, same-episode in-family online accuracy `full − motivation_off`. Gate: positive mean, percentile-bootstrap 95% CI lower bound > 0, and at least 16/20 positive seeds. It passed: mean `+0.056250` (full `0.945703 ± 0.039794`; motivation-off `0.889453 ± 0.025508`), seed-bootstrap 95% CI `[+0.035156, +0.076953]`, positive on 17/20, negative on 2/20, tie on 1/20. This supports a modest synthetic in-family motivational module contribution for v2; it does not establish task-family transfer or human motivation.

| Seed | Full accuracy | Motivation-off accuracy | Paired difference |
|---:|---:|---:|---:|
| 2200 | 1.000000 | 0.929688 | +0.070312 |
| 2201 | 0.992188 | 0.875000 | +0.117188 |
| 2202 | 0.906250 | 0.898438 | +0.007812 |
| 2203 | 0.945312 | 0.882812 | +0.062500 |
| 2204 | 0.984375 | 0.867188 | +0.117188 |
| 2205 | 1.000000 | 0.859375 | +0.140625 |
| 2206 | 0.976562 | 0.898438 | +0.078125 |
| 2207 | 0.929688 | 0.882812 | +0.046875 |
| 2208 | 0.921875 | 0.890625 | +0.031250 |
| 2209 | 0.929688 | 0.898438 | +0.031250 |
| 2210 | 0.867188 | 0.898438 | −0.031250 |
| 2211 | 0.945312 | 0.867188 | +0.078125 |
| 2212 | 1.000000 | 0.929688 | +0.070312 |
| 2213 | 0.929688 | 0.835938 | +0.093750 |
| 2214 | 0.921875 | 0.929688 | −0.007812 |
| 2215 | 0.914062 | 0.882812 | +0.031250 |
| 2216 | 0.929688 | 0.921875 | +0.007812 |
| 2217 | 0.898438 | 0.898438 | +0.000000 |
| 2218 | 0.921875 | 0.859375 | +0.062500 |
| 2219 | 1.000000 | 0.882812 | +0.117188 |

| Matched in-family condition | Accuracy mean ± sample SD | NLL mean | Full-minus-condition accuracy, mean (seed-bootstrap 95% CI) |
|---|---:|---:|---:|
| Full | 0.945703 ± 0.039794 | 0.759334 | — |
| Affect off | 0.947656 ± 0.038282 | 0.803603 | −0.001953 [−0.005859, +0.002734] |
| Motivation off | 0.889453 ± 0.025508 | 0.804053 | +0.056250 [+0.035156, +0.076953] |
| Personality off | 0.945703 ± 0.040355 | 0.764711 | +0.000000 [−0.001563, +0.001563] |
| Cross-module coupling off | 0.706641 ± 0.095025 | 1.550787 | +0.239063 [+0.208984, +0.270703] |
| Episodic fast memory off | 0.122656 ± 0.025486 | 2.191690 | +0.823047 [+0.804297, +0.842188] |

Affect ablation changed output probabilities (mean per-example L1 `0.062085 ± 0.025318`, mean argmax changes `0.85/128`) and full-model NLL was lower on average, but accuracy did not improve; this is limited evidence of an active proxy pathway, not an accuracy benefit. Personality ablation had small probability effects (L1 `0.014019 ± 0.015090`, `0.20/128` mean argmax changes), no accuracy difference, and a small descriptive NLL difference. Motivation showed a measurable paired accuracy and NLL benefit in-family. Coupling and episodic-memory ablations caused large losses; the episodic-memory-off score was near the 0.125 chance level. The held-out recurrent hidden-state reset probe is an important counterpoint: the hidden vector was nonzero (`L2 2.669 ± 0.556`), but resetting it while keeping the fast weights changed final probabilities by only `0.000060 ± 0.000099`; resetting the fast weights while keeping final hidden state changed them by `0.662820 ± 0.399375`. With weights and states held fixed, changing the RNG yielded exactly zero probability difference. Thus this selected output path is strongly dependent on fast-memory weights, weakly dependent on generic recurrent hidden state, and deterministic under the tested RNG intervention; it does not establish that all latent-state effects are absent.

All 20 seeds changed every trained slow-parameter group. Mean L2 before → after (the before/after values are means; delta is mean ± sample SD): affect network `5.436234 → 7.953609` (delta `6.313968 ± 0.699559`); motivation network `6.109715 → 9.757402` (delta `7.814334 ± 0.887416`); personality `0 → 0.246103` (delta `0.246103 ± 0.151209`); cognitive gate `2.569732 → 5.866139` (delta `5.107573 ± 0.759747`); recurrent cognition `6.154537 → 19.635158` (delta `18.566548 ± 3.550844`); update controller `5.391978 → 19.039991` (delta `18.049986 ± 0.880909`); slow association `0 → 9.328573` (delta `9.328573 ± 1.725552`); plasticity scale `4 → 26.582552` (delta `22.789505 ± 1.342392`). These are across-episode meta-training deltas; the event-level fast-weight and recurrent-state traces are separately stored. Slow parameters are not optimizer-updated at evaluation time.

The same v2 runs' latest-write policy-shift diagnostic is still invalid as novel-task evidence because the generator admits identical observations with contradictory targets and provides no task cue. Its full accuracy was `0.369922 ± 0.271277` versus motivation-off `0.788281 ± 0.064269`; motivation-off beat full in all 20 seeds. This is a policy-shift diagnostic only and must not be interpreted as generalization or as a global motivation effect. A valid held-out task-family benchmark remains outstanding, so overall M3 remains open despite the in-family gate pass.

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

M5 tests the v1 event envelope for strict fields, untrusted deserialization/construction, bounded JSON node/depth/size checks, and immutable proposals. A separate runtime-owned `ApprovalAuthority` issues bounded, one-use tokens bound to a proposal digest; pending approvals are lock-protected and capped, and the policy gate caps argument bytes. Possession of the authority object is itself trusted capability, with no user identity/authentication layer. Keep it unavailable to Core/Gateway callers. This is an in-process API prototype, not an authenticated security boundary, deployed Gateway, or tool executor. M6 accepts only pre-materialized list/tuple input and runs a pure handler in a Linux `fork` worker; `/proc/self/statm` and `resource` rlimits are required, so non-Linux/procfs environments are rejected. The parent can cancel/terminate the worker on a wall-clock deadline, including during event preflight, and the child applies OS address-space and CPU rlimits (not an RSS guarantee). Event count, event bytes, per-result complexity/bytes, worker memory allowance, and maximum time have hard ceilings. Worker progress is maintained as a small shared counter and read after termination, so `processed` includes each event whose result completed validation before failure, deadline, or cancellation. Partial outputs are not returned when a batch stops early. The handler must not perform side effects or spawn subprocesses; the worker is not a sandbox for untrusted native code, and external effects are not rolled back on termination. The runner does not itself invoke tools or network APIs, but `fork`ed handlers inherit the host process's network namespace and permissions; no network isolation or sandbox is enforced. There is no background/autonomous loop. Topology experiments remain deferred until broader continual-learning evidence and rollback migration tests exist.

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

## Integration review provenance addendum (2026-12-05)

Added by task `t_969d0d2f` after independent review `t_952c941a`. This addendum records verification only; it does not alter any frozen result, recorded hash, protocol, gate, threshold, or statistical method. Full disposition: `docs/reviews/integration-review-disposition-2026-12-05.md`.

Reproduction status of recorded source hashes (SHA-256; `git show <commit>:<path> | sha256sum`):

| Artifact cites | Recorded SHA-256 | Recoverable from | Status |
|---|---|---|---|
| `src/lyacore/neural/plasticity.py` (v1 confirm, v1 replay) | `2d331575e743277fdb170246c769a33ce0dd59d36ef23ecc36c830b6221e5034` | commit `353c6fc` | Reproducible |
| `src/lyacore/neural/plasticity.py` (v2 motivation, `m3_task_family_2200_2219_v2.json`) | `9ce97d417034bef1d55051c0c04467e41319a080f9f3e77ca147a0b54712cddb` | none (not in any commit, worktree file, or dangling blob checked) | **Not reproducible** |
| `src/lyacore/neural/feedback_transfer.py` (v1 confirmation only) | `58a923c0517b954145dde405aca27b7e54bf01ec5d0c1c6d9b593f2269086b37` | none (`353c6fc` = `9cd9e9dee19f72ad…`; `a6f85d9`/HEAD = `4a3dd824…`) | **Not reproducible** |
| `scripts/run_m3_feedback_transfer_confirm.py` (v1 confirmation only) | `a9487d9d779fc4830034cea9562abab9f05f6c5da12a4fc8a36faba4ee1b14cd` | none (`353c6fc` and HEAD = `7f88dd4944d0cf4d…`) | **Not reproducible** |
| `scripts/run_m3_v2_motivation_confirm.py` | `5c6672977bd8b2468747cfcb076f792e745f2a9271d43f949bf669f0479e0254` | HEAD and `353c6fc` | Reproducible |
| `src/lyacore/neural/feedback_transfer.py` (v1 weight replay's own source) | `9cd9e9dee19f72adfd83499eb2cd2891517e4e55de1287b53b11f21f23c45a27` | commit `353c6fc` | Reproducible |
| `scripts/replay_m3_feedback_transfer_weights.py` (v1 weight replay driver) | `21fbd79b67163470508257409993965014195f957bc2b216830aa431be554325` | none found (committed versions hash `2a06ca71…`) | **Not reproducible** |

Launch-path note: the scratch path in the v2 launch paragraph above no longer exists; the repository copy `scripts/run_m3_v2_motivation_confirm.py` has the same recorded SHA-256. That runner hardcodes `REPO` to `.worktrees/t_c96b6bbf`, whose `plasticity.py` (`ecfd5d…`) is not the recorded `9ce97d…`. The frozen paragraph is left unedited.

Consequences: the v2 motivation result cannot be regenerated from this repository, and the v1 feedback-transfer confirmation and replay cannot be fully traced to a committed source. The results are preserved as recorded. Neither result may be cited as reproducible evidence until an owner decision is recorded (accept as non-regenerable historical evidence, or authorize a separately scoped archival task). M3 remains unverified.

Other re-verification on `0cfa358` (worktree `t_969d0d2f`, 2026-12-05): unit suite `PYTHONPATH=src .venv/bin/python -m unittest discover -s tests` → Ran 123 tests, OK, exit 0 (Python 3.14.4, torch 2.14.1+cpu, CPU only; `torch.cuda.is_available()` = False). README commands 1 and 3 exit 0; command 3 reports 28/128 = 0.21875 accuracy, consistent with the value above. That task triggered no new remote CI; `0cfa358` already had a successful GitHub Actions run (`47055985880`, 2026-12-03).

## M3 confirmatory v3 outcome (run 2026-11-29, recorded here 2026-12-29)

The protocol file `docs/protocols/m3_confirmatory_v3.md` is frozen and still reads "No confirmatory run has started"; it is not edited. The run did happen and **M3 was not accepted**.

- Source revision `a11bfa69a41e961c5ce2b7243dbc48898a3d70ef`; protocol SHA-256 `d88937ca451dbd4ff3b87de2240a5c64d4bc03787f0369db0106d061caaa1a10`.
- Artifacts (outside Git, this host): `/mnt/data/Data/LYACore/experiments/m3_confirmatory_v3/`; `m3_acceptance.json` SHA-256 `01a4d635bad56bf81cd9d1b8302ce5458ddcb80b1bbc0014b2f2ea89237a3853`; cohort summaries A `1d1792fe…`, B `c0c1755a…`. Report: `/mnt/data/Data/LYACore/reports/m3-confirmatory-v3-results.md`.
- Passed: A full accuracy 0.6297 (chance 0.125); feedback contribution +0.159 (16/20); online plasticity +0.515 (20/20); B above chance; same-query/different-history probe.
- **Failed:** affect-off −0.0004 (0/20 positive), motivation-off 0.0000 (1/20), personality-off −0.0020 (0/20), profile-blind benefit, dynamic personality weighting, factorial interactions.
- Known defects: `A.summary_consistent=false` is a verifier operator-precedence bug (fixed in `c6d090a`, verdict unchanged); the formal runtime `pip freeze` failed.

### Earlier failed confirmation not merged into `main`

Seeds 3800–3819 confirmation failed (branch `wt/t_c96b6bbf`, head `d4bc645`: `docs/research/m3-confirmation-v3.md`, `docs/research/m3-followup-diagnosis-exploratory.md`). Later 3920–3982 cohorts and two architecture pilot cycles are exploratory only and did not identify module benefit.

### M3-R2 benchmark families (evidence in worktrees, not in Git)

- Finite-history validity: all three correction cycles used. Cycle 3 machine flags A–G were true, but independent review returned **FAIL** (E changed utility weights instead of withholding feedback; F and G under-audited; `.worktrees/t_1d3028e8/docs/reviews/`). Benchmark validity is **not established**; no fourth cycle.
- Delayed-feedback micro-environment: separate family, `.worktrees/t_9f0a34eb/`.

### 2026-12-02 exploratory pilots (worktrees only, uncommitted)

`t_f6110874` (affect: full 0.375/0.492 vs representation-zeroed 0.559/0.504, negative/mixed), `t_10651c9e` (personality: distribution changed, utility benefit not established), `t_559302a9` (motivation), `t_a651d2be` (logic), `t_c59d42c4` (cross-module transfer), `t_db880a3e` (plasticity). The last four were not re-read for this entry; no capability claim rests on any of the six.
