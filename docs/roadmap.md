# Roadmap

Status: research sequence; no dates or cognitive-status claims. Progress uses proposed → implemented → tested → supported by results. The governing research/claim boundary is `docs/RESEARCH_CHARTER.md`; authorization tiers and formal receipt trust are in `docs/policies/authorization-and-review-receipts.md`; dated evidence is `docs/PROJECT_STATE.md`, and capability gates are indexed in `docs/ACCEPTANCE_MATRIX.md`. The Supervisor retains ordinary decision authority within existing Charter scope/budgets, while the Owner's 2026-12-02 decision authorizes bounded synthetic exploratory training under the policy's isolation/resource/data/review/claim controls. For future Confirmation, owner/admin-directed receipt authorship/provenance is additive process integrity, separate from and non-retroactive to frozen scientific gates. M2 review and CI are complete on the reviewed baseline. M3–M6 ordering was adjusted on 2026-11-28 because M4 depends on demonstrated event-level plasticity. Narrow synthetic plasticity and some in-family motivation gates have passed within their specified task scopes, but broader M3 affect/motivation/personality and task-generalization gates remain open. M3-R2's proposed multi-objective benchmark failed validity gates (a)–(e) and correctly stopped before neural training; see task `t_5968cbc6` and its immutable report/artifacts. M3 and M3–M6 are not verified.

## M0 — Project foundation (completed)

- Public repository and requirements boundary.
- Provisional state-transition equations and deterministic reference implementation.
- Unit tests for reproducibility, bounds, reset, input validation, and snapshot continuation.

## M1 — Delayed-association harness (completed)

- Deterministic episode generator with competing non-query association writes.
- Constant, random, and explicit-memory reference policies; reproducible CLI and delay-bucket metrics.
- Input bounds and vocabulary edge cases covered by tests.

## M2 — Trainable recurrent baseline (completed; narrow task only)

- Optional PyTorch GRU classifier, task encoding, supervised training loop, evaluation, and CLI.
- Five-seed pilot independently reviewed; source revision and CI run are recorded in `docs/EXPERIMENTS.md`.
- CPU baseline reproduced after installing the documented CPU wheel. The M2 held-out score remains modest; the GRU is an episodic classifier, not the persistent Core.
- GTX 1070 Ti/CUDA remains unverified on hardware; CUDA 12.6 is only a compatibility candidate for Pascal, not a verified runtime.

## Parallel research route — SLM-based Cognitive Core (proposed; not implemented)

Detailed protocol and architecture: `docs/architecture/slm-cognitive-core-research.md`.

- Preserve the existing GRU Core, checkpoints, protocols, raw data, and all historical successes/failures as immutable comparison evidence.
- Evaluate exact Base checkpoints in priority order: SmolLM2-135M, SmolLM2-360M, Qwen3-0.6B-Base. Pin upstream revisions, weights/tokenizer/config/license digests; do not use Instruct/chat variants as substitutes.
- Remove/bypass the LM Head for Core decisions; consume internal Transformer hidden representations. Integrate Core-owned memory, trainable affect/appraisal and motivation/goal modules, personality-conditioned attention/arbitration, and a single Core decision path. Persona prompting or ordinary text generation is not an implementation.
- Compare the preserved GRU; parameter/capacity-matched randomly initialized Transformer; frozen pretrained backbone; LoRA/adapters; event-level dynamic plasticity; and bounded slow learning/replay. Attribute pretrained knowledge, task learning, event-local fast updates, and persistent parameter updates separately.
- First gate: pinned-artifact/license audit, exact hidden-state-only load, source/runtime provenance, CPU resource/latency measurements, and safe isolated-runtime feasibility. No optimizer steps until task-specific data/oracle/split and OS-isolation/resource preflights pass.
- Then test transfer on compatible existing synthetic tasks and new held-out task rules with exact/bounded oracles, disjoint IDs/signatures, fair baselines, causal interventions, ablations, and independent review. Do not change or satisfy/replace original M3 gates; exploratory claims remain scoped.
- Measure CPU and actual GTX 1070 Ti 8GB inference/training separately. No GPU claim without a run on that hardware; quantify precision, memory peaks, throughput, context effects, load cost, and failures.

## M3 — Online plasticity and affect/motivation (broader gate open)

- Keep distinct immediate recurrent state, event-local fast weights, and meta-trained slow parameters.
- Meta-train an internal neural controller to modulate event update eligibility, learning rate, magnitude, and parameter scope; no fixed scenario-to-emotion rules or external personality evaluator.
- Historical narrow result: the 10-seed held-out-delay modulation gate (2060–2069) passed for the synthetic delayed-association task only. It is not evidence for affect, personality, or held-out task-family generalization; exact scope is in `docs/EXPERIMENTS.md`.
- Current module prototype adds trainable 2D affect GRU (learning-progress/uncertainty proxy targets), 3D motivation GRU with an intrinsic-reward head and learned cognitive-module gate contribution (no direct action-class head in v2), a trainable personality vector, and a learned gate over slow association, episodic fast memory, and recurrent cognition. Core `decide` remains the sole final decision path. Parameters change during across-episode Adam meta-training; event-level fast weights and recurrent states change during online episodes. Slow parameters are not optimizer-updated during evaluation.
- Unit tests exercise parameter changes, personality-conditioned cognitive decisions, event-level online fast-weight updates, matched ablations, and weight/hidden/RNG probes. Tests establish software paths, not empirical task benefit.
- Fresh v2 in-family confirmation on seeds 2200–2219 passed its predeclared motivation ablation gate: full-minus-motivation-off accuracy +0.05625, seed-bootstrap 95% CI [+0.03516, +0.07695], positive on 17/20 seeds. The pre-de-duplication feedback-transfer pilot was superseded by a corrected generator that rejects exact observable collisions across task families and splits.
- Corrected 20-seed feedback-transfer confirmation on seeds 3600–3619 passed held-out latest-write accuracy vs 1/8 chance (mean 0.631641, 95% seed-bootstrap CI [0.608984, 0.651953]), full-minus-feedback-off (+0.199219, CI [0.106641, 0.299609], 17/20 positive), and online-fast-weight vs fixed-event-weights (+0.516016, CI [0.490234, 0.538281], 20/20 positive). However, the required affect, motivation, and personality module-benefit gates failed; M3 therefore remains open. Full manifest, predictions, per-seed ablations, weight histories, and traces: `docs/results/m3_feedback_transfer_confirm_3600_3619_v1.json`; analysis in `docs/EXPERIMENTS.md`.
- The earlier narrow modulation result and current affect/motivation/personality modules do not validate subjective emotion, human personality, consciousness, broad cognition, or intrinsic curiosity in general. M3 remains open until module contribution criteria are met on this or a separately predeclared identifiable task benchmark; thresholds must not be tuned against the completed seeds.

## M4 — Memory and continual learning (implemented/tested; synthetic sequential tasks)

- Reservoir replay with bounded capacity; replay memory is separate from the optional structured synthetic-event journal.
- Compare naive sequential training, replay, EWC, and replay+EWC with retention/forgetting metrics. Negative EWC results and instability at an aggressive coefficient are retained.
- JSON-only atomic checkpoints persist model weights, replay state, metadata, and CPU RNG state; schema/read-write size/dimension validation avoids pickle deserialization. The SHA-256 digest detects accidental corruption but is not authentication. Test reload in a fresh Python process; optimizer/task-cursor continuation and schema migration remain open.
- Optional structured synthetic-event journal is opt-in, mode 0600, and supports export/deletion. This is not a complete real-world input audit log or a consent/retention workflow. No personal data is used by current experiments.

## M5 — Core/Gateway protocol and policy boundary (implemented/tested as contract only)

- Versioned, bounded event envelopes preserve provenance and mark external observations untrusted.
- Intent proposals remain data. A separate runtime-owned policy gate requires an allowlisted tool and explicit approval; no Gateway or external tool executor is implemented.
- Core remains the only high-level cognitive/decision component; no LLM is required or used by the experiments.

## M6 — Bounded operation and topology (bounded runner implemented/tested; topology deferred)

- Explicitly invoked event processing is bounded by event count, elapsed/CPU time, input/output size/complexity, worker address space, and cancellation (including preflight); it requires Linux `fork`, `/proc/self/statm`, and `resource` rlimits. It is not a sandbox, and there is no background/autonomous loop.
- Reuse atomic checkpoints for recovery; topology changes remain deferred until the evaluated plasticity/memory model has stronger multi-task evidence and rollback tests.
- No network/tool executor is added, but forked handlers inherit host network namespace and permissions; this runtime is not a sandbox or network-isolation boundary.

## Remaining research gates

- Replicate across broader task families, held-out symbol/task distributions, more seeds, and comparable baselines; report uncertainty and per-delay metrics.
- Operationalize and test affect/motivation dimensions separately before assigning psychological semantics.
- Improve continual-learning comparisons (replay/EWC trade-offs) and test longer streams, retention policy, and checkpoint migration.
- Test on a real GTX 1070 Ti only on an authorized host with a compatible driver and CUDA-enabled build.
- Do not infer human-equivalent reasoning, consciousness, or autonomy from task performance or module names.
