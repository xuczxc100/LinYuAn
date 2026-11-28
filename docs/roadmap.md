# Roadmap

Status: research sequence; no dates or cognitive-status claims. Progress uses proposed → implemented → tested → supported by results. M2 review and CI are complete on the reviewed baseline. M3–M6 ordering was adjusted on 2026-11-28 because M4 depends on demonstrated event-level plasticity. The original functional affect/motivation objective remains a required M3 gate; it is not claimed implemented by the plasticity prototype or its trainable latent vector.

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

## M3 — Online plasticity and affect/motivation (plasticity substage implemented/tested; affect/motivation proposed)

- Keep distinct immediate recurrent state, event-local fast weights, and meta-trained slow parameters.
- Meta-train an internal neural controller to modulate event update eligibility, learning rate, magnitude, and parameter scope; psychological/personality-like latent parameters remain trainable and affect that controller. No fixed scenario-to-emotion rules or external personality evaluator.
- Compare fixed-weight readout and event-level online plasticity; hold model seed and input construction fixed when testing changed learning histories.
- Scope is synthetic episodic association only. A latent modulatory vector is a trainable experimental input, not an implemented or validated affect/motivation model, nor a model of human personality.
- Do not mark M3 complete until an independently measurable, non-fixed-rule affect/motivation hypothesis is operationalized and tested against baselines without external personality evaluation.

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
- No external network, privilege, or tool access is added.

## Remaining research gates

- Replicate across broader task families, held-out symbol/task distributions, more seeds, and comparable baselines; report uncertainty and per-delay metrics.
- Operationalize and test affect/motivation dimensions separately before assigning psychological semantics.
- Improve continual-learning comparisons (replay/EWC trade-offs) and test longer streams, retention policy, and checkpoint migration.
- Test on a real GTX 1070 Ti only on an authorized host with a compatible driver and CUDA-enabled build.
- Do not infer human-equivalent reasoning, consciousness, or autonomy from task performance or module names.
