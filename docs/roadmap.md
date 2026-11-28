# Roadmap

Status: exploratory sequence; dates and hardware choices are intentionally unset.

## M0 — Research baseline (current)

- Public repository and requirements boundary.
- Provisional state-transition equations and a deterministic reference implementation.
- Unit tests for reproducibility, bounds, reset, input validation, and snapshot continuation.

## M1 — Narrow memory/adaptation experiment

- Implement delayed-association data generator and baseline models.
- Add evaluation CLI, fixed seeds, run metadata, ablations, and result summaries.
- Compare recurrent-only, explicit memory, and fast trace. Do not add user conversations or external tools.

## M2 — Trainable backend feasibility

- Measure candidate framework compatibility on the actual CPU/GPU and supported Python/CUDA matrix.
- Implement autodiff training only after the task and tests are stable; retain the pure reference path for equation-level validation.
- Compare learning stability, performance, and resource use.

## M3 — Memory and continual-learning research

- Add versioned memory schema, synthetic replay, sequential-task evaluation, retention and forgetting measures.
- Establish export, deletion, and checkpoint migration behavior before any personal data use.

## M4 — Gateway protocol prototype

- Specify event schema and adversarial input tests.
- Add a non-privileged adapter only after policy validation, approval flow, audit records, and isolation tests exist.

## M5 — Long-running operation and topology experiments

- Consider always-on loops or network topology changes only with bounded resources, atomic checkpoints, rollback, reproducible evaluation, and independent security review.

Progress labels: proposed → implemented → tested → supported by results. Roadmap completion alone does not establish human-like cognition or consciousness.
