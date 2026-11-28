# Roadmap

Status: exploratory sequence; dates and hardware choices are intentionally unset.

## M0 — Project foundation (completed)

- Public repository and requirements boundary.
- Provisional state-transition equations and a deterministic reference implementation.
- Unit tests for reproducibility, bounds, reset, input validation, and snapshot continuation.

## M1 — Delayed-association harness (completed)

- Deterministic episode generator with competing non-query associations.
- Constant, random, and explicit-memory reference policies; reproducible CLI and delay-bucket metrics.
- Input bounds and vocabulary edge cases covered by tests.

## M2 — Trainable recurrent baseline (in progress)

- Optional PyTorch GRU classifier, task encoding, supervised cross-entropy training loop, evaluation, and CLI.
- Five-seed CPU pilot recorded with non-overlapping episode seed ranges; performance remains modest and is not evidence of general reasoning.
- Remaining: complete independent review and CI verification of the corrected seed protocol; record any resulting fixes before marking M2 complete.
- Hardware note: CPU path verified; GTX 1070 Ti/CUDA remains unverified because the development host has no NVIDIA GPU.

## M3 — Functional affect and motivation model (pending)

- Define operational state variables, annotated/synthetic tasks, dynamic update rules, and validity criteria before implementation.
- Test whether the state model changes predictions/actions in measurable ways; do not equate affect-like computation with subjective feelings.

## M4 — Memory and continual learning (pending)

- Add versioned memory schema, fast/slow learning, synthetic replay, sequential-task evaluation, and retention/forgetting measures.
- Establish export, deletion, and checkpoint migration behavior before any personal data use.

## M5 — Core/Gateway protocol and policy-controlled tools (pending)

- Specify versioned event schema and adversarial input tests.
- Add a non-privileged adapter only after policy validation, approval flow, audit records, and isolation tests exist.

## M6 — Long-running operation and topology experiments (pending)

- Consider always-on loops or network topology changes only with bounded resources, atomic checkpoints, rollback, reproducible evaluation, and independent security review.

Progress labels: proposed → implemented → tested → supported by results. Roadmap completion alone does not establish human-like cognition or consciousness.
