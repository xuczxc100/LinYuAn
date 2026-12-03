# LinYuAn / LYACore — Product Requirements Baseline

Version: 1.0 (user-provided requirements, distilled for the repository)
Status: requirements baseline. Narrow M2–M6 research prototypes and results are recorded in `docs/EXPERIMENTS.md`; the overall goals and psychological interpretations remain unverified.

## Purpose

Research an artificial cognitive architecture in which a persistent, independently stored Core state performs internal state updates, memory selection, learning, and action selection. The Core may use a small pinned pretrained neural/Transformer backbone internally, subject to controlled comparisons that separate pretrained representation from subsequent Core learning. This internal backbone is distinct from an optional external LLM Gateway, which translates language and executes authorized tools but must not be treated as the source of the Core's identity or high-level decisions.

This is a functional modeling project. It does not assume or claim subjective experience, biological equivalence, or human-level cognition.

## Goals

- Maintain a persistent cognitive state independently of any language model session.
- Explore recurrent state, memory, affect-like dimensions, motivations, self/world models, attention, and decision policies as computational constructs.
- Explore fast adaptation and slower parameter learning under explicit, reproducible objectives.
- Compare preserved GRU baselines, randomly initialized Transformers, frozen pretrained hidden-state backbones, LoRA/adapters, event-level plasticity, and bounded continual learning; do not classify a prompt/persona wrapper as a cognitive Core.
- Keep the Core/Gateway interface replaceable and versioned.
- Support snapshots, replay, resource limits, data export/deletion, and recovery.
- Evaluate capabilities with task-level metrics and baselines rather than anthropomorphic interpretation.

## Non-goals and claims boundary

- Simulating human biology or proving consciousness.
- Claiming general intelligence, causal understanding, emotions, or selfhood from module names or generated text.
- Using online engagement, response frequency, or user dependence as an optimization target.
- Allowing learned parameters to override permissions, process controls, resource ceilings, or data governance.
- Treating an LLM's fluent explanation as evidence that the Core performed the reasoning.

## Conceptual modules

The initial design may investigate: cognitive/recurrent state, affect-like state, personality parameters, motivation, self/world state, memory, attention, action selection, and metacognitive control. These are hypotheses and interfaces, not a commitment to one neural topology. Avoid one-module-per-human-faculty as an assumption unless experiments justify it.

## Core / Gateway responsibilities

Core owns: internal state transition, memory read/write proposals, candidate action generation/ranking, learning eligibility, and update proposals.

Gateway may: parse and encode external language, retrieve or transform requested external information, invoke tools after permission checks, and verbalize structured Core outputs. Gateway results return as labeled observations with provenance and uncertainty. The Gateway cannot directly edit persistent Core weights, identity state, or permissions.

## Plasticity and memory

Explore separate transient state, event-local fast adaptation, and slow learned parameters. Every update must be attributable to an event, objective, and model version; support deterministic replay where practical. Raw event retention, if enabled, must have explicit consent, access control, retention/deletion procedures, and a privacy-preserving default. The original proposal's indefinite raw-log retention is not accepted as an implementation default.

## Safety and operational constraints

Permissions, network access, tool allowlists, resource budgets, shutdown, and data deletion are enforced by the runtime outside learned policy. Candidate actions are proposals; the runtime validates authorization before execution. Checkpoint before updates, detect non-finite values, retain rollback ability, and provide a safe idle mode.

## Acceptance criteria for the first research milestone

1. A deterministic, documented task demonstrates that internal state changes according to specified equations.
2. Tests verify state bounds, serialization round-trip, reproducibility with a fixed seed, and no mutation from rejected/unauthorized actions.
3. Evaluation compares a no-memory baseline, fixed recurrent state, and a fast-plasticity or explicit-memory variant on held-out episodes.
4. Metrics, seeds, task generation, and failure cases are recorded; no claims exceed measured results.
5. Core state can be saved/restored without loading an LLM.
6. Gateway protocol is specified separately and is not required to run the Core baseline.

## Open decisions

- State representation and dimensionality.
- Neural backend and supported device matrix.
- Training tasks, loss/objective, and reward design.
- Memory representation and retention policy.
- What constitutes successful transfer or continual learning.
- Whether any proposed personality or affect variables improve predictive performance.
- License and contribution policy.

These decisions must be made through experiments and explicit review, not inferred from the initial product proposal.
