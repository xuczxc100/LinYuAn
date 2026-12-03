# Architecture Overview (v0.1)

Status: initial architecture with locally implemented protocol/runtime research prototypes; no Gateway or production tool-execution path is deployed.

## Components and trust boundaries

```text
Interface
   ↕ typed external events
External LLM Gateway (optional, untrusted I/O/tool adapter)
   ↕ versioned observations / proposed intents
LYACore (Core-owned state transition, memory, cognition, decisions)
   ├─ optional internal pretrained/random neural backbone
   └─ trainable plasticity, memory, personality/appraisal/motivation, arbitration
   ↕ state and learning events
Memory & Learning (prototype currently in-process only)
   ↕ requests checked by policy
Runtime / Policy (permissions, resource limits, persistence, shutdown)
```

This diagram describes responsibility boundaries, not deployed services. The repository contains a local Python reference Core plus separate research modules for trainable plasticity, replay/checkpointing, a versioned event contract, and a bounded event runner. An SLM-based internal backbone is an owner-directed proposed research route, not yet implemented or validated. There is still no deployed Gateway, database service, autonomous/background runtime, or tool executor.

## Event contract (v1 local prototype)

Every message should be a versioned envelope with:

- `schema_version`, `event_id`, `correlation_id`, and `created_at`.
- `kind`: `observation`, `intent_proposal`, `tool_result`, `learning_event`, or `rejection`.
- `source` and provenance; external content is marked untrusted.
- Typed payload with explicit units/schema and bounded size.
- Optional uncertainty/quality metadata, never silently converted to certainty.

An intent is a proposal, not permission. A runtime policy component checks tool name, arguments, user authorization, resource/time budget, and approval requirements before execution. Rejections are returned as typed observations. No Core parameter can modify the policy.

## State ownership

Core state and parameters are changed only by Core APIs. Gateway receives a read-only, purpose-limited representation and returns encoded observations or tool results. It must not write model files or database rows. Persistence interfaces should use schema-versioned snapshots and atomic replace; loading validates dimensions, finiteness, and version.

## Initial local baseline

`src/lyacore/core.py` remains the seeded equation-level reference and episode-local trace; it is not the trainable Core and has no learned personality/action policy. Separate experimental behavior is implemented in `src/lyacore/neural/plasticity.py` (M3 gate open), `src/lyacore/neural/continual.py` (M4), `src/lyacore/protocol.py` (M5 contract prototype), and `src/lyacore/runtime.py` (M6 bounded runner). The proposed SLM route is documented in `slm-cognitive-core-research.md`; no pretrained backbone integration exists yet. These modules remain local research prototypes; M3 gates remain open, and M5/M6 are not production security isolation.

## Deferred decisions

Select neural backend, memory database, event transport, and deployment topology only after the baseline experiments and hardware feasibility checks. A single-process offline prototype is the initial target.
