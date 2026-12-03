# LYACore Acceptance Matrix

Status snapshot: 2026-12-03. This matrix distinguishes artifacts from evidence and does not change or replace frozen scientific gates in `docs/EXPERIMENTS.md`, frozen protocols, or task artifacts. Authorization tiers and formal receipt integrity are defined in `docs/policies/authorization-and-review-receipts.md`. A stage/task marked Done is not a capability acceptance decision.

## Authorization and assurance tiers

The Supervisor retains authority for ordinary work within existing Charter §13 scope and budgets; Owner approval is reserved for the decisions listed there. The Owner decision dated 2026-12-02 authorizes a bounded class of synthetic exploratory training with explicit isolation, network/data, CPU/RAM/time/resource, independent-review, provenance, and Exploratory-only claim controls. This does not require fresh case-by-case Owner approval for every ordinary delegated task.

Future formal confirmation receipts must meet the owner/admin-directed authorship and provenance requirements in the policy, separately from the frozen scientific capability gates. These receipt controls are additive process integrity: they do not replace, extend, or amend any scientific gate and do not retroactively relabel historical outcomes. Preserve every preregistered gate, threshold, estimand, statistical method, split rule, and historical result exactly.

| Capability / stage | Current status | Evidence and scope | Gate still required |
|---|---|---|---|
| Deterministic reference Core (M0) | Implemented / tested, narrow | Equation-level reference, deterministic tests | No claim of trainable or general cognition |
| Delayed association harness (M1) | Implemented / tested | Synthetic generator and simple policies | Broader construct validity for later claims |
| Trainable recurrent baseline (M2) | Confirmed only for narrow synthetic baseline | Five CPU seeds; modest score, below explicit-memory oracle | Broader generalization; real GTX 1070 Ti/CUDA remains unverified |
| Event-level plasticity (M3 subclaim) | Supported in narrow synthetic tasks | Held-out-delay and feedback-transfer reports; event-local fast weights matter in reported tasks | Original M3 conjunctive gates remain open; preserve failed/invalid pilots |
| Affect computational proxy | Implemented; task benefit unconfirmed | Trainable proxy pathway; specified ablations and outcomes are task-dependent | Valid, predeclared appraisal task; causal/behavioral benefit under original gate; no human-affect claim |
| Motivation computational proxy | Implemented; limited in-family evidence | One in-family confirmation reported a positive gate; other task/policy-shift effects vary | Valid task-family and goal-competition evidence; autonomous goal choice/switching not established |
| Personality representation | Implemented; functional effect not adequately verified | Trainable vector and small probability-level effects in some diagnostics | Matched causal intervention with learned arbitration and final policy consequences under frozen protocol |
| Cross-module decision integration | Prototype exists; validity incomplete | Core path and ablations are documented | Demonstrate learned interaction, causal contribution, robustness, and fair controls |
| M3-R2 multi-objective benchmark | Blocked / validity failed | `t_5968cbc6`; gates (a)–(e) failed, gate (f) local check only; no neural training | New finite-horizon history-dependent benchmark; exhaustive oracle/Pareto/profile/VoI/delay-shift gates all pass before training |
| M4 continual learning | Implemented / tested on synthetic sequential tasks | Replay/EWC and atomic JSON checkpoint evidence | Longer streams, optimizer/task-cursor resumption, schema migration, governance and broader replication |
| M5 identity and tool authorization | Not verified / not production implemented | Local contract and in-process policy/approval prototypes | Authenticated principal, scoped allowlist/approval, replay resistance, actual executor boundary and denial tests |
| M6 bounded runtime | Implemented / tested as bounded Linux runner only | Fork/rlimit/time/input/output limits documented | Real OS sandbox/isolation and negative network/filesystem/privilege tests; no claim from same-UID fork or RLIMIT alone |
| Persistent raw event / cognitive memory system | Not fully implemented | Optional structured synthetic journal and replay prototype | User controls, consent, access/retention/deletion, provenance, autobiographical memory and replay-vs-real distinction |
| Self/world model and independent reasoning | Not implemented as validated capabilities | Architectural hypotheses only | Operational tasks, exact/reference baselines, causal/transfer evidence, independent review |
| SLM-based Cognitive Core | Proposed research route; not implemented or validated | Owner-directed route in `docs/architecture/slm-cognitive-core-research.md`; no pretrained-backbone capability evidence yet | Pinned Base model provenance; hidden-state-only Core path; matched GRU/random/frozen/LoRA/plasticity controls; valid synthetic and held-out tasks; CPU/real-GPU cost measurements; independent review. Cannot satisfy/replace frozen M3 gates |
| Autonomous motivation/goal formation and long-running Core | Not implemented / not verified | No background autonomous loop deployed | State-conditioned learned policy, bounded persistent runtime, explicit stop/control and goal-selection evidence |
| Structural neuroplasticity/topology evolution | Deferred | No accepted structural evolution result | Resource-bounded mutations, snapshots, rollback, reproducible multi-task evidence |
| Replaceable LLM Gateway and bidirectional tools | Not implemented as deployed system | Architecture/protocol prototypes only | Async/sync protocol, provenance, LLM replacement invariance, authorized executor, security tests |
| Whole-project M3–M6 integration and acceptance | Blocked / incomplete | `t_630f5fbd` Todo; `t_ebb85cd6` Blocked; current live state must be refreshed | Integrate on isolated worktree after ownership handoff; full required tests, independent review, security/hardware limits, owner-authorized release |
| Final LYACore research objective | Not achieved | No end-to-end independent cognitive Core established | All claimed capability-specific gates, reproducible artifacts, security, independent review, and final Traditional-Chinese HTML report |

## Evidence rules

1. Preserve the original six M3 scientific gates, their thresholds, estimands, bootstrap method, split rules, and conjunctive decision rule exactly. Owner-directed receipt authorship/provenance controls are separate process-integrity prerequisites for future formal receipts, not a replacement or extension of those gates. Any proposed validity amendment is documented separately and awaits owner approval; never rewrite the original result.
2. A green unit test verifies a software property, not a psychological construct. A changed parameter verifies an update path, not meaningful learning. A successful tool call or a task status verifies neither implementation quality nor end-to-end safety.
3. Every future formal confirmation receipt identifies exact code/config/data hashes, train/validation/test seed blocks, exclusions, baselines, ablations, statistical method, and reproduction commands, with owner/admin-managed reviewer authorship trust. Keep exploratory and confirmatory evidence separate; new receipt requirements do not retroactively relabel prior results.
4. Security acceptance requires actual isolation and negative tests. Same UID, Python object-level checks, and resource limits do not alone constitute a sandbox.
5. Before each integration/acceptance decision, refresh repository HEAD/status, Kanban status/comments/runs, active worktree ownership, test environment, CI, and hardware availability.
