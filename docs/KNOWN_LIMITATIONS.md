# LYACore Known Limitations

Snapshot date: 2026-12-03. This is a concise index; `docs/EXPERIMENTS.md`, frozen protocols, threat model, and raw result artifacts remain authoritative for details.

- The project is an early research prototype. No result establishes subjective consciousness, general intelligence, human-equivalent reasoning, or human-valid affect/personality.
- The SLM-based Cognitive Core is a proposed route only: no pretrained Transformer backbone, hidden-state-only decision path, LoRA/dynamic-adapter Core, or SLM-specific CPU/GPU cost result is implemented or validated.
- A 2026-12-03 delayed-feedback Exploratory run performed 2,048 optimizer steps but failed its frozen observable-signature conformance gate (same-split duplicate signatures were found after training); preserve it as nonconforming evidence, not a valid pilot or M3 result. Other attempted exploratory runs stopped at zero optimizer steps when runtime/isolation preflights failed.
- M3-R2 benchmark validity was not established: exact oracle agreement, profile-specific optimal behavior, Pareto non-dominance, value-of-information contrasts, and causal history/dynamic-shift validation gates failed. No neural Core training ran under that task.
- M3's original affect/motivation/personality and task-family-generalization gates remain open. Some narrow synthetic learning/plasticity and in-family motivation results are evidence only for their named tasks/configurations; other effects are weak, mixed, negative, or invalid as generalization evidence.
- Existing personality/affect/motivation variables are operational computational proxies, not validated psychological constructs. Parameter changes and output perturbations alone are insufficient to establish capability.
- M4 replay/continual-learning evidence is limited to synthetic sequential tasks. Optimizer/task-cursor continuation, schema migration, broad long-term consolidation, full event audit retention, and production data governance are incomplete.
- M5 is a local protocol/policy contract; there is no deployed authenticated Gateway/tool executor. Trusted identity, scoped authorization, and an actual external execution boundary are unverified.
- M6 is a bounded Linux fork runner, not a sandbox. Same-UID process creation and RLIMIT do not prove network, filesystem, or privilege isolation. Structural topology evolution is deferred.
- No persistent autonomous cognitive loop, validated autonomous goal generation, independent world model, or general multi-step reasoning capability has been established.
- The replaceable LLM translation/gateway and end-to-end asynchronous tool integration are not implemented as a deployed system.
- GTX 1070 Ti/CUDA compatibility has not been tested on actual hardware. Historical research evidence is CPU-only.
- The current M3-R2 full test suite failed because PyTorch was unavailable in that environment (139 tests, 62 skipped, 3 import errors); focused and R1 reference tests passed as recorded in task `t_5968cbc6`.
- Integration/final acceptance remains incomplete. Refresh live Kanban/worktree state before relying on dated statuses.

- (2026-12-29) M3 confirmatory v3 failed its affect, motivation, personality, profile-blind, dynamic personality weighting and factorial gates (`docs/EXPERIMENTS.md`). Several raw artifacts of that run and later pilots exist only on this host, outside Git.
- (2026-12-29) SLM Phase 1: no arm, including a GRU, learned latest-write lookup; supersedes the statement above that no SLM path is implemented only for the hidden-state load and one readout study. There is still no SLM-based Core.
