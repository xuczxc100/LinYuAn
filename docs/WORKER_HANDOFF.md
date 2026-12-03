# LYACore Worker Handoff Protocol

Use this checklist before a Research, Model, Experiment, Engineering, Security, or Independent Review assignment.

## Mandatory context

Read `docs/RESEARCH_CHARTER.md`, `docs/PRD.md`, `docs/PROJECT_STATE.md`, `docs/ACCEPTANCE_MATRIX.md`, `docs/KNOWN_LIMITATIONS.md`, the relevant architecture/threat-model documents, and the applicable frozen experiment protocol plus raw-result artifacts. Confirm the assignment's Kanban body, parent/dependencies, all comments, run history, assigned worktree, current Git state, and file ownership. Ask for or obtain a scope decision if these are genuinely ambiguous.

## Execution boundaries

- Treat the dated state file and prior worker summaries as leads only; refresh live sources.
- Preserve original gates, thresholds, estimands, statistical methods, split rules, failures, data, and reports. Confirmation or any formally dependent Core claim is fail-closed until every applicable frozen benchmark-validity gate and required formal receipt prerequisite passes. Separately Owner-authorized bounded synthetic Exploratory training may run before those formal gates only when the task itself records its authorization, valid operational measure, disjoint synthetic data, explicit budgets/stop rules, immutable provenance, and task-specific OS isolation plus negative tests. If any required preflight fails, optimizer steps must remain zero; never treat Exploratory evidence as Confirmation or Production.
- Use an isolated worktree and exclusive file ownership. Do not edit sibling/active worker worktrees or shared-checkout pre-existing untracked files.
- Keep Core as sole high-level cognition and decision authority. External LLM/Gateway use is limited to I/O translation, external retrieval/data transformation, and explicitly authorized tools; an internal pretrained backbone is part of the Core and does not delegate high-level decisions.
- Describe psychological modules as computational proxies unless construct validity is established. Tests and parameter deltas are not capability proof.
- Keep exploratory and confirmation datasets/artifacts separate. Freeze confirmation configuration before outcomes are observed. Preserve failures.
- Security claims require real OS isolation and negative tests; same-UID fork, Python object restrictions, and resource limits alone are not a sandbox.
- Do not deploy, publish sensitive data, exceed budgets, replace gates, expand access, or remove controls without the required owner authorization.

## Deliver and hand off

Record exact revision, diff scope, protocol/config/data hashes, seeds and split IDs, baselines/ablations, exact commands, actual stdout/stderr and exit status, raw artifacts, limitations, and any skipped/unavailable tests. Obtain independent review of the exact final diff and evidence chain. Update `docs/PROJECT_STATE.md`, `docs/ACCEPTANCE_MATRIX.md`, `docs/roadmap.md`, experiment records, and decision log only when supported by fresh evidence. Task completion is not whole-project verification.
