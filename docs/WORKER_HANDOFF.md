# LYACore Worker Handoff Protocol

Use this checklist before a Research, Model, Experiment, Engineering, Security, or Independent Review assignment.

## Mandatory context

Read `docs/RESEARCH_CHARTER.md`, `docs/PRD.md`, `docs/PROJECT_STATE.md`, `docs/ACCEPTANCE_MATRIX.md`, `docs/KNOWN_LIMITATIONS.md`, the relevant architecture/threat-model documents, and the applicable frozen experiment protocol plus raw-result artifacts. Confirm the assignment's Kanban body, parent/dependencies, all comments, run history, assigned worktree, current Git state, and file ownership. Ask for or obtain a scope decision if these are genuinely ambiguous.

## Execution boundaries

- Treat the dated state file and prior worker summaries as leads only; refresh live sources.
- Preserve original gates, thresholds, estimands, failures, data, and reports. Do not train a neural Core until the benchmark's validity gates and matching frozen-hash receipt pass.
- Use an isolated worktree and exclusive file ownership. Do not edit sibling/active worker worktrees or shared-checkout pre-existing untracked files.
- Keep Core as sole high-level cognition and decision authority. LLM use is limited to I/O translation, external retrieval/data transformation, and explicitly authorized tools.
- Describe psychological modules as computational proxies unless construct validity is established. Tests and parameter deltas are not capability proof.
- Keep exploratory and confirmation datasets/artifacts separate. Freeze confirmation configuration before outcomes are observed. Preserve failures.
- Security claims require real OS isolation and negative tests; same-UID fork, Python object restrictions, and resource limits alone are not a sandbox.
- Do not deploy, publish sensitive data, exceed budgets, replace gates, expand access, or remove controls without the required owner authorization.

## Deliver and hand off

Record exact revision, diff scope, protocol/config/data hashes, seeds and split IDs, baselines/ablations, exact commands, actual stdout/stderr and exit status, raw artifacts, limitations, and any skipped/unavailable tests. Obtain independent review of the exact final diff and evidence chain. Update `docs/PROJECT_STATE.md`, `docs/ACCEPTANCE_MATRIX.md`, `docs/roadmap.md`, experiment records, and decision log only when supported by fresh evidence. Task completion is not whole-project verification.
