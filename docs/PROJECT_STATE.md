# LYACore Project State

Snapshot date: 2026-12-02 (CST). This is a dated, evidence-indexed handoff, not a claim of completion. Re-check repository, worktrees, Kanban, experiments, and runtime before making future decisions.

## Authority and source of truth

- Project mission and claim boundary: `docs/RESEARCH_CHARTER.md`.
- Authorization tiers and formal receipt trust contract: `docs/policies/authorization-and-review-receipts.md`. The Supervisor may authorize ordinary work within existing Charter scope/budgets; Owner approval is reserved for §13 decisions. The Owner decision dated 2026-12-02 authorizes a bounded synthetic exploratory-training class subject to explicit controls; this is not a case-by-case Owner-approval requirement for every ordinary task.
- User requirements baseline and privacy/retention constraints: `docs/PRD.md`.
- Current project sequence: `docs/roadmap.md`.
- Experiment methods, raw-result index, and measured limitations: `docs/EXPERIMENTS.md` and the referenced result artifacts.
- Existing architecture/trust boundaries: `docs/architecture/overview.md`, detailed proposal in `docs/architecture/neural-core-v0.1.md`, and `docs/safety/threat-model.md`.
- Project board: Hermes Kanban board `lyacore`, database `/root/.hermes/kanban/boards/lyacore/kanban.db`.
- Repository: `/mnt/data/code/project/StrawCoding/LinYuAn`, GitHub remote `origin` (`xuczxc100/LinYuAn`), sole observed branch `main`.

## Repository snapshot

- `origin/main` and local `main` were both `c6d090a54c062ffda919107b9a1aaa2e2bcd9673` (`fix: correct M3 summary consistency check`) after fetching `origin/main` on 2026-12-01.
- The shared checkout had pre-existing untracked `tests/test_m3_reference.py` and a `.worktrees/` directory containing pre-existing Kanban worktrees. These were observed and left untouched. New work must use a distinct, isolated worktree and preserve unrelated files.
- A documentation-only handoff worktree was created from that exact main revision: branch `docs/research-charter-20261201`, path `/mnt/data/code/project/StrawCoding/LinYuAn/.worktrees/research-charter-20261201`.

## Latest directly verified research outcome

- M3-R1 task `t_c96b6bbf` is Done within its stated scope; this does not mean M3 is verified.
- M3-R2 task `t_5968cbc6` is Done as a fail-closed stop report. Its recorded gates (a) exact oracle vs enumeration, (b) profile-specific optimal behavior, (c) multiple nondominated policies/no universal fixed policy, (d) high/low value-of-information contrast, and (e) causal delayed-history/dynamic-shift validation all failed. Gate (f) had only a local reward-semantics check. Its prototype covered six fixed sequential policies and did not implement the required dynamic history-dependent policy-tree protocol. One exploratory Core/neural study was conditionally authorized only if the benchmark validity gates passed; because gates (a)–(e) failed, that authorization condition was not met and no Core/neural training was executed.
- M3-R2 focused tests: 11/11 passed; R1 reference tests: 10/10 passed; compile/py_compile/diff-check passed. Full unittest suite: 139 run, 62 skipped, 3 import errors due to missing PyTorch; suite failed. The report and raw ZIP were attached and byte-checked by that task; its independent review cycle 3 passed only the accuracy/traceability of the stop report, not benchmark validity.
- M3 and M3–M6 remain unverified. Do not promote R2, its report, or its Done status into evidence of personality, affect, motivation, benchmark validity, or Core capability.

## Receipt integrity status (2026-12-02)

- Frozen scientific capability gates, thresholds, estimands, statistical methods, split rules, and historical results remain unchanged. The owner/admin-directed authorship and provenance contract for future formal confirmation receipts is additive process integrity, distinct from the scientific gates; it neither replaces nor extends a gate and does not retroactively relabel any result.
- Future formal receipts must bind exact source/cleanliness, protocol, configuration, data/splits, runtime/software record, result, and review identity/verdict. No worker-created trust anchor is accepted; hashes prove content identity only. A reviewer signature is not hardware attestation, and no TPM/TEE measurement chain is currently established.
- Formal receipt guard `t_f0ba3c91` remains historically **Blocked**. That record does not block separately authorized exploratory work satisfying its bounded controls; no receipt verifier or trust root is implemented by the documentation.

## Stage evidence (bounded scope only)

- M0/M1: project scaffold and deterministic delayed-association harness exist; see roadmap and tests.
- M2: five-seed trainable GRU synthetic baseline recorded. It is a narrow episodic classifier, not general cognition; GTX 1070 Ti/CUDA is unverified.
- M3: online fast-weight plasticity and several narrow synthetic experiments exist. Some task-specific gates passed; required affect/motivation/personality/task-generalization and original conjunctive M3 acceptance remain open. Preserve original gates and failed results.
- M4: replay/EWC/checkpoint prototype and two-task synthetic evidence exist. Optimizer/task-cursor resumption, schema migration, full audit logging, and production governance are not established.
- M5: local bounded protocol/policy contract only; no deployed authenticated Gateway or tool executor. Trusted identity and actual authorization boundary remain unverified.
- M6: bounded Linux fork runner only; not a sandbox and does not isolate network/filesystem privileges. Structural topology evolution is deferred. Actual OS isolation and negative tests remain required.
- Runtime/hardware: historical experiments were run on CPU with Python 3.11.15 and PyTorch 2.14.1+cpu; the current session checkout reports no compatible Torch install in the R2 environment, and GPU was not tested.

## Kanban snapshot

Board `lyacore` listed 13 tasks: 7 Done, 4 Todo, 1 Blocked, 1 Archived. Relevant tasks:

- `t_5968cbc6` M3-R2: Done, failed validity gates, no training.
- `t_c96b6bbf` M3-R1: Done within scope.
- `t_630f5fbd` overall integration/final acceptance: Todo; latest recorded summary says acceptance gates remain unmet, no final HTML/URL, no commit/push.
- `t_ebb85cd6` preliminary integration: Blocked pending M3 handoff/ownership; no repository edits.
- `t_952c941a`, `t_969d0d2f`, `t_fed07d3a`: Todo review/revalidation/release children.
- Other M2–M6 milestone cards are marked Done within their scoped task records, but that status does not override the explicit unresolved research/security gates.

Historical task comments include dated operational constraints about not touching other workers' worktrees. Those constraints must be rechecked against current board events before any dispatch or integration; do not assume an old run is active or reuse a stale checkout.

## Immediate next actions

1. Independently review this charter/state/roadmap documentation change.
2. Treat M3-R2 redesign as a new bounded research iteration: start from the valid benchmark specification, state/history model, objective-vector math, and exhaustive oracle; test all validity gates before neural training. Preserve the failed R2 artifacts and do not reuse its invalid benchmark as evidence.
3. Re-read original M3 formal gates and full result artifacts; do not alter them. Then assign exclusive file ownership and use a new isolated worktree/task for any implementation.
4. Keep M3 affect/motivation/personality and task-family-generalization claims open until their original gates pass with required evidence.
5. Only after appropriate M3 evidence is frozen and handed off, resume integration and independent review of M4–M6. Address actual identity, least privilege, filesystem/network isolation, bounded execution, negative tests, persistence recovery, and hardware verification as separate evidence gates.
6. Do not integrate research implementation, deploy functionality, or claim acceptance while any applicable gate remains unmet. Documentation updates that accurately record failed gates may be committed under normal review and repository authorization. Follow project/owner authorization for any external release or irreversible operation.

## Status vocabulary

Use `Implemented`, `Tested`, `Exploratory`, `Confirmed`, `Verified`, `Blocked`, and `Not Implemented` as defined in `docs/RESEARCH_CHARTER.md`. Report exact artifacts, commands, outcomes, and limitations. Update this snapshot only after re-reading live sources; preserve prior reports and raw evidence.
