# LYACore Project State

Snapshot date: 2026-12-03 (CST). This is a dated, evidence-indexed handoff, not a claim of completion. Re-check repository, worktrees, Kanban, experiments, and runtime before making future decisions.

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

- Current fetched `origin/main` is `199416a13582ec038c3907d7ba9ebed636089667` (`docs: integrate LYACore authorization and trust policy`). The shared checkout was still at `99ad68c78e871ea94c95025631ef0a955e9ca10e`, one commit behind, when this snapshot was prepared.
- The shared checkout contains pre-existing untracked `tests/test_m3_reference.py` and `.worktrees/`; both were left untouched. Numerous Kanban worktrees exist; do not edit or reuse siblings. The SLM route documentation is isolated in `/mnt/data/code/project/StrawCoding/LinYuAn/.worktrees/slm-core-route-20261203` on branch `docs/slm-core-route-20261203` based on `origin/main`.

## Latest directly verified research outcome

- M3-R1 task `t_c96b6bbf` is Done within its stated scope; this does not mean M3 is verified.
- M3-R2 task `t_5968cbc6` is Done as a fail-closed stop report. Its recorded gates (a) exact oracle vs enumeration, (b) profile-specific optimal behavior, (c) multiple nondominated policies/no universal fixed policy, (d) high/low value-of-information contrast, and (e) causal delayed-history/dynamic-shift validation all failed. Gate (f) had only a local reward-semantics check. Its prototype covered six fixed sequential policies and did not implement the required dynamic history-dependent policy-tree protocol. One exploratory Core/neural study was conditionally authorized only if the benchmark validity gates passed; because gates (a)–(e) failed, that authorization condition was not met and no Core/neural training was executed.
- M3-R2 focused tests: 11/11 passed; R1 reference tests: 10/10 passed; compile/py_compile/diff-check passed. Full unittest suite: 139 run, 62 skipped, 3 import errors due to missing PyTorch; suite failed. The report and raw ZIP were attached and byte-checked by that task; its independent review cycle 3 passed only the accuracy/traceability of the stop report, not benchmark validity.
- M3 and M3–M6 remain unverified. Do not promote R2, its report, or its Done status into evidence of personality, affect, motivation, benchmark validity, or Core capability.

## Receipt integrity status (2026-12-02)

- Frozen scientific capability gates, thresholds, estimands, statistical methods, split rules, and historical results remain unchanged. The owner/admin-directed authorship and provenance contract for future formal confirmation receipts is additive process integrity, distinct from the scientific gates; it neither replaces nor extends a gate and does not retroactively relabel any result.
- Future formal receipts must bind exact source/cleanliness, protocol, configuration, data/splits, runtime/software record, result, and review identity/verdict. No worker-created trust anchor is accepted; hashes prove content identity only. A reviewer signature is not hardware attestation, and no TPM/TEE measurement chain is currently established.
- Formal receipt guard `t_f0ba3c91` remains historically **Blocked**. That record does not block separately authorized exploratory work satisfying its bounded controls; no receipt verifier or trust root is implemented by the documentation.

## 2026-12-03 exploratory execution outcomes (non-confirmatory)

- `t_ede6f770` attempted a separately authorized delayed-feedback Exploratory run: 2 seeds and 2,048 optimizer steps were executed. Subsequent independent review found the frozen global observable-signature gate had failed: within-split duplicate signatures were 1,989 in training and 954 in held-out data. The run is therefore **protocol-conformance FAIL / nonconforming Exploratory evidence**, not a valid pilot, not a Confirmation, and not M3 evidence. Preserve its raw/protocol/report and post-run guard correction; do not retroactively repair, relabel, or retrain on the same protocol/data.
- `t_57ce61a0` stopped before training at 0 optimizer steps because the selected image was Python 3.12.15 without PyTorch, not the specified Python 3.11.15/PyTorch 2.14.1 CPU runtime. `t_8cf15db3` stopped at 0 optimizer steps because its invocation was root with full capabilities, reachable network, missing resource caps, and no Torch. Both remain blocked; no substitute isolation is implied.
- These outcomes do not change the original frozen M3 gates, do not make the failed M3-R2 benchmark valid, and do not invalidate or satisfy unrelated historical evidence. The new SLM route has no implementation, model run, or validated capability result yet.
- Current supervisor host probe: Linux 6.8.0-124-generic, 12 logical CPUs; `nvidia-smi` is unavailable. This host cannot provide GTX 1070 Ti measurements. It is not evidence about the separate target GPU's availability or compatibility.

## SLM-based Cognitive Core route (owner direction, 2026-12-03)

- Added as a separate proposed research track in `docs/architecture/slm-cognitive-core-research.md`, with roadmap and acceptance-matrix entries. Candidate order: SmolLM2-135M Base, SmolLM2-360M Base, Qwen3-0.6B-Base.
- Intended architecture consumes pretrained hidden representations with the LM head removed/bypassed for Core decisions and integrates Core-owned memory, learnable affect/appraisal, motivation/goals, personality-conditioned attention/arbitration, event-fast plasticity, and bounded slow learning.
- No SLM implementation or training has been performed by this documentation change. Phase 0 must pin model/revision/license and establish exact hidden-state load, CPU/resource feasibility, and task-specific sandbox/isolation before any optimizer step.
- Comparison design preserves existing GRU results and separates capacity-matched random Transformer, frozen pretrained, LoRA, dynamic event plasticity, and persistent slow learning. This track does not replace, amend, or satisfy original M3 gates.

## Stage evidence (bounded scope only)

- M0/M1: project scaffold and deterministic delayed-association harness exist; see roadmap and tests.
- M2: five-seed trainable GRU synthetic baseline recorded. It is a narrow episodic classifier, not general cognition; GTX 1070 Ti/CUDA is unverified.
- M3: online fast-weight plasticity and several narrow synthetic experiments exist. Some task-specific gates passed; required affect/motivation/personality/task-generalization and original conjunctive M3 acceptance remain open. Preserve original gates and failed results.
- M4: replay/EWC/checkpoint prototype and two-task synthetic evidence exist. Optimizer/task-cursor resumption, schema migration, full audit logging, and production governance are not established.
- M5: local bounded protocol/policy contract only; no deployed authenticated Gateway or tool executor. Trusted identity and actual authorization boundary remain unverified.
- M6: bounded Linux fork runner only; not a sandbox and does not isolate network/filesystem privileges. Structural topology evolution is deferred. Actual OS isolation and negative tests remain required.
- Runtime/hardware: historical experiments were run on CPU with Python 3.11.15 and PyTorch 2.14.1+cpu; the current session checkout reports no compatible Torch install in the R2 environment, and GPU was not tested.

## Kanban snapshot and current research handoff

Live board `lyacore` contains numerous historical and active/blocked tasks; current results must be checked per task rather than summarized by task counts. Relevant tasks:

- `t_5968cbc6` M3-R2: Done as a fail-closed stop report; benchmark validity gates failed, no training.
- `t_ede6f770` delayed-feedback neural study: blocked after a nonconforming 2,048-step run; frozen signature gate failed, as detailed above.
- `t_57ce61a0` delayed-feedback study and `t_8cf15db3` goal-switching study: blocked before training at zero optimizer steps due runtime/isolation failures.
- `t_630f5fbd` overall integration/final acceptance remains Todo; `t_ebb85cd6` preliminary integration remains Blocked. Neither is project completion.
- Existing SLM route is documented in the isolated worktree. Phase 0 feasibility task `t_20ab822b` was just re-read on 2026-12-03 15:08 and is **running** as run 63 in `/mnt/data/code/project/StrawCoding/LinYuAn/.worktrees/t_20ab822b` (`wt/lyacore-slm-phase0-20261203`); no feasibility report/result is available yet.

Historical task comments include constraints about not touching other workers' worktrees. Recheck current board events before any dispatch or integration; do not assume an old run is active or reuse a stale checkout.

## Immediate next actions

1. Resolve the independent-review findings on the SLM route and complete review of the exact updated documentation diff before integrating it.
2. Await Phase 0 feasibility task `t_20ab822b` (run 63, currently running) for exact Base model revision/license/artifact facts, hidden-state-only execution-path plan, CPU/runtime feasibility, and task-specific sandbox/isolation assessment. That task prohibits model downloads, installation, model execution, data generation, optimizer steps, and GPU training; it does not authorize implementation or training.
3. Preserve `t_ede6f770` as a nonconforming run; do not retrain or reinterpret it. Preserve the 0-step runtime blockers in `t_57ce61a0` and `t_8cf15db3`; any remediation requires fresh task-specific isolation/protocol checks and must not reuse failed data.
4. Keep the original M3 gates and all historical results unchanged. Continue the original GRU/M3 validity work separately; do not make SLM results a substitute.
5. Do not integrate SLM implementation, deploy functionality, or claim acceptance while applicable data, provenance, isolation, scientific, independent-review, or hardware gates remain unmet.

## Status vocabulary

Use `Implemented`, `Tested`, `Exploratory`, `Confirmed`, `Verified`, `Blocked`, and `Not Implemented` as defined in `docs/RESEARCH_CHARTER.md`. Report exact artifacts, commands, outcomes, and limitations. Update this snapshot only after re-reading live sources; preserve prior reports and raw evidence.

## 2026-12-05 integration review addendum

Added by task `t_969d0d2f` to correct stale snapshot items above without rewriting the dated 2026-12-03 record. Live state must still be re-read from the board and Git before any decision.

- Repository: integration head `main` `0cfa358` (the 2026-12-03 `origin/main` snapshot `199416a` above is superseded). Shared checkout note: the untracked `tests/test_m3_reference.py` mentioned above is not part of this repository's integrated scope and was not copied or edited.
- M3-R2 task IDs (both verified on the live board): `t_5968cbc6` is the parent (Done, fail-closed stop; gates (a)–(e) failed, gate (f) local check only). `t_4ddeca45` is its follow-up (blocked; v2 benchmark Gate A failed, fail-closed, no training). These are two tasks, not a conflict.
- Whole-project integration: `t_ebb85cd6` produced a preliminary local acceptance at `0cfa358` (unit tests and README reproduction; that task triggered no new remote CI, existing run `47055985880` on `0cfa358` succeeded). The independent review `t_952c941a` found a frozen-artifact provenance gap (H1). Per `docs/reviews/integration-review-disposition-2026-12-05.md`, the acceptance gate is NOT passed. Delivery is stopped pending an owner decision.
- M3 remains unverified; no Core/neural training was run in this task. No commit or push was made by this task.

## 2026-12-29 supervision handoff and reconciliation

- Hermes agents and the `lyacore` Kanban board were stopped on 2026-12-08/10 and archived at `/mnt/data/封存/agents-shutdown-20261210/`. References above to the "live board" are historical. Supervision is now a Claude Code session; the repository and worktrees are the state source.
- M3 confirmatory v3 **ran and failed** (see `docs/EXPERIMENTS.md`). This supersedes "gates remain open" wording: the gates were evaluated on that protocol and not met.
- `docs/protocols/m3_confirmatory_v3.md` states M4–M6 implementation is gated on M3 acceptance. New M4–M6 work therefore waits for an owner decision. Isolation infrastructure required by the Exploratory policy is not M6 acceptance.
- Branches `wt/*` and refs `refs/hermes/archive/*` named below exist only in the local repository on this host.
- Unmerged branches: `wt/t_c96b6bbf` (do not merge wholesale: would overwrite the source hashed by the v3 confirmation); `wt/lyacore-readonly-guard` (last review FAIL, bypassable; not merged).
- Preserve ref `refs/hermes/archive/t_out_cap_20261205` (bounded `/out` work, review NOT PASS, awaiting owner acceptance).

## 2026-12-29 SLM Phase 0/1 and sandbox runner

`scripts/isolated_run.py` (offline, read-only, capped container; not M6 acceptance) with negative tests in `tests/test_isolated_runner.py`, skipped where the image is absent, so CI success is not isolation evidence. SLM Phase 0 load path measured. Phase 1 ran once: see `docs/experiments/slm_phase1_20261229/README.md`. Statements above that no SLM model was downloaded or run are historical.

## 2026-12-29 stage close

- Learnability control: not shown learnable (GRU 0.779–0.888 test at 65,536 examples, threshold 0.90); line stopped. `docs/experiments/slm_learnability_20261229/`.
- Delayed-feedback exact micro-environment copied into `main` with its tests (single-objective reveal/hide reference study; does not establish M3-R2 validity). No multi-objective redesign was attempted: the finite-history family used its three cycles.
- Stage report (Traditional Chinese): `docs/reports/stage-close-20261229.html`. The project is **not** complete under Charter §15.
- Open owner decisions: (1) M4–M6 engineering while M3 is failed; (2) bounded tmpfs `/out` for goal-switching; (3) H1 disposition; (4) whether to authorise a new M3/M3-R2 protocol.
