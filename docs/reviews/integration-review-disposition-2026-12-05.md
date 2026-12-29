# Integration review disposition (2026-12-05)

Scope: disposition of every finding from the independent review of the integrated `main` head `0cfa358` (review task `t_952c941a`, preliminary integration `t_ebb85cd6`), plus the re-verification pass in task `t_969d0d2f`. This file records what was changed, what was not changed and why. It does not alter any frozen experiment protocol, gate, threshold, statistical method, raw result, or historical status.

Status of this document's conclusion: **acceptance gate NOT passed.** Delivery is stopped on gate 4 (frozen artifact provenance). M3 and M3–M6 remain unverified. No commit or push was made by that task as of 2026-12-05.

## 1. Acceptance gates re-run in this task

| Gate | Command (run from worktree `t_969d0d2f`, HEAD `0cfa358`) | Result |
|---|---|---|
| 1. Unit tests | `PYTHONPATH=src /mnt/data/code/project/StrawCoding/LinYuAn/.venv/bin/python -m unittest discover -s tests` | PASS: Ran 123 tests, OK, exit 0. Python 3.14.4, torch 2.14.1+cpu, numpy 2.5.5 |
| 2. README reproduction (a) | `… -m lyacore.benchmarks.delayed_association --episodes 200 --vocab-size 16 --num-pairs 8 --max-delay 12 --seed 2026` | PASS: exit 0 |
| 2. README reproduction (b) | `… -m lyacore.neural.associative_rnn --train-count 256 --test-count 128 --vocab-size 8 --num-pairs 4 --max-delay 6 --hidden-size 32 --epochs 12 --seed 2026 --device cpu` | PASS: exit 0; 28/128 = 0.21875, matches `docs/EXPERIMENTS.md` (0.219) |
| 3. Compile | `py_compile` on all `git ls-files '*.py'` | PASS |
| 3. Whitespace | `git diff --check` | PASS |
| 4. Frozen artifact provenance | SHA-256 of recorded source/runner files vs. git history and all worktrees | **FAIL** (see H1 below) |
| 5. Secrets / scope | `git status`, tracked-file scan for secrets/.env/weights | See section 4 |
| 6. GPU | `torch.cuda.is_available()` and `nvidia-smi` | CUDA unavailable on this host (`nvidia-smi` not installed; torch reports `False`). GPU gate not executed |
| 7. Remote CI | No remote CI run was triggered (no push allowed) | NOT EXECUTED |

Notes: the README reproduction command (b) and the unit suite were executed in the worktree. Run logs were written to the Hermes scratch directory, not the repo.

## 2. Finding-by-finding disposition

### H1 (high) — frozen artifact source SHA-256 not reproducible from HEAD

Verified facts (SHA-256, first 12 hex digits):

| Recorded where | Recorded hash | Found in git/worktrees? |
|---|---|---|
| `plasticity.py`, v1 confirm, v1 replay, EXPERIMENTS:201 | `2d331575…` | YES: commit `353c6fc` (`git show 353c6fc:src/lyacore/neural/plasticity.py`). Not HEAD |
| `plasticity.py`, v2 motivation (`m3_task_family_2200_2219_v2.json`, EXPERIMENTS:178,243) | `9ce97d417034…` (dirty tree, `96535d7-dirty-src9ce97…`) | NO: not in any commit, any worktree file, or dangling blob checked |
| `feedback_transfer.py`, v1 confirm JSON (replay JSON lists it only as the original source), EXPERIMENTS:201 | `58a923c0…` | NO: `353c6fc` = `9cd9e9de…`; `a6f85d9` and HEAD = `4a3dd824…`; `69af19e` = `4387a0f3…` |
| runner `run_m3_feedback_transfer_confirm.py`, v1 confirm JSON, EXPERIMENTS:201 | `a9487d9d…` | NO: `353c6fc` and HEAD = `7f88dd49…` |
| runner `run_m3_v2_motivation_confirm.py`, EXPERIMENTS:178 | `5c667297…` | YES: HEAD `scripts/run_m3_v2_motivation_confirm.py` matches (identical in 353c6fc) |
| `plasticity.py` at HEAD | — | `780b33a7…` (changed architecture since 2d331575) |
| `plasticity.py` at `t_c96b6bbf` / `t_5968cbc6` worktrees | — | `ecfd5d9c…` (neither 9ce97d nor 2d331575) |

Consequences:
- The v2 result (`m3_task_family_2200_2219_v2.json`) cannot be regenerated from any commit or worktree in this repository: the source it records (`9ce97d…`) does not exist in recoverable form. The runner also hardcodes `REPO = …/.worktrees/t_c96b6bbf`, whose `plasticity.py` is `ecfd5d…`, so re-running it would not reproduce the recorded source hash either.
- The v1 confirmation cites a `feedback_transfer.py` and runner that do not match any recoverable commit; only its `plasticity.py` link (`353c6fc`) is reproducible. (Corrected 2026-12-29: the weight replay's own `feedback_transfer.py` is recoverable; see section 6.)
- The v1 JSON's artifact-level hash checks from `t_ebb85cd6` (`7d6a841a…` and `136b3176…`) confirm the stored files are unchanged; they do not establish that the source that produced them is recoverable.

Disposition: **not fixed; gate remains open.** Reasons:
- Recovering `9ce97d…` is impossible from the repository state. Fabricating a source snapshot, or editing the recorded hashes, would falsify provenance.
- Rerunning the v2 or v1 experiments to regenerate artifacts would create new results, which the frozen protocol forbids (no confirmation v2; frozen results must not be altered).
- Changing `scripts/run_m3_v2_motivation_confirm.py` (to fix its hardcoded `REPO`) would change its SHA-256 and break the frozen launch-provenance record. The hardcoded path is therefore documented as a known limitation rather than edited.
- The remedy requires an owner decision (see section 5).

Partial remediation applied in this task (documentation only, no frozen result, hash, or runner edited):
- `docs/EXPERIMENTS.md` gained a provenance appendix (section "Integration review provenance addendum (2026-12-05)") listing the reproduction command for each reproducible hash and the unrecoverable hashes above.
- The launch command in the v2 provenance paragraph was annotated to point to the repository copy (superseded 2026-12-29: the frozen paragraph was restored and the note moved to the addendum) `scripts/run_m3_v2_motivation_confirm.py` (SHA-256 `5c667297…`, verified identical). The original sentence is kept, with a correction note, because the scratch path it cited no longer exists (this also closes L-3).

### M-a (medium) — M3-R2 task ID conflict

Verified on the live board (`kanban_show`):
- `t_5968cbc6` (parent, `done`, fail-closed stop report): gates (a)–(e) failed; no training.
- `t_4ddeca45` (follow-up, child of `t_5968cbc6`, `blocked`): v2 benchmark Gate A failed, fail-closed; a later review returned FAIL on the process. A corrective run `t_d3d3556b` was created by the supervisor.

These are two different tasks, not a conflict: the parent handoff's "t_4ddeca45 Gate A failure" is correct, while the docs cite only the parent `t_5968cbc6`. Disposition: **fixed** by adding both IDs with their roles to `docs/ACCEPTANCE_MATRIX.md` and `docs/PROJECT_STATE.md` (addendum).

### M-b (medium) — stale status snapshots

Disposition: **fixed** for `docs/ACCEPTANCE_MATRIX.md` (whole-project row) and `docs/PROJECT_STATE.md` via a dated addendum. The original dated snapshot text (2026-12-01/03) is preserved as history. The addendum states that `t_ebb85cd6` is a preliminary integration (local CI-equivalent acceptance at `0cfa358`), and that live Kanban status must be read from the board, not from these docs.

### L-1 (low) — README "Five-seed M3" wording

Disposition: **fixed.** README now lists the M3 synthetic result scope as 5-seed pilots, 10-seed (2060–2069) and 20-seed (3600–3619, 2200–2219) runs, consistent with `docs/roadmap.md`.

### L-2 (low) — "Event-level plasticity (M3 subclaim) Supported"

Disposition: **fixed.** The row is qualified as narrow-scope support for a subclaim; the row states explicitly that M3 acceptance is not established.

### L-3 (low) — launch command points to missing scratch path

Disposition: **fixed** (see H1 partial remediation).

### L-4 (low) — untracked `tests/test_m3_reference.py` referenced in PROJECT_STATE

Disposition: **clarified.** The shared-checkout file is an untracked draft outside the integrated scope; a different, 84-line version is tracked on branch `wt/t_c96b6bbf`. The addendum in `docs/PROJECT_STATE.md` notes that the file is outside the integrated scope (the 84-line branch version is recorded here only). No file was created or copied from the shared checkout.

### L-5 (low) — ~17 MB of JSON result files in the repo; v3 runner default output outside repo

Disposition: **not changed.** The files are the frozen raw results; moving or compressing them would alter the artifact chain. The v3 runner default output location is documented design. Recorded here as a repository-size limitation.

## 3. Items not fixed and why (summary)

| ID | Reason not fixed |
|---|---|
| H1 | Source for `9ce97d…` unrecoverable; v1 feedback/runner sources unrecoverable; fixing needs owner decision (section 5). Runner edit would break frozen hash |
| L-5 | Frozen raw results must not be moved or altered |

## 4. Secret, scope and data checks

- `git ls-files` shows no tracked `.env`, `.pt`, `.pth`, `.safetensors`, `.ckpt`, `.bin`, or `.onnx` files.
- `git grep` for private-key blocks, `sk-…`/`AKIA…` key shapes, and credential keywords finds only documentation prose and the `secrets.token_urlsafe` call in `src/lyacore/protocol.py` (approval token generation; code, not a secret). No secret found in JSON results.
- No raw user data was introduced; changes in this task are documentation only.
- Scope: changes are confined to this worktree (`/mnt/data/code/project/StrawCoding/LinYuAn/.worktrees/t_969d0d2f`, branch `wt/t_969d0d2f`). No sibling worktree or shared checkout file was edited.
- Nothing was committed or pushed.

## 5. Decision required from the owner before acceptance

1. H1: choose one of: (a) accept the M3 frozen artifacts as historical, non-regenerable evidence, documented as such, with M3 remaining unverified; or (b) authorize a separately scoped task to archive the exact legacy sources. Reconstructing `9ce97d…` is not possible from this repository.
2. Authorize the integration decision for the `wt/t_c96b6bbf` / `d4bc645` lineage (not in `main`, 63 files).
3. Remote CI is not run; authorize a push to a non-main branch if remote CI evidence is required.
4. GPU/CUDA (GTX 1070 Ti) validation is not possible on this host; remains a limitation.

## 6. Corrections appended 2026-12-29 (Claude Code session, Opus review)

- The replay artifact's own `feedback_transfer.py` is `9cd9e9de…` (recoverable from `353c6fc`); `58a923c0…` / `a9487d9d…` belong to the original confirmation only. The replay driver `21fbd79b…` was not found.
- Statements above that there was "no remote CI" mean that the 2026-12-05 task triggered none. `0cfa358` has a successful run `47055985880`.
- The frozen v2 launch paragraph in `docs/EXPERIMENTS.md` was restored verbatim; the path correction lives in the addendum only.
- H1 disposition: **Supervisor provisionally** treats the affected artifacts as historical, non-regenerable evidence (option (a)). The owner has not decided. The acceptance gate remains NOT passed.
