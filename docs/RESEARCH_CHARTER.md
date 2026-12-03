# LYACore Project Research Charter

Status: governing research and engineering charter, authorized by the project owner on 2026-12-01. This charter preserves the project's highest-level goals and claim limits; repository requirements, current measured evidence, and explicit user decisions remain authoritative for their respective scopes.

## 1. Mission and claim boundary

LYACore investigates an Autonomous Neuroplastic Cognitive Architecture: a functional computational model of persistent cognition, learning, affect-like representations, motivation, memory, metacognition, goal formation, and structural adaptation. It does not seek to reproduce biological neural tissue. Functional behavior is not proof of subjective consciousness, human-equivalent cognition, or sentience. All psychological labels refer to operational computational proxies unless independently validated otherwise.

The project goal is an independently executable cognitive Core, not an LLM persona, prompt, emotion meter, or memory wrapper. A small pretrained language model may be evaluated as an internal neural representation/backbone inside the Core; this is distinct from an external LLM/Gateway and does not itself establish Core cognition. The Core must ultimately own high-level cognition, goal formation, affective state changes, value judgments, personality evolution, and action selection. Language-model fluency is never evidence that the Core performed the reasoning.

## 2. Core / LLM separation

The Core is the sole high-level cognitive and decision-making主体. It may reason in latent or structured representations without natural-language inner monologue. Its internal neural substrate may be randomly initialized or use a pinned pretrained model, including a small pretrained Transformer whose LM head is removed/bypassed for Core decisions. An optional, replaceable external LLM/Gateway remains limited to language I/O translation, Core-output verbalization, external search/data transformation, and execution of explicitly authorized Core-originated tool requests. Tool results return as provenance-bearing observations. The external Gateway/LLM must not generate Core thoughts, choose its goals or emotions, determine its high-level decisions, or directly mutate its persistent identity, weights, or permissions. A prompt/persona wrapper around an ordinary language model is not a LYACore cognitive architecture.

Core and Gateway should support synchronous and asynchronous multi-turn communication. Intermediate representations and trainable adapters are research directions, not assumptions. Replacing the LLM must not reset Core identity, learned parameters, memory, or cognitive state.

## 3. Plastic psychological initialization

Users may set initial personality, affective tendencies, motivations, and foundational value preferences at initialization. These are priors, not immutable rules. The Core should be able to change personality, values, interests, motivations, goals, cognitive preferences, module weights, learning rates, and learning strategies through experience and learning. No psychological parameter is permanently locked by initialization.

OS permissions, authorization, resource ceilings, privacy/data governance, shutdown, and isolation are engineering controls outside the learned policy and cannot be autonomously removed.

## 4. Functional architecture hypotheses

The following are capability requirements, not a fixed class decomposition, topology, or model size. Research may combine, split, or replace modules when evidence supports doing so:

- Cognitive processes: logic, causal inference, abstraction, problem solving, and multi-step reasoning.
- Personality/value representation: persistent preferences that can influence attention, appraisal, affect, motivation, memory retrieval, cognitive arbitration, action distributions, and final decisions.
- Affect/appraisal: learned basic and complex computational affect representations; do not reduce all affect to fixed formulas or predetermined behavior mappings.
- Motivation: learned formation, selection, maintenance, competition, and revision of internal goals; a fixed intrinsic-reward coefficient alone is not autonomous motivation.
- World model: environment/state representation, causal relationships, and candidate-future prediction.
- Self-model: identity, history, self-location, and internal-state representation.
- Metacognition: functional evaluation, prediction-error handling, strategy/learning regulation, and resource allocation; human-style self-doubt is not required.
- Attention and memory: learned information selection, retrieval, association, and cognitive-resource allocation.
- Decision integration: learned interactions and dynamic arbitration, not merely concatenating module values and labeling the result integrated.
- Pretrained-backbone route: compare a frozen or parameter-efficiently adapted pretrained Transformer hidden-state backbone plus Core-owned cognition/plasticity modules against preserved GRU and capacity-matched randomly initialized Transformer baselines. Pretraining contribution, event-local plasticity, and persistent slow learning must be separately identified; see `docs/architecture/slm-cognitive-core-research.md`.

Personality must have causal, measurable effects on relevant intermediate pathways and final action distributions. Matched interventions must hold context, environment, history, checkpoint, and randomness fixed while changing only the personality treatment. Different profiles need not have one universally correct answer; effects must remain reasonable and must not be exaggerated to manufacture evidence. All traits remain learnable over time.

## 5. Neuroplasticity and learning

Maintain explicit distinctions among (1) transient neural activation/state, (2) fast/event-local plastic weights, and (3) persistent slow model parameters. Each cognitive event creates an opportunity for a learned controller to decide whether to update, which parameters to affect, and by how much; every event need not update every parameter.

Online and continual learning, differentiable plasticity, meta-learning, Hebbian/self-supervised/reinforcement/multi-objective learning, replay, and neuroevolution are candidate methods, not mandatory checkboxes. Select methods using mathematical justification, primary research, valid benchmarks, and actual results. Structural adaptation must be resource bounded, versioned, snapshot-protected, and recoverable. Parameter movement, loss reduction, a passing test, or module existence alone does not prove a cognitive capability.

## 6. Autonomy and persistence

The eventual Core should operate as a long-lived process. A runtime loop may provide bounded compute opportunities, but must not prescribe thought content, goals, or behavior through fixed schedules or random events. The learned Core policy must determine whether and when to think, what to attend to, continue or switch goals, consolidate memory, request tools, idle, or initiate an authorized interaction. Stochastic policy sampling is permitted only when conditioned on learnable state.

Do not optimize for user dependence, interaction volume, response frequency, or time-online. Preserve a reliable external stop mechanism and enforce budgets independently of Core policy.

## 7. Memory and data governance

Distinguish immutable-by-learning raw event records from mutable cognitive memory. Natural forgetting/reorganization may change what the Core actively retrieves, but must not silently delete raw records. Users retain access, export, privacy, and deletion rights. Raw-event retention is not automatically indefinite: actual consent, access control, retention duration, deletion, and exported-copy governance must be explicit and secure.

Study replay, consolidation, catastrophic forgetting, long-term weight consolidation, and autobiographical memory. Mark replayed/generated experiences as simulated and never confuse them with actual events. Preserve provenance between observations, tool results, actions, and learned updates.

## 8. Research lifecycle and benchmark validity

Authorization and evidence handling are tiered by `docs/policies/authorization-and-review-receipts.md`. The Supervisor may authorize and conduct ordinary research/engineering work within the authority, scope, and budgets already delegated under §13; reserved decisions remain Owner-only. The Owner's 2026-12-02 decision separately authorizes a bounded class of synthetic exploratory training before formal validity gates, subject to the explicit isolation, resource, data-separation, review, and claim controls in the policy. This is not a requirement for fresh case-by-case Owner approval of every ordinary task, nor does it waive reserved decisions. Exploratory work cannot satisfy or waive Confirmation gates. Confirmation retains the original frozen scientific gates and preregistration. Owner-directed authorship/provenance controls for future formal receipts are additive process-integrity prerequisites, separate from those scientific gates; they neither extend/replace a frozen gate nor retroactively relabel historical results. Production requires verified confirmation plus actual safety, identity, isolation, governance, and operational acceptance. The policy addendum does not amend any formal gate or historical outcome.

Every research phase follows:

Research question → literature review → mathematical operationalization → construct/benchmark-validity checks → baselines → candidate design → bounded exploratory pilot → root-cause analysis → frozen confirmation protocol → confirmation → independent review → evidence-scoped conclusion → next phase.

Before model training, validate that the benchmark measures the claimed capability. Consider exact or bounded oracles, random and heuristic baselines, value-of-information policies, frozen weights, and matched ablations (no affect, motivation, personality, cross-module coupling, or other relevant components). Keep training/evaluation conditions fair and use disjoint data/seeds where required. A construct may not improve every task's accuracy; match outcome metrics to the hypothesis without disguising negative results.

Existing formal gates, thresholds, estimands, statistical methods, and conjunctive rules are immutable unless the owner explicitly approves a change. If evidence shows a gate is invalid, preserve its result, document the validity evidence and proposed alternative, and request owner approval before replacement. Never select reward or benchmark changes merely to favor the full model.

Exploratory results and confirmation results are distinct. Freeze code revision, model, hyperparameters, losses/rewards, data, splits, seeds, baselines, ablations, statistics, and thresholds before confirmation. Preserve initial/final weights, relevant optimizer and neural state, raw observations/outcomes, training traces, hashes, manifests, environment, and exact reproduction commands. Never overwrite failures or revise thresholds after seeing confirmation outcomes.

## 9. Failure, budgets, and stop rules

For each bounded research cycle, record hypothesis, resource/time budget, expected evidence, and stop condition. Diagnose failures using evidence: benchmark validity, objective/reward specification, signal, expressivity, gradient conflict, negative transfer, data distribution, optimization, module coupling, statistical power, implementation, or hardware/runtime. A failed pilot motivates a specific next hypothesis, not blind repeated tuning. Multiple bounded rounds are allowed when evidence warrants them; resource limits and stopping criteria remain mandatory. If evidence stays inconclusive, report infeasibility, alternatives, and concrete blockers without manufacturing work.

## 10. Security and engineering stability

Enforce service identity/authentication, per-tool authorization, OS privilege separation, filesystem/network controls, CPU/RAM/GPU budgets, shutdown, non-finite-value handling, snapshot integrity, version rollback, and data governance independently of learned psychology. Do not call same-UID forks, Python object boundaries, or RLIMIT alone a complete sandbox. M5/M6 security claims require actual isolation and negative tests that demonstrate denied access and bounded failure behavior.

## 11. Research supervision and agents

The Supervisor maintains the project-wide evidence state, decomposes research questions into Kanban tasks with dependencies, specifies file ownership and isolated Git worktrees, prevents conflicting parallel edits, checks real worker outputs, coordinates integration, and schedules independent review. A worker's task completion is not project completion. Every worker receives the relevant charter, scope, current evidence, and acceptance gates before work.

Use Research, Model, Experiment, Engineering, Security, and Independent Reviewer roles as needed and within available tools/resources. Never treat a worker's self-report as verified evidence. Independent reviewers examine the exact artifacts and code, not only the implementer's conclusions.

## 12. Current known evidence and immediate research priority

The latest handoff and live research-task outcomes are summarized in `docs/PROJECT_STATE.md`; current measurements and historical protocols remain in `docs/EXPERIMENTS.md` and their immutable artifacts. In particular, M3-R2 task `t_5968cbc6` stopped before neural training because its Phase 1 validity gates (a)–(e) failed; it is not evidence that the proposed multi-objective benchmark is valid. The 2026-12-03 delayed-feedback exploratory run recorded optimizer steps but failed its frozen signature-conformance gate and remains a preserved nonconforming result; separate runs were correctly blocked before training when their runtime gates failed. M3 and M3–M6 are not verified. The SLM route is a separate proposed research track and cannot repair or replace these results or any M3 gate.

Subject to existing gates and preserved evidence, pursue two explicitly separate research tracks: (A) continue corrective/validity work for the original GRU/M3–M6 line without changing its historical outcomes; (B) establish the SLM-based Core route in `docs/architecture/slm-cognitive-core-research.md`, beginning with pinned-model and safe-runtime feasibility, then controlled pretrained-vs-random representation attribution, Core-module integration, fast/slow plasticity, transfer, and independent review. The SLM route may inform future architecture selection but cannot replace the GRU baseline, satisfy/waive M3 gates, or be called Confirmed/Verified based on exploratory results. Reorder by evidence and dependencies, not by a promise of completion.

## 13. Decision authority and reserved decisions

The project owner retains project ownership and authority over the final research direction. The Supervisor is authorized to make ordinary research, model, engineering, experiment, work decomposition, and within-existing-permission version-control decisions within the existing delegated scope and budgets. Owner authorization is still required to change the mission, collapse the Core/LLM boundary, replace or lower a formal gate, exceed existing resource/cost budgets, expand sensitive-data access, disclose data beyond existing authorization, perform irreversible/major external operations, or remove required security controls.

Authorization follows **Owner > delegated Supervisor > Worker**. The Supervisor may decide and act on ordinary work within existing charter authority, scope, and budgets; only the reserved decisions listed above require Owner approval. The Owner decision dated 2026-12-02 expressly authorizes the bounded synthetic exploratory-training class described in the policy, subject to all stated isolation/resource/data/review/claim constraints; it is not a blanket requirement for fresh Owner approval of each ordinary task. Delegation cannot exceed the delegator's authority; workers cannot self-authorize, expand scope, issue trust, or convert a task status into approval. Tier definitions, controls, and the formal review-receipt trust contract are in `docs/policies/authorization-and-review-receipts.md`.

The formal receipt guard task `t_f0ba3c91` remains historically **Blocked**; this is not a formal-receipt implementation or trust-root provisioning. That status does not itself prohibit work within delegated Supervisor authority or the separately Owner-authorized bounded Exploratory Research class, provided each task follows its own required controls. The Owner/admin-directed authorship and provenance requirements for future formal confirmation receipts are additive process integrity, distinct from the frozen scientific capability gates. They do not change any gate, threshold, estimand, statistic, split rule, or historical result, and do not retroactively relabel prior outcomes. Future formal Confirmation remains fail-closed until applicable receipt trust and verification prerequisites are actually established and tested, independently of whether the original scientific gates pass.

## 14. Evidence and status vocabulary

Use status labels precisely:

- Implemented: code/artifact exists.
- Tested: named tests or checks actually ran; list command and result.
- Exploratory: results inform hypotheses but are not confirmation.
- Confirmed: frozen confirmation met its predeclared gate on recorded evidence.
- Verified: the applicable complete capability and acceptance gates passed, including independent review where required.
- Blocked: a required dependency, authorization, or environment prevents further valid work; identify evidence and permissible alternatives.
- Not Implemented: absent functionality.

Report capability evidence, negative findings, uncertainty, constraints, and next hypothesis. Do not replace evidence with a completion percentage, worker status, successful build, or module names.

## 15. Final completion standard

The overall research goal is not complete until the repository contains an executable, observable, independently verifiable Core and every claimed capability has matching experimental or engineering evidence. The eventual deliverable includes Core source, model/checkpoint artifacts, plastic initialization/evolution, affect/motivation representations, dynamic decision integration, continual/meta-learning, memory/governance, autonomous goal and long-lived runtime, structural adaptation, replaceable LLM gateway/tool protocol, actually tested safety isolation, reproducible raw experiments, independent reviews, and full research documentation.

A final completion report must be in Traditional Chinese and single-file HTML. Chat capability, neural weights, parameter movement, green tests, or all Kanban cards marked Done are not sufficient proof. Do not claim subjective consciousness unless independently established; this project does not presume such evidence can be obtained.
