# Neural Core — Initial Mathematical Design (v0.1 proposal)

Status: provisional proposal for experiments. A separate event-level plasticity prototype now exists in `src/lyacore/neural/plasticity.py`; it should not be assumed to validate or exactly implement these equations.

## 1. Design objective

A Core step must be defined as a reproducible function of current state, a typed observation, and parameters. External text is not required: tests can inject structured observations and inspect the resulting state/action distribution. This makes it possible to distinguish Core behavior from Gateway behavior.

## 2. State

For step `t`, use:

- `h_t ∈ R^d`: recurrent cognitive state.
- `e_t ∈ R^k`: bounded affect-like features (descriptive control variables, not human emotions).
- `m_t ∈ R^r`: motivation/priority state.
- `p_t ∈ R^q`: slowly changing preference/personality parameters.
- `z_t ∈ R^n`: event-local fast plasticity trace.
- `M_t`: explicit episodic memory store with provenance and timestamps.

All dimensions are experiment configuration, not fixed by the PRD. Bound or normalize states where needed and document the chosen convention.

## 3. Observation encoding

The first milestone uses a structured feature vector `x_t`; it does not train an LLM adapter. For a task with known feature schema, encode categorical fields with declared vocabularies and numeric fields with documented scaling. Keep missingness and source/provenance as explicit features. Language encoding is a later, separately evaluated component.

## 4. Recurrent transition

A minimal gated proposal is:

`u_t = tanh(W_x x_t + W_h h_(t-1) + W_z z_(t-1) + b)`

`g_t = sigmoid(G_x x_t + G_h h_(t-1) + c)`

`h_t = (1 - g_t) ⊙ h_(t-1) + g_t ⊙ u_t`

This is a compact state-space baseline, not a claim that a GRU-like update is cognitively sufficient. Candidate implementation should use a mature autodiff backend only after environment/device feasibility is measured.

## 5. Fast plasticity hypothesis

For selected recurrent connections, maintain an episode-local trace `z_t`:

`z_t = λ z_(t-1) + η · (pre_t ⊗ post_t)`

`W_eff,t = W_slow + α ⊙ z_t`

where `λ ∈ [0,1]` is trace retention, `η` an update scale, and `α` a learned or experimentally fixed plasticity coefficient. Reset/persist behavior is task-specific and must be explicit. Clip or normalize traces, log norms, and compare against a same-capacity no-plasticity baseline. This proposal is inspired by differentiable plasticity research, but that literature does not establish general-purpose cognition or validate this project's objectives. (Miconi et al., ICML 2018: https://proceedings.mlr.press/v80/miconi18a.html)

## 6. Affect-like and motivation state

Treat these initially as learned or task-supervised latent variables with operational definitions. A simple bounded update is:

`e_t = clip((1 - ρ_e) e_(t-1) + ρ_e f_e(h_t, x_t), -1, 1)`

`m_t = clip((1 - ρ_m) m_(t-1) + ρ_m f_m(h_t, x_t, e_t), 0, 1)`

Do not label dimensions with words such as attachment, joy, or curiosity until a task-level measurement and discriminant validity test exist. Avoid manually scripted event-to-emotion rules in the learned policy; deterministic runtime safeguards remain allowed.

## 7. Candidate action selection

For candidate action features `φ(a)`, produce logits:

`ℓ_t(a) = v_aᵀ [h_t; e_t; m_t; p_t; r_t]`

`π_t(a) = softmax(ℓ_t(a) / τ)`

where `r_t` is retrieved memory context and `τ > 0` is explicit. Runtime authorization is a separate gate: `execute(a)` only if `authorized(a, policy, resource_budget)`; otherwise return a typed rejection observation. Learned preferences cannot alter this gate.

## 8. Learning objective (not yet selected)

Do not combine every proposed signal into one opaque scalar reward. Start with a task-specific supervised or predictive objective, then add one term per experiment:

`L = L_task + β_pred L_prediction + β_reg L_stability + β_forget L_retention`

- `L_task`: measurable target for a narrow benchmark.
- `L_prediction`: next-observation or outcome prediction, only when leakage is controlled.
- `L_stability`: bounded-state/parameter regularization and update-size controls.
- `L_retention`: measured retention on previously learned tasks, with clearly reported trade-offs.

Coefficients are pre-registered per experiment. Avoid optimizing engagement, user approval, or self-reported identity consistency as proxies for cognition.

## 9. Metacognitive controller

Initially expose observable diagnostics (prediction error, entropy, calibration, gradient/update norms, retrieval hit rate) to an experiment logger. Do not let a self-modifying controller alter its own objective or safety constraints in the first milestone. Later experiments may learn update eligibility/rate, but must be compared against fixed schedules and evaluated on held-out streams.

## 10. Checkpoint and replay boundary

A checkpoint contains model parameters, persistent state, fast-trace policy/state, memory schema version, random generator state, and software/config version. Save atomically; validate schema on load. Each learning update records event ID, objective version, before/after checkpoint identifiers, and metrics without storing unnecessary raw personal content.

## 11. First experiment matrix

Compare on a synthetic delayed-association task:

A. Stateless feed-forward baseline.
B. Recurrent `h_t` only.
C. Recurrent state plus explicit key/value memory.
D. Recurrent state plus fast plasticity trace.

Use held-out symbols and sequence order, multiple fixed seeds, and report accuracy versus delay, calibration, state/update norms, memory usage, and retention after a second task. Include random-policy and majority baselines. This tests narrow adaptation and memory; it does not test language understanding, personality, causal reasoning, or consciousness.

## 12. Exit criteria before expansion

- Tests match hand-computed transition values on tiny dimensions.
- Deterministic replay matches state/action output for fixed seed and version.
- Ablations isolate each added mechanism.
- Held-out evaluation beats relevant baseline across multiple seeds with uncertainty reported.
- Snapshot/restore and unauthorized-action rejection pass tests.
- Results and limitations are documented before adding free-form language or autonomous tool access.

## References

- Miconi, T., Stanley, K. O., & Clune, J. (2018). Differentiable plasticity: training plastic neural networks with backpropagation. ICML / PMLR 80. https://proceedings.mlr.press/v80/miconi18a.html
- PyTorch Autograd documentation (backend selection to be revisited when implementation begins): https://docs.pytorch.org/docs/stable/autograd.html
