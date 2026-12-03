# SLM-Based Cognitive Core Research Route

Status: owner-directed research route, proposed and not implemented or validated. This document adds a research branch; it does not replace the existing GRU/Core baselines, alter historical evidence, amend any frozen M3 gate, or authorize Confirmation/Production.

## 1. Objective and boundaries

Test whether a small pretrained causal Transformer can serve as an internal representational substrate for LYACore, and whether Core-owned latent-space reasoning over its hidden states supports measurable task transfer, while LYACore—not a generated persona or external LLM—retains sole ownership of high-level cognition, goals, appraisal, memory policy, and action selection. A pretrained backbone is allowed as the Core's internal neural initialization; it is not itself proof of Core autonomy or capability.

The internal SLM is called as a hidden-state encoder/backbone. Remove/bypass its LM head for Core decisions: feed tokenized or typed event streams through the pretrained Transformer, consume selected hidden states, and pass them to trainable memory, affect/appraisal, motivation, personality-conditioned attention/arbitration, and action/value modules. No generated chain-of-thought, persona prompt, or free-form LM completion may stand in for a Core decision. A language model can be separately used by the external Gateway only for permitted I/O translation, retrieval/transformation, and authorized Core-originated tool execution.

Keep the current equation-level reference, GRU experiments, checkpoints, protocols, raw results, and failed runs immutable as comparison baselines. New SLM code, checkpoints, manifests, and exploratory reports live in new namespaced paths and worktrees.

## 2. Candidate backbones and selection order

Evaluate exact upstream Base checkpoints, not Instruct/chat checkpoints:

1. `HuggingFaceTB/SmolLM2-135M` — initial resource/architecture smoke candidate.
2. `HuggingFaceTB/SmolLM2-360M` — second scaling point if the 135M pipeline passes.
3. `Qwen/Qwen3-0.6B-Base` — larger, tokenizer/language/architecture contrast.

At every run, bind immutable Hub revision, weight/tokenizer/config/license digests, source framework versions, and download provenance. Never silently follow `main` in a reproducibility record. The current public model cards list these repositories under Apache-2.0, but audit the exact pinned LICENSE files before use. SmolLM2-135M and 360M model cards report 2T and 4T pretraining tokens respectively; Qwen3 family documentation reports about 36T tokens across 119 languages, so comparisons confound architecture/size with pretraining scale and data. SmolLM2 cards say the models primarily understand/generate English; test Traditional Chinese and structured-event transfer explicitly. The Qwen3-0.6B-Base config reports 28 layers, hidden size 1024, 32,768 max positions, and BF16 weights; verify every property against exact pinned files at run time. GTX 1070 Ti is compute capability 6.1, while current CUDA documentation lists native BF16 operations only for newer architectures; explicitly test supported FP16/FP32 conversion and kernels rather than assuming BF16 compatibility or claiming GPU support.

## 3. Candidate architecture

Input is a bounded typed event stream, optionally paired with text observations through the tokenizer. The backbone emits hidden states `H_t` with its vocabulary projection/LM head unused. Pooling/selection must be learned or benchmarked against fixed alternatives and be causally inspectable.

A trainable Core state transition consumes `H_t`, event provenance, current working-memory read, previous latent state, and prior goal state. Candidate modules are interfaces/hypotheses, not required one-to-one human faculties:

- explicit episodic/associative memory with provenance, retrieval scores, write/forget proposals, and separated raw-event retention;
- learned appraisal/affect-like latent state grounded in prediction error, goal relevance, controllability, and outcome history;
- learned motivation/goal representation and policy for goal selection, maintenance, competition, and switching;
- a persistent but learnable personality/preference representation that conditions attention/pooling, representation modulation (for example, a gated residual or adapter), memory retrieval, module arbitration, and final action distribution; evaluate each pathway with matched interventions and sham controls;
- event-level fast plasticity over a bounded memory/adapter/selected projection state, distinct from slow optimizer-trained parameters;
- slow learning via explicitly bounded adapter/meta-parameter updates, replay/continual learning, snapshot/versioning, rollback, and measured retention;
- one Core-owned decision head integrating candidate module outputs; runtime permissions, budgets, isolation, shutdown, and privacy remain outside all learned paths.

A component counts as personality-conditioned only if a matched intervention changes a measured internal pathway and final decision distribution/outcomes while context, history, checkpoint, and randomness are held fixed. Parameter names, prompts, embedding offsets, or parameter movement alone do not satisfy this criterion.

## 4. Frozen comparison matrix

Use the same task generator, training examples/feedback, data/episode IDs, tokenizer input where applicable, evaluation split, compute budget, and primary metrics wherever the architecture permits. Record capacity and training FLOPs/time so controls remain interpretable.

A. Existing GRU/event-plasticity Core and fixed-weight GRU baselines: preserve existing checkpoints/results; rerun only under separately frozen, compatible protocols.
B. Random-initialized Transformer with matched architecture/parameter count and the same LYACore objectives: estimates gains not attributable to pretraining.
C. Frozen pretrained hidden-state backbone plus newly initialized trainable Core modules: isolates representation transfer without backbone adaptation.
D. Frozen pretrained backbone plus LoRA/adapters and identical Core modules: measures low-rank adaptation.
E. Pretrained backbone plus LoRA and bounded event-level dynamic plasticity: tests online event updates above static representation/adapter learning.
F. Where compute permits, pretrained backbone with controlled slow continued learning/replay versus frozen/LoRA-only controls: distinguish persistent learning from one-shot pretraining.

Keep architecture-specific baselines (random/frozen/readout-only, exact or bounded oracle, simple heuristic, no-memory/no-plasticity) and matched ablations (personality off/shuffled/frozen, affect off, motivation off, fixed gate, cross-module coupling off, fast update off, slow learning off). Never give the pretrained model more examples, feedback, evaluation leakage, or tuning than its comparison allows.

Primary attribution contrasts must separately estimate: pretrained vs random initialization; frozen vs LoRA; LoRA vs dynamic event plasticity; plasticity with and without slow updates; Core module/personality contributions. Preserve per-seed outcomes and uncertainty. No universal weighted score may conceal regressions across objective dimensions.

## 5. Transfer and capability tests

1. Reproduce compatible existing synthetic delayed-association and feedback-transfer tasks as supplementary comparison studies. Their inputs/outputs must be re-encoded without changing task semantics; preserve their original results and protocols.
2. Add new held-out cognitive tasks only after specifying an observable generative rule and exact/bounded oracle: causal intervention/update, abstraction across symbol remapping, planning with finite history/delayed outcomes, calibrated uncertainty/value-of-information, and history-conditioned goal switching under regime changes.
3. Freeze train/validation/test task families, model seeds, episode IDs, observable-signature rules, and oracle before learning. Reject conflicting observable inputs/targets and all prohibited split overlaps before the first optimizer step.
4. Test knowledge transfer with (i) same task format, (ii) held-out symbols/surface forms, and (iii) genuinely held-out task rules; distinguish language familiarity from operational transfer. Include tokenizer-only, shuffled-token, random-embedding, and non-language structured-input controls where relevant.
5. Use matched counterfactuals to isolate parameter-mediated learning from transient hidden state, memory, RNG, and pretrained knowledge. Report full action distributions, not only generated language or top-1 accuracy.
6. Stratify text-mediated transfer by language (including Traditional Chinese) and compare against equivalent structured-event inputs; do not infer language coverage from model size or family branding.

## 6. Learning protocol

Treat pretrained checkpoint knowledge, task-local fast updates, and persistent slow learning as three distinct sources. At initialization, save the full model and adapter/group digests. During evaluation, log every fast update, selected target, norm/clipping, event provenance, and reset/persistence boundary; verify fast-state interventions under fixed checkpoint and randomness. Slow training must be a separate, explicitly budgeted optimizer phase with replay/forgetting measures and recoverable snapshots. Do not update the full backbone online by default; compare bounded adapter/selected-parameter updates first.

Exploratory tasks must obey the current authorization policy: fresh isolated worktree, synthetic data only, no network/credentials/user data or external effects in the execution sandbox, explicit CPU/RAM/time/GPU/output ceilings, verified OS isolation and negative tests, immutable provenance, stop rules, and independent review. The approved class of exploratory training does not waive a task's own preflight. Any preflight data/split/oracle/isolation/provenance gate failure discovered before training means zero optimizer steps. Separately, conformance checks can reveal a defect only after a run has executed steps: preserve the actual step count and all raw artifacts, label that run nonconforming/failed, exclude it from valid pilot and confirmation evidence, and do not portray it as a zero-step stop or repair/relabel it post hoc. Any such post-run failure remains immutable. Continue to reject conflicting observable inputs/targets and prohibited split overlaps before future training starts.

No experiment in this route changes, satisfies, or replaces the original M3 gates. Confirmation remains governed by the exact frozen protocol and separate future receipt-trust requirements. Do not commence Confirmation or Production based on exploratory performance.

## 7. CPU and GTX 1070 Ti 8GB cost study

Measure actual cold load and steady-state latency, tokens/events per second, peak RSS/VRAM, checkpoint/download size, training throughput, gradient/optimizer memory, context-length effects, energy if available, and failure/recovery behavior. Profile CPU inference/training and a real authorized GTX 1070 Ti 8GB host separately; record CPU model/cores, RAM, OS, Python/PyTorch, driver/CUDA, precision, quantization, batch/sequence lengths, and exact model revision. Do not infer GPU compatibility from a CUDA build or another GPU.

The 8GB card is a target constraint, not evidence that full fine-tuning fits. Compare inference precision and supported quantization separately from training precision. Measure forward+backward+optimizer peaks for LoRA and dynamic updates at frozen sequence lengths; include allocator/workspace and non-model memory. If the actual host/device/runtime is unavailable or unsupported, label GPU results Not Tested and do not silently substitute synthetic estimates for measurements.

## 8. Phased sequence and decision gates

Phase 0 — reproducible feasibility: pin model artifacts/licenses; verify hidden-state-only load with no LM head on the execution path; benchmark memory/latency on available CPU and real GPU; verify sandbox and artifact provenance. No task training until preflight passes.

Phase 1 — representation attribution: exact synthetic task, frozen backbone vs matched random Transformer vs GRU controls; train only small task heads/Core modules; determine whether pretrained representations transfer beyond random baselines. Stop if data validity or reproducibility gates fail.

Phase 2 — Core integration: add explicit memory, affect/appraisal, motivation/goals, personality-conditioned attention/arbitration, and sole Core decision head one controlled component at a time. Use causal matched interventions and fair ablations; no persona prompts or generated reasoning.

Phase 3 — plasticity and continual learning: compare frozen, LoRA, event-fast adapter/memory plasticity, and bounded slow-learning/replay variants. Freeze the attribution protocol before seeds; test retention, forgetting, fast-vs-slow causality, and rollback.

Phase 4 — broader transfer and independent replication: new identifiable task rules, held-out contexts/symbols, fair oracles, multiple seeds, independent exact-artifact review, and hardware cost report. Decide which architecture, if any, earns a scoped supported claim; retain negative results.

At every phase, pass only the named phase's gates. Unit tests prove software properties, not cognition; task performance is scoped to the tested benchmark and does not establish consciousness, human psychological validity, general intelligence, or production safety.

## References and exact upstream artifacts

- SmolLM2-135M Base: https://huggingface.co/HuggingFaceTB/SmolLM2-135M
- SmolLM2-360M Base: https://huggingface.co/HuggingFaceTB/SmolLM2-360M
- SmolLM2 technical report: https://arxiv.org/abs/2502.02737
- Qwen3-0.6B-Base: https://huggingface.co/Qwen/Qwen3-0.6B-Base
- Qwen3 official technical release and language/training report: https://qwenlm.github.io/blog/qwen3/
- Transformers Qwen3 architecture documentation: https://huggingface.co/docs/transformers/model_doc/qwen3
- NVIDIA CUDA GPU Compute Capability table (including GTX 1070 Ti): https://developer.nvidia.com/cuda/gpus/legacy
- NVIDIA CUDA Programming Guide, feature support by compute capability: https://docs.nvidia.com/cuda/cuda-programming-guide/
- LoRA: Hu et al., 2021, https://arxiv.org/abs/2106.09685
- Differentiable plasticity: Miconi et al., 2018, https://proceedings.mlr.press/v80/miconi18a.html
