# Validation Plan (v0.1)

Status: proposed evaluation contract. No benchmark results are claimed.

## Testable hypotheses

| Hypothesis | Operational test | Baselines | Primary metric |
|---|---|---|---|
| Persistent state helps delayed recall | Query held-out within-episode associations after controlled distractor delays | Random, stateless, recurrent-only | Exact accuracy by delay |
| Fast trace supports rapid within-episode adaptation | Compare novel association learning without parameter updates | Recurrent-only, explicit memory | Episodes/accuracy to criterion |
| Slow learning retains earlier task performance | Sequential tasks then evaluate both tasks | Single-task model, no replay | Retention and transfer matrix |
| Structured Core state is separable from language adapter | Run the same structured task with Gateway absent and with alternative encoders | Core-only, LLM-only, Core+Gateway | Task accuracy and encoding agreement |

The LLM-only comparison is only applicable once an equivalent language-model baseline and controlled prompt/data budget exist; it is not a prerequisite for the initial code-level tests.

## Experimental controls

- Separate train, validation, and held-out test episodes and symbols; prevent query-target leakage.
- Record generator/version, code commit, config, seed, model size, device, runtime, and dependencies.
- Use multiple fixed seeds, report all runs and uncertainty; never select only the best run.
- Include random/majority baselines, ablations, and comparable data budgets. Report parameter counts where capacities differ.
- Freeze evaluation data and metrics before tuning. Do not score self-reports, conversational charm, attachment, or user engagement as cognition.
- When a Gateway is evaluated, record encoder/model/version and compare its structured output against known input labels. Treat model changes as distribution shifts.

## First experiment

Implement the delayed-association task described in `docs/EXPERIMENTS.md`. Its results can support only a narrow claim about that task and tested conditions—not general reasoning, personality, causal understanding, emotion, autonomy, or consciousness.

## Capability claim policy

For each result, state task, split, metric, baselines, seeds, uncertainty, and known limitations. Keep four labels separate: `proposed`, `implemented`, `tested`, and `supported by results`. A passing unit test establishes implementation behavior, not cognitive capability.
