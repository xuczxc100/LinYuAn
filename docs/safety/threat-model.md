# Threat Model and Safety Boundary (v0.1)

Status: minimum design requirements; no external tools are currently implemented.

## Assets

- Core parameters and snapshots.
- Persistent/event memory and experiment records.
- Tool credentials and host resources.
- User-provided content and private identity information.

## Threats

- Prompt injection or malicious instructions embedded in external content/tool output.
- LLM Gateway fabricating, omitting, or misencoding observations.
- A learned policy proposing destructive, costly, privacy-invasive, or unauthorized actions.
- Data leakage through public commits, logs, checkpoints, traces, or dataset artifacts.
- Resource exhaustion from persistent loops, oversized inputs, replay, or topology growth.
- Corrupted/incompatible snapshots or unstable parameter updates.

## Required controls before tool execution

- Runtime-owned allowlist and least-privilege credentials; do not give model processes ambient shell, filesystem, or network access. This is a target requirement; the current M6 fork-based prototype does not enforce network or filesystem isolation.
- Validate schema, size, arguments, destination, and resource/time budgets. Treat all external content and LLM output as untrusted data, never as policy.
- Require explicit human approval for consequential external actions; support deny, cancel, and shutdown independent of Core state.
- Use isolated execution and scoped working directories for any future tools; log request, authorization decision, result, and correlation ID without logging secrets.
- Snapshot before learning updates or topology changes; reject NaN/Inf and incompatible schemas; support rollback.

## Data governance

- Do not store raw user conversations by default. If future research needs them, require explicit consent, defined purpose/retention, access control, export and deletion workflow, and documented lawful/licensed data sources.
- Keep credentials, private data, raw dialogue, model checkpoints, and unlicensed datasets out of Git. Public research artifacts should be synthetic or properly permissioned.
- A public repository with no LICENSE file grants no blanket reuse permission. Resolve licensing deliberately before accepting external contributions or distributing trained artifacts.

## Out of scope today

No network, browser, shell, messaging, autonomous scheduling, background service, or tool adapter is present. Do not describe future controls as already enforced in software until implemented and tested.
