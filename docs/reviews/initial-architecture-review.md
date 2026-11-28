# Initial Independent Architecture Review

Review scope: public-repository foundation, high-level architecture, scope, safety, and scientific claim boundaries. This review did not modify code. The reviewer did not find the repository at dispatch time because repository creation was still in progress; recommendations were applied after the repository was published.

## Findings

1. Goals such as independent cognition, reasoning, personality/affect evolution, and agency were not operationally defined and could be mistaken for achieved abilities.
2. The Core/Gateway separation needed explicit message/data-flow contracts to test whether the Gateway performs reasoning on the Core's behalf.
3. Always-on operation, self-modification, plasticity, and autonomous tools should not be first-milestone commitments.
4. A public repository needs clear privacy, licensing, threat-model, and capability-claim boundaries.

## Actions taken

- README and PRD distinguish research goals from implemented/tested capabilities and explicitly avoid consciousness/general-intelligence claims.
- Added architecture overview and a typed, provenance-aware event-envelope proposal; intent is not permission, and runtime policy remains outside learned parameters.
- Narrowed first research target to offline, reproducible delayed-association experiments before Gateway/tool access.
- Added validation plan with baselines, ablations, held-out data controls, seeds, and claim limitations.
- Added threat model, data-governance defaults, Security Policy, and roadmap.
- Kept the software license undecided and documented that public visibility does not itself grant reuse rights.

## Remaining limitations

The original review was a design review, not a security audit or scientific validation. Follow-up status (2026-11-28): local M3 plasticity and M4 replay/checkpoint research code, plus M5 event/policy and M6 bounded-runner prototypes, are now implemented and tested; see `docs/EXPERIMENTS.md`. These are not a deployed Gateway, authenticated transport, general data-governance system, or evidence of consciousness/general cognition. No security audit has been completed.
