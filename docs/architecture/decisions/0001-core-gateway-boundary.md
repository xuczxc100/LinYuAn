# ADR 0001: Core / Gateway responsibility boundary

- Status: Accepted as a project requirement; implementation protocol is pending.
- Date: 2026-11-28

## Decision

Persistent cognitive state, memory selection, learning updates, and candidate-action decisions belong to LYACore. A replaceable Gateway can encode/decode external language and perform an explicitly requested tool operation. Gateway outputs enter Core as provenance-labeled observations. The Gateway does not directly mutate Core parameters, persistent identity state, or runtime permissions.

## Rationale

This boundary makes the project's central hypothesis testable: Core behavior can be exercised using structured observations without loading a language model. It also allows Gateway implementations to be changed independently and permits comparison of their encoding differences.

## Consequences

- Core and Gateway require separate versioned interfaces and tests.
- Tool authorization is enforced by runtime policy, not a learned network.
- Natural-language performance cannot be used alone to claim Core reasoning.
- Errors in Gateway encoding remain a source of observation shift and must be logged/evaluated.
- State snapshots must be loadable without Gateway or LLM dependencies.
