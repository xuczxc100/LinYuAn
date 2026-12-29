# LinYuAn — LYACore

LYACore is a research project exploring a persistent, plastic, modular cognitive system whose state and decisions are maintained by an explicit Core, with language models treated as replaceable language/tool adapters rather than the source of identity.

> Research prototype, not a claim of consciousness, human-equivalent reasoning, or autonomous general intelligence. A trainable task-specific GRU baseline is included; no trained weights are shipped.

## Project status

- Governing research charter: `docs/RESEARCH_CHARTER.md`
- Dated evidence handoff: `docs/PROJECT_STATE.md`
- Capability gates and limitations: `docs/ACCEPTANCE_MATRIX.md`, `docs/KNOWN_LIMITATIONS.md`
- Research decisions and worker preflight: `docs/RESEARCH_DECISIONS.md`, `docs/WORKER_HANDOFF.md`
- Requirements baseline: `docs/PRD.md`
- Initial mathematical architecture: `docs/architecture/neural-core-v0.1.md`
- Component boundaries: `docs/architecture/overview.md`
- Validation plan: `docs/research/validation.md`
- Threat model: `docs/safety/threat-model.md`
- Roadmap: `docs/roadmap.md`
- Independent architecture review: `docs/reviews/initial-architecture-review.md`
- Experiment protocol: `docs/EXPERIMENTS.md`
- M2's trainable GRU baseline is in `src/lyacore/neural/associative_rnn.py`. M3's learned online-plasticity experiment is in `src/lyacore/neural/plasticity.py`; M4 replay/EWC/checkpointing is in `src/lyacore/neural/continual.py`; M5/M6 contract/runtime prototypes are in `src/lyacore/protocol.py` and `src/lyacore/runtime.py`.
- M2–M6 are still narrow research prototypes. Narrow synthetic M3 results (5-seed pilots, 10-seed held-out-delay seeds 2060–2069, and 20-seed runs on seeds 3600–3619 and 2200–2219; see `docs/roadmap.md`) support improved synthetic episodic association with online plasticity, while M3 as a whole remains unverified. The M3 v3 formal confirmation (40 seeds) was run and returned `accepted=false`: the affect, motivation and personality module-benefit gates failed (`docs/EXPERIMENTS.md`, "M3 confirmatory v3 outcome"). M4 replay reduced forgetting on one two-task synthetic stream. Neither result establishes general cognition, affect, personality validity, or autonomy. M6 topology experiments and real GTX 1070 Ti/CUDA validation remain pending.
- Backend setup and hardware caveats: `docs/SETUP.md`.

The project remains an early research prototype. M2 established a reproducible synthetic GRU baseline; M3 online plasticity, M4 continual-learning, and M5/M6 protocol/runtime work are narrow prototypes with documented limits, not evidence of general cognition, affect, personality, or autonomy. The M3 v3 formal confirmation (40 seeds) was run and returned `accepted=false`: the affect, motivation and personality module-benefit gates failed (`docs/EXPERIMENTS.md`, "M3 confirmatory v3 outcome"). See the roadmap and experiment report before interpreting results; language interaction and open-ended autonomy remain out of scope.

## Core boundary

LYACore owns internal state, memory selection, learning signals, candidate evaluation, and action selection. An optional Gateway may encode/decode language and execute explicitly authorized tools. Gateway output is an observation, not an authoritative decision or personality update. Tool permissions, resource limits, data deletion, and process controls remain outside the learned policy.

## Repository layout

```text
docs/                  requirements, architecture, experiments, setup
src/lyacore/           reference Core, neural experiments, protocol/runtime
tests/                  deterministic and neural tests
```

## Development

The reference Core and task harness use the Python standard library. Neural training uses optional PyTorch/NumPy dependencies; see `docs/SETUP.md` for CPU installation and GPU limits.

```bash
PYTHONPATH=src .venv/bin/python -m unittest discover -s tests -v
PYTHONPATH=src .venv/bin/python -m lyacore.benchmarks.delayed_association --episodes 200 --vocab-size 16 --num-pairs 8 --max-delay 12 --seed 2026
PYTHONPATH=src .venv/bin/python -m lyacore.neural.associative_rnn --train-count 256 --test-count 128 --vocab-size 8 --num-pairs 4 --max-delay 6 --hidden-size 32 --epochs 12 --seed 2026 --device cpu
```

## Public repository and privacy

This repository is public. Do not commit personal identifiers, private conversation logs, credentials, raw user data, or unlicensed datasets. The project name is a repository identifier and is not evidence that the system represents a real person's private identity. No software license has been selected; absent a license, reuse rights are not granted by this repository.

## Research principles

- Treat cognition, affect, personality, and agency as measurable functional hypotheses.
- Separate engineering safety controls from learned psychological parameters.
- Preserve reproducibility: version datasets, seeds, model snapshots, and evaluation protocols.
- Report negative results and limitations; do not infer consciousness from behavior or internal activations.
- A small parameter count is a resource constraint, not evidence of general reasoning ability.

## Roadmap

1. Specify state, update equations, and measurable tasks.
2. Build a deterministic baseline and tests.
3. Compare fixed-weight recurrent state, fast plasticity, and explicit memory on narrow tasks.
4. Add a trained backend only after the baseline and evaluation harness are stable.
5. Introduce a Gateway behind a versioned event protocol, with policy and permission checks outside the Core.
6. Consider continual learning and topology changes only after rollback, replay, and regression evaluation exist.

See `docs/architecture/neural-core-v0.1.md` for the initial design proposal. It is explicitly provisional.
