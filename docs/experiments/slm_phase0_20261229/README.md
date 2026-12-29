# SLM Phase 0 measurement (2026-12-29) — Exploratory

- Model: `HuggingFaceTB/SmolLM2-135M` revision `93efa2f097d58c2a74874c7e644dbc9b0cee75a2`; per-file digests in `SHA256SUMS`. Weights are not in Git. The repository ships no separate LICENSE file; the model card declares Apache-2.0.
- Sandbox: `scripts/isolated_run.py`; image ID and exact `docker create` argv in `run.json`; packages in `pip-freeze.txt`. Provisioning (download, image build) used the network; execution did not.
- Result (`probe.json`): backbone-only `LlamaModel`, no `lm_head`/`output_projection` module, `can_generate()` false, repeated forward on the same input identical within the run and hidden-state digests identical across two separate container runs, finite outputs. Latency and RSS are single-thread CPU on an AMD Ryzen 5 2600 host.
- Not tested: GPU/CUDA, Traditional Chinese representation quality (only tokenized), the 360M and Qwen3 candidates. The image base tag is not digest-pinned in the Dockerfile; the built image ID is recorded instead.
- No training. This shows the load path works; it is no capability evidence.
