"""SLM Phase 0 probe: offline, hidden-state-only load and CPU cost. No training."""
import hashlib
import json
import pathlib
import resource
import time

import torch
import transformers

MODEL = pathlib.Path("/model")
torch.set_num_threads(1)

manifest = {}
for line in (MODEL / "SHA256SUMS").read_text().splitlines():
    digest, name = line.split()
    with open(MODEL / name, "rb") as handle:
        assert hashlib.file_digest(handle, "sha256").hexdigest() == digest, name
    manifest[name] = digest

started = time.monotonic()
model, info = transformers.AutoModel.from_pretrained(
    MODEL, local_files_only=True, use_safetensors=True, trust_remote_code=False,
    dtype=torch.float32, output_loading_info=True)
load_seconds = time.monotonic() - started
model.eval().requires_grad_(False)
tokenizer = transformers.AutoTokenizer.from_pretrained(MODEL, local_files_only=True,
                                                       trust_remote_code=False)

module_names = [name for name, _ in model.named_modules()]
assert not any("lm_head" in n or "output_projection" in n for n in module_names)
assert not model.can_generate()
assert not info["missing_keys"], info["missing_keys"]

latency = {}
for length in (32, 128, 512):
    ids = torch.arange(length).remainder(1000).unsqueeze(0)
    with torch.inference_mode():
        first = model(ids, use_cache=False).last_hidden_state
        times = []
        for _ in range(3):
            t = time.monotonic()
            again = model(ids, use_cache=False).last_hidden_state
            times.append(time.monotonic() - t)
    assert torch.equal(first, again) and torch.isfinite(first).all()
    median = sorted(times)[1]
    latency[length] = {"seconds": round(median, 4), "tokens_per_second": round(length / median, 1),
                       "hidden_sha256": hashlib.sha256(first.numpy().tobytes()).hexdigest()}

print(json.dumps({
    "class": type(model).__name__,
    "parameters": sum(p.numel() for p in model.parameters()),
    "hidden_size": model.config.hidden_size,
    "unexpected_keys": sorted(info["unexpected_keys"]),
    "load_seconds": round(load_seconds, 2),
    "latency": latency,
    "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
    "traditional_chinese_tokens": len(tokenizer.encode("認知核心的狀態轉移")),
    "versions": {"torch": torch.__version__, "transformers": transformers.__version__},
    "manifest": manifest,
}, indent=2, ensure_ascii=False))
