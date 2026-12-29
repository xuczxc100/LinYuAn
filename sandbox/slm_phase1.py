"""SLM Phase 1, implements docs/protocols/slm_phase1_exploratory_v1.md."""
import hashlib
import json
import pathlib
import random
import statistics
import sys

import torch
import transformers
from torch import nn

from slm_data import SEEDS, TEST, TRAIN, episodes, heuristics, shuffled_text, text

MODEL = pathlib.Path("/model")
EPOCHS, BATCH, LR = 30, 64, 1e-3


@torch.inference_mode()
def features(model, ids):
    out = torch.cat([model(ids[i:i + BATCH], use_cache=False).last_hidden_state[:, -1]
                     for i in range(0, len(ids), BATCH)]).clone()
    return finite(out, "features")


def finite(tensor, what):
    if not torch.isfinite(tensor).all():
        raise FloatingPointError(f"non-finite {what}")
    return tensor


class Gru(nn.Module):
    def __init__(self, vocab):
        super().__init__()
        self.embed = nn.Embedding(vocab, 64)
        self.gru = nn.GRU(64, 64, batch_first=True)
        self.head = nn.Linear(64, 8)

    def forward(self, ids):
        return self.head(self.gru(self.embed(ids))[0][:, -1])


def fit(network, x, y, seed):
    order = torch.Generator().manual_seed(seed)
    optimizer = torch.optim.Adam(network.parameters(), lr=LR)
    for _ in range(EPOCHS):
        for batch in torch.randperm(TRAIN, generator=order).split(BATCH):
            optimizer.zero_grad()
            finite(nn.functional.cross_entropy(network(x[batch]), y[batch]), "loss").backward()
            optimizer.step()
    with torch.no_grad():
        logits = finite(network(x[TRAIN:]), "logits")
    return {"accuracy": (logits.argmax(1) == y[TRAIN:]).float().mean().item(),
            "nll": nn.functional.cross_entropy(logits, y[TRAIN:]).item(),
            "parameters": sum(p.numel() for p in network.parameters())}


def readout(x, y, seed):
    mean, std = x[:TRAIN].mean(0), x[:TRAIN].std(0).clamp_min(1e-6)
    torch.manual_seed(seed)
    network = nn.Sequential(nn.Linear(x.shape[1], 128), nn.Tanh(), nn.Linear(128, 8))
    return fit(network, (x - mean) / std, y, seed)


def bootstrap(values):
    rng = random.Random(0)
    means = sorted(statistics.fmean(rng.choices(values, k=len(values))) for _ in range(10_000))
    return [means[249], means[9749]]


def main():
    torch.set_num_threads(6)
    torch.use_deterministic_algorithms(True)
    for line in (MODEL / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split()
        with open(MODEL / name, "rb") as handle:
            assert hashlib.file_digest(handle, "sha256").hexdigest() == digest, name
    tokenizer = transformers.AutoTokenizer.from_pretrained(MODEL, local_files_only=True)

    # Validate every split before any optimizer step.
    data = {}
    for seed in SEEDS:
        rows = episodes(seed)
        plain = [tokenizer.encode(text(r)) for r in rows]
        mixed = [tokenizer.encode(shuffled_text(r, seed * 100_000 + i)) for i, r in enumerate(rows)]
        assert len({len(e) for e in plain + mixed}) == 1, "unequal token lengths"
        assert len({tuple(e) for e in plain}) == TRAIN + TEST, "duplicate signature"
        data[seed] = (torch.tensor(plain), torch.tensor(mixed),
                      torch.tensor([r[2] for r in rows]), heuristics(rows[TRAIN:]))

    pretrained = transformers.AutoModel.from_pretrained(
        MODEL, local_files_only=True, use_safetensors=True, dtype=torch.float32).eval()
    used = sorted({t for entry in data.values() for t in entry[0].flatten().tolist()})
    records = []
    for seed, (ids, mixed, y, baseline) in data.items():
        torch.manual_seed(seed)
        rand = transformers.AutoModel.from_config(pretrained.config, dtype=torch.float32).eval()
        local = torch.searchsorted(torch.tensor(used), ids)
        arms = {
            "pretrained": readout(features(pretrained, ids), y, seed),
            "random": readout(features(rand, ids), y, seed),
            "shuffled": readout(features(pretrained, mixed), y, seed),
            "tokens": readout(nn.functional.one_hot(local, len(used)).float().flatten(1), y, seed),
        }
        torch.manual_seed(seed)
        arms["gru"] = fit(Gru(len(used)), local, y, seed)
        records.append({"seed": seed, "arms": arms, "heuristics": baseline})
        print(json.dumps(records[-1]), flush=True)  # partial output is descriptive only
        print(seed, "done", file=sys.stderr, flush=True)

    def contrast(other):
        delta = [r["arms"]["pretrained"]["accuracy"] - other(r) for r in records]
        low, high = bootstrap(delta)
        positive = sum(d > 0 for d in delta)
        return {"deltas": delta, "mean": statistics.fmean(delta), "ci95": [low, high],
                "positive": positive,
                "passed": statistics.fmean(delta) > 0 and low > 0 and positive >= 7}

    versus_random = contrast(lambda r: r["arms"]["random"]["accuracy"])
    versus_heuristics = {name: contrast(lambda r, n=name: r["heuristics"][n])
                         for name in records[0]["heuristics"]}
    print(json.dumps({
        "final": True, "protocol": "slm_phase1_exploratory_v1",
        "sequence_tokens": data[5100][0].shape[1],
        "representation_better_than_random": versus_random,
        "versus_heuristics": versus_heuristics,
        "supports_latest_write_lookup": versus_random["passed"]
                                        and all(c["passed"] for c in versus_heuristics.values()),
        "versions": {"torch": torch.__version__, "transformers": transformers.__version__},
    }))

if __name__ == "__main__":
    main()
