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

MODEL = pathlib.Path("/model")
SEEDS, TRAIN, TEST = range(5100, 5108), 1024, 512
EPOCHS, BATCH, LR = 30, 64, 1e-3


def episodes(seed):
    rng, seen, out = random.Random(seed), set(), []
    while len(out) < TRAIN + TEST:
        keys = rng.sample("ABCDEFGH", 4)
        writes = [(k, rng.randrange(8)) for k in keys]
        writes += [(rng.choice(keys), rng.randrange(8)) for _ in range(4)]
        query = rng.choice(keys)
        text = "".join(f"{k}={v};" for k, v in writes) + f"{query}?"
        if text not in seen:
            seen.add(text)
            out.append((text, dict(writes)[query]))
    return out


@torch.inference_mode()
def features(model, ids):
    return torch.cat([model(ids[i:i + BATCH], use_cache=False).last_hidden_state[:, -1]
                      for i in range(0, len(ids), BATCH)]).clone()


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
            nn.functional.cross_entropy(network(x[batch]), y[batch]).backward()
            optimizer.step()
    with torch.no_grad():
        logits = network(x[TRAIN:])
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
        encoded = [tokenizer.encode(text) for text, _ in rows]
        assert len({len(e) for e in encoded}) == 1, "unequal token lengths"
        assert len({tuple(e) for e in encoded}) == TRAIN + TEST, "duplicate signature"
        data[seed] = (torch.tensor(encoded), torch.tensor([t for _, t in rows]))

    pretrained = transformers.AutoModel.from_pretrained(
        MODEL, local_files_only=True, use_safetensors=True, dtype=torch.float32).eval()
    used = sorted({t for ids, _ in data.values() for t in ids.flatten().tolist()})
    records = []
    for seed, (ids, y) in data.items():
        torch.manual_seed(seed)
        rand = transformers.AutoModel.from_config(pretrained.config, dtype=torch.float32).eval()
        permute = torch.Generator().manual_seed(seed)
        shuffled = torch.stack([row[torch.randperm(len(row), generator=permute)] for row in ids])
        local = torch.searchsorted(torch.tensor(used), ids)
        arms = {
            "pretrained": readout(features(pretrained, ids), y, seed),
            "random": readout(features(rand, ids), y, seed),
            "shuffled": readout(features(pretrained, shuffled), y, seed),
            "tokens": readout(nn.functional.one_hot(local, len(used)).float().flatten(1), y, seed),
        }
        torch.manual_seed(seed)
        arms["gru"] = fit(Gru(len(used)), local, y, seed)
        records.append({"seed": seed, "arms": arms})
        print(seed, {k: round(v["accuracy"], 4) for k, v in arms.items()}, file=sys.stderr, flush=True)

    delta = [r["arms"]["pretrained"]["accuracy"] - r["arms"]["random"]["accuracy"] for r in records]
    low, high = bootstrap(delta)
    positive = sum(d > 0 for d in delta)
    print(json.dumps({
        "protocol": "slm_phase1_exploratory_v1", "sequence_tokens": data[5100][0].shape[1],
        "records": records,
        "primary": {"deltas": delta, "mean": statistics.fmean(delta), "ci95": [low, high],
                    "positive": positive,
                    "supported": statistics.fmean(delta) > 0 and low > 0 and positive >= 7},
        "versions": {"torch": torch.__version__, "transformers": transformers.__version__},
    }, indent=2))


if __name__ == "__main__":
    main()
