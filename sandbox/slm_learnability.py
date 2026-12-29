"""Learnability control, implements docs/protocols/slm_learnability_v1.md. Argument: one seed."""
import json
import random
import sys

import torch
from torch import nn

SEEDS, TIERS, TEST = (5200, 5201, 5202), (4096, 16384, 65536), 2048
EPOCHS, BATCH, LR = 30, 64, 1e-3
VOCAB = {c: i for i, c in enumerate("ABCDEFGH01234567=;?")}


def episodes(seed, count):
    """Same generative rule as slm_data.episodes, with a configurable count."""
    rng, seen, out = random.Random(seed), set(), []
    while len(out) < count:
        keys = rng.sample("ABCDEFGH", 4)
        writes = [(k, rng.randrange(8)) for k in keys]
        writes += [(rng.choice(keys), rng.randrange(8)) for _ in range(4)]
        query = rng.choice(keys)
        line = "".join(f"{k}={v};" for k, v in writes) + f"{query}?"
        if line not in seen:
            seen.add(line)
            out.append((line, dict(writes)[query]))
    return out


class Gru(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(len(VOCAB), 64)
        self.gru = nn.GRU(64, 64, batch_first=True)
        self.head = nn.Linear(64, 8)

    def forward(self, ids):
        return self.head(self.gru(self.embed(ids))[0][:, -1])


@torch.no_grad()
def accuracy(model, x, y):
    logits = torch.cat([model(part) for part in x.split(1024)])
    assert torch.isfinite(logits).all()
    return (logits.argmax(1) == y).float().mean().item()


def main(seed):
    assert seed in SEEDS
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    rows = episodes(seed, TEST + max(TIERS))  # unique, so test never overlaps any train tier
    x = torch.tensor([[VOCAB[c] for c in line] for line, _ in rows])
    y = torch.tensor([target for _, target in rows])
    for size in TIERS:
        torch.manual_seed(seed)
        model, order = Gru(), torch.Generator().manual_seed(seed)
        optimizer = torch.optim.Adam(model.parameters(), lr=LR)
        train_x, train_y = x[TEST:TEST + size], y[TEST:TEST + size]
        for _ in range(EPOCHS):
            for batch in torch.randperm(size, generator=order).split(BATCH):
                optimizer.zero_grad()
                loss = nn.functional.cross_entropy(model(train_x[batch]), train_y[batch])
                assert torch.isfinite(loss)
                loss.backward()
                optimizer.step()
        print(json.dumps({"seed": seed, "train": size, "steps": EPOCHS * -(-size // BATCH),
                          "train_accuracy": accuracy(model, train_x[:4096], train_y[:4096]),
                          "test_accuracy": accuracy(model, x[:TEST], y[:TEST])}), flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]))
