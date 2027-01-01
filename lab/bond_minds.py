"""認識相處世界裡的人。

    python -m lab.bond_minds --mind gru --seed 0
"""
import argparse
import json
import time

import torch
from torch import nn
from torch.nn.functional import cross_entropy, one_hot

from .bonds import HELD_OUT, REPLIES, SAID, SEEN, STATES, best, meet, said

INPUTS = len(SAID) + 3 + len(REPLIES) + STATES + 1
SETTLED, TEST_SEED, DEV_SEED, TEST_PEOPLE = 20, 910_000, 810_000, 3000


def notice(life):
    return torch.cat((one_hot(said(life["seen"]), len(SAID)), one_hot(life["seen"] % 3, 3),
                      one_hot(life["reply"], len(REPLIES)), one_hot(life["told"], STATES + 1)[..., 1:],
                      life["gap"][..., None]), -1).float()


class Counts(nn.Module):
    """每樣東西平常有多常出現，三種遺忘速度，加上眼前這一句。"""
    KEPT = (.5, .8, .95)

    def __init__(self, hidden=34):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(self.width(), hidden), nn.Tanh(), nn.Linear(hidden, SEEN))

    def width(self):
        return INPUTS * (1 + len(self.KEPT))

    def count(self, x):
        return x

    def forward(self, x):
        what = self.count(x)
        kept, past = [torch.zeros_like(what[:, 0]) for _ in self.KEPT], []
        for t in range(x.shape[1]):
            kept = [k * c + (1 - k) * what[:, t] for k, c in zip(self.KEPT, kept)]
            past.append(torch.cat(kept, -1))
        return self.net(torch.cat((x, torch.stack(past, 1)), -1))


class Pairs(Counts):
    """更強的計數器：數「對方說了什麼、她怎麼回、對方接著說什麼」的搭配。"""
    KEPT = (.9, .97)

    def __init__(self, hidden=32):
        super().__init__(hidden)

    def width(self):
        return INPUTS + len(self.KEPT) * (len(SAID) + len(REPLIES)) * len(SAID)

    def count(self, x):
        was = torch.cat((torch.zeros_like(x[:, :1]), x[:, :-1]), 1)
        was = torch.cat((was[..., :len(SAID)], was[..., len(SAID) + 3:len(SAID) + 3 + len(REPLIES)]), -1)
        return (was[..., None] * x[..., None, :len(SAID)]).flatten(2)


class Gru(nn.Module):
    def __init__(self, hidden=32):
        super().__init__()
        self.memory = nn.GRU(INPUTS, hidden, batch_first=True)
        self.out = nn.Linear(hidden, SEEN)

    def forward(self, x):
        return self.out(self.memory(x)[0])


class TwoSpeeds(nn.Module):
    """快的狀態記當下，慢的狀態記這個人。"""

    def __init__(self, fast=24, slow=14):
        super().__init__()
        self.slow = slow
        self.memory = nn.GRUCell(INPUTS + slow, fast)
        self.write = nn.Linear(INPUTS + fast, slow)
        self.pace = nn.Parameter(torch.zeros(slow))
        self.out = nn.Linear(fast + slow, SEEN)

    def forward(self, x):
        fast, slow, out = x.new_zeros(len(x), self.memory.hidden_size), x.new_zeros(len(x), self.slow), []
        pace = .2 * self.pace.sigmoid()
        for t in range(x.shape[1]):
            fast = self.memory(torch.cat((x[:, t], slow), 1), fast)
            slow = slow + pace * (self.write(torch.cat((x[:, t], fast), 1)) - slow)
            out.append(self.out(torch.cat((fast, slow), 1)))
        return torch.stack(out, 1)


MINDS = {"counts": Counts, "counts_large": lambda: Counts(128), "pairs": Pairs, "gru": Gru, "two_speeds": TwoSpeeds}


def size(mind):
    return sum(p.numel() for p in mind.parameters())


def train(name, seed, updates, people=128, rate=1e-2, at_once=64, mind=None):
    torch.manual_seed(seed)
    mind = mind or MINDS[name]()
    optimizer = torch.optim.Adam(mind.parameters(), lr=rate)
    plan = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, updates, rate / 20)
    for step in range(updates):
        if step % at_once == 0:
            crowd = meet(people * at_once, 10_000_000 * (seed + 1) + step)
        here = slice(step % at_once * people, (step % at_once + 1) * people)
        x, seen = notice({k: v[here] for k, v in crowd.items()}), crowd["seen"][here]
        loss = cross_entropy(mind(x)[:, :-1].flatten(0, 1), seen[:, 1:].flatten())
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(mind.parameters(), 1.0)
        optimizer.step()
        plan.step()
    return mind


def miss(chance, life, start=SETTLED):
    return -chance[:, start:-1].gather(2, life["seen"][:, start + 1:, None]).clamp_min(1e-9).log().mean().item()


def no_memory(rounds=5, people=60_000, seed=5_100_000):
    cells = SEEN * len(REPLIES) * (STATES + 1) * 2
    count = torch.full((cells, SEEN), 1e-2)
    for i in range(rounds):
        life = meet(people, seed + i)
        cell = cell_of(life)[:, SETTLED:-1] * SEEN + life["seen"][:, SETTLED + 1:]
        count += torch.bincount(cell.flatten(), minlength=cells * SEEN).view(cells, SEEN)
    return count / count.sum(1, keepdim=True)


def cell_of(life):
    return ((life["seen"] * len(REPLIES) + life["reply"]) * (STATES + 1) + life["told"]) * 2 + life["gap"]


@torch.no_grad()
def limits(seed, test):
    """(只看眼前, 只知道訓練時那些人的精確推論, 知道所有人的精確推論)"""
    life = meet(TEST_PEOPLE, seed, test)
    return miss(no_memory()[cell_of(life)], life), miss(best(life, ~HELD_OUT)[0], life), miss(best(life)[0], life)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mind", choices=[*MINDS, "limits"], required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--updates", type=int, default=1500)
    parser.add_argument("--rate", type=float, default=1e-2)
    parser.add_argument("--dev", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    began, seed = time.time(), DEV_SEED if args.dev else TEST_SEED
    if args.mind == "limits":
        out = dict(zip(("now", "learnable", "all"), limits(seed, not args.dev)))
    else:
        mind = train(args.mind, args.seed, args.updates, rate=args.rate)
        life = meet(TEST_PEOPLE, seed, not args.dev)
        with torch.no_grad():
            out = {"parameters": size(mind), "miss": miss(mind(notice(life)).softmax(-1), life)}
    print(json.dumps({**vars(args), **{k: round(v, 5) for k, v in out.items()}, "seconds": round(time.time() - began, 1)}))
