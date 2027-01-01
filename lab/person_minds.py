"""認識別人的心智。輸入同樣的紀錄，輸出下一句話各種樣子的分數。

    python -m lab.person_minds --mind gru --seed 0
"""
import argparse
import json
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn.functional import cross_entropy, one_hot

from .check_people import SETTLED, miss
from .people import FEELS, MEANINGS, REPLIES, SEEN, best, context, meet, no_memory, parts

INPUTS = 4 + 1 + 3 + len(REPLIES) + len(MEANINGS) + 1
TEST_SEED, DEV_SEED, TEST_PEOPLE = 900_000, 800_000, 2000


def notice(life):
    """她看得到的一切，以數字表示。"""
    look, cue, feel = parts(life["seen"])
    return torch.cat((one_hot(look, 4), cue[..., None], one_hot(feel, 3), one_hot(life["reply"], len(REPLIES)),
                      one_hot(life["told"], len(MEANINGS) + 1)[..., 1:], life["gap"][..., None]), -1).float()


class Now(nn.Module):
    def __init__(self, hidden=84):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(INPUTS, hidden), nn.Tanh(), nn.Linear(hidden, SEEN))

    def forward(self, x):
        return self.net(x)


class Counts(nn.Module):
    """過去只留下加權平均，不管先後與前因後果。"""
    KEPT = (.5, .8, .95)

    def __init__(self, hidden=34):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(INPUTS * 4, hidden), nn.Tanh(), nn.Linear(hidden, SEEN))

    def forward(self, x):
        tallies, past = [torch.zeros_like(x[:, 0]) for _ in self.KEPT], []
        for t in range(x.shape[1]):
            tallies = [k * c + (1 - k) * x[:, t] for k, c in zip(self.KEPT, tallies)]
            past.append(torch.cat(tallies, -1))
        return self.net(torch.cat((x, torch.stack(past, 1)), -1))


class Gru(nn.Module):
    def __init__(self, hidden=24):
        super().__init__()
        self.memory = nn.GRU(INPUTS, hidden, batch_first=True)
        self.out = nn.Linear(hidden, SEEN)

    def forward(self, x):
        return self.out(self.memory(x)[0])


class TwoSpeeds(nn.Module):
    """快的狀態記當下，慢的狀態記這個人；慢的那份每句話最多改變約一成。"""

    def __init__(self, fast=18, slow=10):
        super().__init__()
        self.slow = slow
        self.memory = nn.GRUCell(INPUTS + slow, fast)
        self.write = nn.Linear(INPUTS + fast, slow)
        self.pace = nn.Parameter(torch.zeros(slow))
        self.out = nn.Linear(fast + slow, SEEN)

    def forward(self, x):
        fast, slow, out = x.new_zeros(len(x), self.memory.hidden_size), x.new_zeros(len(x), self.slow), []
        pace = .1 * self.pace.sigmoid()
        for t in range(x.shape[1]):
            fast = self.memory(torch.cat((x[:, t], slow), 1), fast)
            slow = slow + pace * (self.write(torch.cat((x[:, t], fast), 1)) - slow)
            out.append(self.out(torch.cat((fast, slow), 1)))
        return torch.stack(out, 1)


MINDS = {"now": Now, "counts": Counts, "gru": Gru, "two_speeds": TwoSpeeds}


def size(mind):
    return sum(p.numel() for p in mind.parameters())


def train(name, seed, updates, people, rate):
    torch.manual_seed(seed)
    mind = MINDS[name]()
    optimizer = torch.optim.Adam(mind.parameters(), lr=rate)
    plan = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, updates, rate / 20)
    at_once = 64   # 一次產生很多人再分批用，比較快
    for step in range(updates):
        if step % at_once == 0:
            crowd = meet(people * at_once, 10_000_000 * (seed + 1) + step)
        here = slice(step % at_once * people, (step % at_once + 1) * people)
        life = {k: v[here] for k, v in crowd.items()}
        loss = cross_entropy(mind(notice(life))[:, :-1].flatten(0, 1), life["seen"][:, 1:].flatten())
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(mind.parameters(), 1.0)
        optimizer.step()
        plan.step()
    return mind


def borrowed(life):
    """前面換成別人的過去，之後才是這個人自己的。"""
    return {k: torch.cat((v.roll(1, 0)[:, :SETTLED], v[:, SETTLED:]), 1) if v.dim() == 2 else v
            for k, v in life.items()}


def just_after(chance, life):
    return -chance[:, SETTLED:SETTLED + 8].gather(
        2, life["seen"][:, SETTLED + 1:SETTLED + 9, None]).log().mean().item()


def feeling_error(chance, life):
    """猜對方下一句心情的平方誤差。"""
    each = torch.tensor(FEELS)[parts(torch.arange(SEEN))[2]]
    guess, real = (chance @ each)[:, SETTLED:-1], each[life["seen"]][:, SETTLED + 1:]
    return ((guess - real) ** 2).mean().item()


@torch.no_grad()
def limits(seed, test):
    """(只看眼前能做到的最好, 理論上限)。算一次就存著，所有心智共用。"""
    saved = Path(f"runs/limits-{seed}-{int(test)}.json")
    if not saved.exists():
        life = meet(TEST_PEOPLE, seed, test=test)
        saved.parent.mkdir(exist_ok=True)
        saved.write_text(json.dumps([miss(no_memory()[0][context(life)], life), miss(best(life)[0], life)]))
    return json.loads(saved.read_text())


@torch.no_grad()
def examine(mind, seed=TEST_SEED, test=True):
    life = meet(TEST_PEOPLE, seed, test=test)
    floor, ceiling = limits(seed, test)
    chance = mind(notice(life)).softmax(-1)
    return {"miss": miss(chance, life), "floor": floor, "ceiling": ceiling,
            "gained": (floor - miss(chance, life)) / (floor - ceiling),
            "feeling_error": feeling_error(chance, life),
            "borrowed_past": just_after(mind(notice(borrowed(life))).softmax(-1), life) - just_after(chance, life)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mind", choices=MINDS, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--updates", type=int, default=1500)
    parser.add_argument("--people", type=int, default=128)
    parser.add_argument("--rate", type=float, default=1e-2)
    parser.add_argument("--dev", action="store_true", help="用開發用的人（訓練時的性情）評分")
    args = parser.parse_args()
    torch.set_num_threads(1)
    began = time.time()
    mind = train(args.mind, args.seed, args.updates, args.people, args.rate)
    result = examine(mind, DEV_SEED, False) if args.dev else examine(mind)
    print(json.dumps({**vars(args), "parameters": size(mind), **{k: round(v, 5) for k, v in result.items()},
                      "seconds": round(time.time() - began, 1)}))
