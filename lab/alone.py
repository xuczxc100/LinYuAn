"""沒有人說話的時候：需求會怎麼變，自己回想往事有沒有用。

    python -m lab.alone --seed 0        （要先有 runs/person-0.pt 與 runs/worth-full-0.pt）
"""
import argparse
import json
from pathlib import Path

import torch

from .check_heart import TEST
from .heart import GAMMA, NEEDS, Bonds, Needs, Person, Self, Worth

PAST, DAYS, WAKES, PIECE = 30, 30, 6, 5


def live_on(me, world, steps):
    """再相處一段，回傳（猜下一句的誤差，平均不適）。"""
    wrong, pain = [], []
    for _ in range(steps):
        seen = world.say()
        wrong.append(-me.person.out(me.h).log_softmax(-1).gather(1, seen[:, None])[:, 0])
        me.hear(seen)
        pain.append(me.d)
        reply = me.choose()
        me.act(reply, *world.answer(reply))
    return torch.stack(wrong, 1), torch.stack(pain, 1)


@torch.no_grad()
def days_alone(person, worth, how, base, test=True, people=1200):
    """相處三十句，接著三十天沒有人說話，然後再見面。how：none 不回想；surprise 回想最意外的幾段；any 隨意回想。"""
    me, world = Self(person, worth, people), Bonds(people, base + 80, test)
    rng, past, felt = torch.Generator().manual_seed(base), [], []
    for _ in range(PAST):
        seen = world.say()
        was = (me.d, me.v) if past else None
        v = me.hear(seen)
        felt.append((was[0] - me.d + GAMMA * v - was[1]).abs() if was else torch.zeros(people))
        reply = me.choose()
        told, gap = world.answer(reply)
        me.act(reply, told, gap)
        past.append(torch.stack((seen, reply, told, gap)))
    past, felt = torch.stack(past), torch.stack(felt)               # 句、欄、人
    piece = felt.unfold(0, PIECE, 1).sum(-1)                        # 每一段往事有多意外
    chance = (piece / piece.std()).softmax(0) if how == "surprise" else torch.ones_like(piece)
    path, who = [], torch.arange(people)
    for day in range(DAYS):
        me.gaps = (me.gaps + Needs.GROWS * Needs.LONG).clamp(0, 1)
        if how != "none" and day % (DAYS // WAKES) == 0:
            at = torch.multinomial(chance.T, 1, generator=rng)[:, 0]
            before = me.h
            for i in range(PIECE):                                  # 用現在的理解重新經歷那一段
                seen, reply, told, gap = past[at + i, :, who].T
                me.h = person.step(seen, reply, told, gap, me.h)
            fill = torch.zeros_like(me.gaps)
            fill[:, 0] = Needs.learnt(person.out(me.h), person.out(before))
            me.gaps = (me.gaps - fill).clamp(0, 1)
        path.append(me.gaps.mean(0))
    wrong, pain = live_on(me, world, 20)
    return {"wrong": wrong[:, :10].mean().item(), "unease": pain.mean().item(), "needs": torch.stack(path)}


def examine(person, worth, base=TEST, test=True):
    out = {}
    for how in ("none", "surprise", "any"):
        r = days_alone(person, worth, how, base, test)
        out[how] = {"wrong": r["wrong"], "unease": r["unease"]}
        if how != "any":
            out[how]["needs_day"] = {d: dict(zip(NEEDS, [round(x, 3) for x in r["needs"][d - 1].tolist()])) for d in (1, 7, 30)}
            late = r["needs"][14:]
            out[how]["still_moving_after_day_15"] = (late.max(0).values - late.min(0).values).max().item()
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    torch.set_num_threads(1)
    person, worth = Person(), Worth()
    person.load_state_dict(torch.load(Path("runs") / f"person-{args.seed}.pt"))
    worth.load_state_dict(torch.load(Path("runs") / f"worth-full-{args.seed}.pt"))
    print(json.dumps({"seed": args.seed, **examine(person.requires_grad_(False), worth.requires_grad_(False))}))
