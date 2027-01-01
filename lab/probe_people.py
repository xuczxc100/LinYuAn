"""探索：沒有人教過它「玩笑、累了、敵意」，學會預測之後，內部分得出來嗎？

先訓練 GRU 只預測下一句，凍結後再用一層線性讀出猜重話真正的意思。
讀出器只在訓練用的人身上學，在沒見過的性情上評分。

    python -m lab.probe_people --seed 0
"""
import argparse
import json

import torch
from torch import nn

from .check_people import SETTLED
from .people import LOOKS, MEANINGS, best, meet, parts
from .person_minds import TEST_PEOPLE, TEST_SEED, Counts, notice, train


def tallies(x):
    """計數器的狀態：三種速度的加權平均。"""
    kept, out = [torch.zeros_like(x[:, 0]) for _ in Counts.KEPT], []
    for t in range(x.shape[1]):
        kept = [k * c + (1 - k) * x[:, t] for k, c in zip(Counts.KEPT, kept)]
        out.append(torch.cat(kept, -1))
    return torch.stack(out, 1)


def harsh_ones(remember, life):
    """收到重話當下的內部狀態（還沒回應、也還沒聽到說明）與真正的意思。"""
    x = notice(life)
    state = remember(x)
    before = torch.cat((torch.zeros_like(state[:, :1]), state[:, :-1]), 1)
    chosen = parts(life["seen"])[0] == LOOKS.index("harsh")
    chosen[:, :SETTLED] = False
    now = x[..., :8]   # 眼前這句話的樣子、記號、心情
    return torch.cat((before, now), -1)[chosen], now[chosen], life["meaning"][chosen], chosen


def read_out(x, y):
    probe = nn.Linear(x.shape[1], len(MEANINGS))
    optimizer = torch.optim.LBFGS(probe.parameters(), max_iter=200)

    def step():
        optimizer.zero_grad()
        loss = nn.functional.cross_entropy(probe(x), y)
        loss.backward()
        return loss
    optimizer.step(step)
    return probe


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    torch.set_num_threads(1)
    mind = train("gru", args.seed, 1500, 128, 1e-2).requires_grad_(False)
    school, life = meet(4000, 41), meet(TEST_PEOPLE, TEST_SEED, test=True)
    with torch.no_grad():
        recall = lambda x: mind.memory(x)[0]
        x, now, y, _ = harsh_ones(recall, school)
        tx, tnow, ty, chosen = harsh_ones(recall, life)
        counted, counted_test = harsh_ones(tallies, school)[0], harsh_ones(tallies, life)[0]
    right = lambda guess: round((guess.argmax(-1) == ty).float().mean().item(), 4)
    print(json.dumps({"seed": args.seed, "harsh": len(ty), "only_now": right(read_out(now, y)(tnow)),
                      "counts": right(read_out(counted, y)(counted_test)), "gru": right(read_out(x, y)(tx)), "best": right(best(life)[1][chosen])}))
