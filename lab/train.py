"""訓練與評分。每個模型用相同的世界、步數與目標。

    python -m lab.train --mind core --seed 0
"""
import argparse
import json
import time

import torch

from .minds import MINDS, size
from .reference import score_references
from .world import RELIEF, STEPS, World

TEST_SEED, TEST_LIVES = 900_000, 4000


def live(mind, world, explore=False, taste=None):
    """過完一生。回傳（平均不適感、訓練損失、全部選擇）。taste 可替換成別人的偏好。"""
    taste = world.taste if taste is None else taste
    state, pain, loss, choices = mind.begin(world), 0.0, 0.0, []
    for t in range(STEPS):
        need = world.need
        scores = mind.act(state, taste, need)
        # 訓練目標：選擇所帶來的期望舒緩量（短視，與貝氏參考相同）
        relief = (world.yields() * (taste * need)[:, None]).sum(2) * (1 - RELIEF)
        chance = scores.softmax(1)
        loss = loss - (chance * relief).sum(1).mean()
        if explore:
            place = (chance.detach().cumsum(1) < world.choice_luck[t][:, None]).sum(1)
            place = place.clamp_max(scores.shape[1] - 1)
        else:
            place = scores.argmax(1)
        got, reward = world.step(place)
        state = mind.learn(state, place, got, taste, need)
        pain = pain + reward
        choices.append(place)
    return pain / STEPS, loss / STEPS, torch.stack(choices)


def train(name, seed, updates, lives, rate, report=0):
    torch.manual_seed(seed)
    mind = MINDS[name]()
    optimizer = torch.optim.Adam(mind.parameters(), lr=rate)
    plan = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, updates, rate / 20)
    for step in range(updates):
        world = World(lives, seed=10_000_000 * (seed + 1) + step)
        _, loss, _ = live(mind, world, explore=True)
        optimizer.zero_grad()
        (20 * loss).backward()
        norm = torch.nn.utils.clip_grad_norm_(mind.parameters(), 1.0)
        if torch.isfinite(norm):
            optimizer.step()
        plan.step()
        if report and (step + 1) % report == 0:
            print(step + 1, round(loss.item(), 5), flush=True)
    return mind


@torch.no_grad()
def examine(mind, seed=TEST_SEED, lives=TEST_LIVES, ends=None):
    """以亂走為 0、全知為 1 評分；並測試換掉偏好時選擇是否跟著變。"""
    ends = ends or score_references(lives, seed, raw=True)
    pain, _, choices = live(mind, World(lives, seed, test=True))
    low, high = ends["random"], ends["omniscient"]
    world = World(lives, seed, test=True)
    swapped, _, _ = live(mind, world, taste=world.taste.flip(0))
    return {"score": (pain.mean().item() - low) / (high - low),
            "score_with_someone_elses_taste": (swapped.mean().item() - low) / (high - low)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mind", choices=MINDS, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--updates", type=int, default=600)
    parser.add_argument("--lives", type=int, default=128)
    parser.add_argument("--rate", type=float, default=1e-2)
    parser.add_argument("--report", type=int, default=0)
    parser.add_argument("--dev", action="store_true", help="用開發題而非正式測試題評分")
    args = parser.parse_args()
    torch.set_num_threads(1)
    began = time.time()
    mind = train(args.mind, args.seed, args.updates, args.lives, args.rate, args.report)
    result = examine(mind, TEST_SEED - 1 if args.dev else TEST_SEED)
    print(json.dumps({**vars(args), "parameters": size(mind), **result,
                      "seconds": round(time.time() - began, 1)}))
