"""第 5 關：長期下來的她。學新不忘舊、重看過去、人格、自我模型。

    python -m lab.years --seed 0        （要先有 runs/person-0.pt 與 runs/worth-full-0.pt）
"""
import argparse
import copy
import json
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn.functional import cross_entropy, one_hot

from .bond_minds import miss, notice
from .bonds import KINDS, MODE, MODES, REPLIES
from .check_heart import REFUSE, after, line, then
from .heart import NEEDS, Bonds, Needs, Person, Worth, live, meet

NEW = [k for k in range(KINDS) if MODES[MODE[k]] in ("private", "tired")]
OLD = [k for k in range(KINDS) if k not in NEW]


def losses(mind, life):
    """每段相處的平均誤差。"""
    h = mind.memory(notice(life))[0]
    said = cross_entropy(mind.out(h[:, :-1]).transpose(1, 2), life["seen"][:, 1:], reduction="none").mean(1)
    before = torch.cat((torch.zeros_like(h[:, :1]), h[:, :-1]), 1)
    view = cross_entropy(mind.judge(before, life["seen"]).transpose(1, 2), (life["told"] - 1).clamp_min(0), reduction="none")
    told = (life["told"] > 0).float()
    return said + .3 * (view * told).sum(1) / told.sum(1).clamp_min(1)


def school(seed, updates=1200):
    """從小只認識過舊的那些人。"""
    torch.manual_seed(seed)
    mind = Person()
    optimizer = torch.optim.Adam(mind.parameters(), lr=1e-2)
    plan = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, updates, 5e-4)
    for step in range(updates):
        if step % 64 == 0:
            crowd = meet(64 * 64, 30_000_000 * (seed + 1) + step, kinds=OLD)
        loss = losses(mind, {k: v[step % 64 * 64:(step % 64 + 1) * 64] for k, v in crowd.items()}).mean()
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(mind.parameters(), 1.0)
        optimizer.step()
        plan.step()
    return mind


def settle(mind, new, old, how, seed, updates=250, people=32):
    """安靜時的整理：把新的經歷學進去。how：naive 只看新的；replay 新舊各半；surprise 舊的各半、新的優先挑意外的。"""
    mind, rng = copy.deepcopy(mind), torch.Generator().manual_seed(seed + 5)
    optimizer = torch.optim.Adam(mind.parameters(), lr=3e-3)
    plan = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, updates, 3e-4)
    chance = torch.ones(len(new["kind"]))
    for step in range(updates):
        if how == "surprise" and step % 50 == 0:
            with torch.no_grad():
                wrong = losses(mind, new)
            chance = (2 * (wrong - wrong.mean()) / wrong.std()).softmax(0) + .2 / len(wrong)
        take = people if how == "naive" else people // 2
        pick = torch.multinomial(chance, take, replacement=True, generator=rng)
        loss = losses(mind, {k: v[pick] for k, v in new.items()}).mean()
        if how != "naive":
            pick = torch.randint(len(old["kind"]), (take,), generator=rng)
            loss = (loss + losses(mind, {k: v[pick] for k, v in old.items()}).mean()) / 2
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(mind.parameters(), 1.0)
        optimizer.step()
        plan.step()
    return mind


def new_people(seed):
    """認識一批從沒見過的那種人：學得會嗎、會不會忘了以前的人、用新的理解重看過去有沒有用。"""
    mind = school(seed)
    new, old = meet(80, 41_000_000 + seed, kinds=NEW), meet(300, 42_000_000 + seed, kinds=OLD)
    test_new, test_old = meet(2000, 43_000_000, kinds=NEW), meet(2000, 44_000_000, kinds=OLD)
    score = lambda m, life: miss(m.out(m.memory(notice(life))[0]).softmax(-1), life)
    out = {}
    with torch.no_grad():
        out["before"] = [score(mind, test_old), score(mind, test_new)]
    minds = {how: settle(mind, new, old, how, seed) for how in ("naive", "replay", "surprise")}
    with torch.no_grad():
        for how, m in minds.items():
            out[how] = [score(m, test_old), score(m, test_new)]
        # 前 30 句是用舊的理解記下的。整理之後：沿用舊的印象，或用新的理解把過去重看一遍。
        m, x, t = minds["replay"], notice(test_new), 30
        near = lambda h: -m.out(h).log_softmax(-1)[:, :10].gather(
            2, test_new["seen"][:, t + 1:t + 11, None]).mean().item()
        kept = mind.memory(x[:, :t])[1]
        out["old_impression"] = near(m.memory(x[:, t:], kept)[0])
        out["seen_anew"] = near(m.memory(x)[0][:, t:])
    return out


# ---- 人格 ---------------------------------------------------------------------

STEP, CROWD = .03, 5


def imprint(run):
    """這段相處裡，這個人把每種需求牽動了多少（比例，總和 1）。只隨時間變大或平復的部分不算在他頭上。"""
    grows = Needs.GROWS * torch.where(run["gap"][:, :-1] == 1, Needs.LONG, 1.0)[..., None]
    alone = (run["gaps"][:, :-1] + grows).clamp(0, 1)
    moved = (run["gaps"][:, 1:] ** 2 - alone ** 2).abs().mean((0, 1))
    return moved / moved.sum()


def mature(weight, imprints):
    """人格慢慢改變：常被牽動的需求變得更重要。總和固定，而且每個人的份量有上限；人不夠多時，剩下的份量回到天生的樣子。"""
    share = min(1 / len(imprints), 1 / CROWD)
    pull = sum(share * (len(NEEDS) * i - weight) for i in imprints) + (1 - share * len(imprints)) * (1 - weight)
    return weight + STEP * pull


@torch.no_grad()
def grow_up(person, worth, company, seed, days=90, weight=None):
    """和一群人過一段日子。company 是每個人的種類。"""
    weight = Needs.weight.clone() if weight is None else weight
    path = []
    for block in range(days // 15):       # 每 15 天重新過一段，中間的日子沿用同樣的印象
        runs = [live(person, worth, Bonds(24, seed + 100 * block + i, kinds=[k]), 24, 30, None, weight=weight)
                for i, k in enumerate(company)]
        marks = [imprint(r) for r in runs]
        for _ in range(15):
            weight = mature(weight, marks)
        path.append(weight.tolist())
    return weight, path


def personality(person, worth, seed):
    one = lambda mode, pace=1: MODES.index(mode) * 3 + pace
    calm, harsh = one("steady"), one("takes")
    base = 50_000_000 + 10_000 * seed
    kind, _ = grow_up(person, worth, [calm] * 8, base)
    single, _ = grow_up(person, worth, [harsh] + [calm] * 7, base)
    hard, _ = grow_up(person, worth, [harsh] * 7 + [calm], base)
    healed, _ = grow_up(person, worth, [calm] * 8, base + 5000, weight=hard)

    def refuses(weight):
        me = after(person, worth, "takes", base + 9000, test=True)
        me.weight = weight
        return (then(me, [line("plain", 1), line("demand", 1)])["reply"] == REFUSE).float().mean().item()
    r = lambda w: [round(x, 3) for x in w.tolist()]
    return {"kind_life": r(kind), "one_taker": r(single), "many_takers": r(hard), "healed": r(healed),
            "refuses_after_kind_life": refuses(kind), "refuses_after_many_takers": refuses(hard)}


# ---- 自我模型 -----------------------------------------------------------------

class Mirror(nn.Module):
    """只看自己過去做了什麼、感覺如何，猜自己接下來會怎麼做，以及會變好或變壞。"""

    def __init__(self, hidden=16):
        super().__init__()
        self.memory = nn.GRU(len(REPLIES) + len(NEEDS) + 1, hidden, batch_first=True)
        self.act, self.feel = nn.Linear(hidden, len(REPLIES)), nn.Linear(hidden, 1)

    def forward(self, run):
        h = self.memory(torch.cat((one_hot(run["reply"], len(REPLIES)).float(), run["gaps"], run["ahead"][..., None]), -1))[0]
        return self.act(h[:, :-1]), self.feel(h[:, :-1])[..., 0]


def know_self(person, worth, seed, updates=600):
    torch.manual_seed(seed)
    with torch.no_grad():
        past = live(person, worth, Bonds(1500, 60_000_000 + seed), 1500, 60, None)
        test = live(person, worth, Bonds(800, 61_000_000, test=True), 800, 60, None)
    mirror = Mirror()
    optimizer = torch.optim.Adam(mirror.parameters(), lr=1e-2)
    for _ in range(updates):
        pick = torch.randint(1500, (64,))
        run = {k: past[k][pick] for k in ("reply", "gaps", "ahead", "d")}
        act, feel = mirror(run)
        loss = (cross_entropy(act.flatten(0, 1), run["reply"][:, 1:].flatten())
                + 5 * ((feel - (run["d"][:, 1:] - run["d"][:, :-1])) ** 2).mean())
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        act, feel = mirror(test)
        p, real = act.softmax(-1)[:, 15:], test["reply"][:, 16:]
        sure, guess = p.max(-1)
        right = (guess == real).float()
        usual = torch.bincount(past["reply"].flatten(), minlength=len(REPLIES)).argmax()
        bins = (sure * 10).long()
        off = sum(((right[bins == b].mean() - sure[bins == b].mean()).abs() * (bins == b).float().mean()).item()
                  for b in bins.unique())
        change = (test["d"][:, 1:] - test["d"][:, :-1])[:, 15:]
        return {"knows_what_she_will_do": right.mean().item(),
                "same_as_last": (test["reply"][:, 15:-1] == real).float().mean().item(),
                "most_usual": (real == usual).float().mean().item(), "miscalibrated": off,
                "feels_coming": torch.corrcoef(torch.stack((feel[:, 15:].flatten(), change.flatten())))[0, 1].item()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    torch.set_num_threads(1)
    began, home = time.time(), Path("runs")
    person, worth = Person(), Worth()
    person.load_state_dict(torch.load(home / f"person-{args.seed}.pt"))
    worth.load_state_dict(torch.load(home / f"worth-full-{args.seed}.pt"))
    person.requires_grad_(False), worth.requires_grad_(False)
    out = {"seed": args.seed, "personality": personality(person, worth, args.seed),
           "self": know_self(person, worth, args.seed)}
    out["new_people"] = new_people(args.seed)
    print(json.dumps({**out, "seconds": round(time.time() - began)}))
