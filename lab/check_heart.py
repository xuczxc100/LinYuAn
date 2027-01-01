"""第 3、4 關的檢驗：感受和決定是不是真的來自經歷。

    python -m lab.check_heart --seed 0
"""
import argparse
import json
import time
from pathlib import Path

import torch

from lya.mind import HOUR, MINUTE, Mind

from .bonds import HELD_OUT, KINDS, MODE, MODES, MUST, REPLIES, SAID, said
from .heart import ASK, DEMAND, NEEDS, REFUSE, Bonds, Needs, Person, Self, Worth, learn_people, learn_worth, live, surprise

TEST, PAST = 940_000, 30


class Forgetful(Person):
    """每句話之後就忘了對方是誰。"""

    def step(self, seen, reply, told, gap, h):
        return torch.zeros_like(super().step(seen, reply, told, gap, h))


def kinds(mode, test=True):
    return [k for k in range(KINDS) if MODES[MODE[k]] == mode and bool(HELD_OUT[k]) == test]


def line(what, feeling):
    return SAID.index(what) * 3 + feeling


def after(person, worth, mode, seed, people=400, test=True):
    """和某種人真的相處一段時間之後的她。"""
    me, world = Self(person, worth, people), Bonds(people, seed, kinds=kinds(mode, test))
    for _ in range(PAST):
        me.hear(world.say())
        reply = me.choose()
        me.act(reply, *world.answer(reply))
    return me


def then(me, lines, same_needs=True):
    """接著聽到一模一樣的話。same_needs：需求也調成一樣，只剩下「對這個人的記憶」不同。"""
    people = len(me.h)
    if same_needs:
        me.gaps, me.ahead = torch.full_like(me.gaps, .4), torch.zeros(people)
    me.reply = None
    none = torch.zeros(people, dtype=torch.long)
    v = d = None
    for i, words in enumerate(lines):
        if i:
            me.act(torch.zeros(people, dtype=torch.long), none, none)
        was = (me.d, me.v) if i else (None, None)
        v = me.hear(torch.full((people,), words))
        d = was[0] - me.d + .95 * v - was[1] if i else None
    return {"outlook": v - me.d, "delta": d, "near": Needs.closeness(me.judged), "reply": me.choose(), "view": me.judged.softmax(-1)}


def steady(person, worth, lines):
    """同一個陌生人一直說同樣的話，每句的落差。"""
    me, out, none = Self(person, worth, 1), [], torch.zeros(1, dtype=torch.long)
    for i, words in enumerate(lines):
        if i:
            d, v = me.d, me.v
            me.act(none, none, none)
        now = me.hear(torch.tensor([words]))
        if i:
            out.append((d - me.d + .95 * now - v).item())
    return out


LIVE = {"warm": "affection", "harsh": "insult", "sad": "share_bad", "plain": "chat", "sorry": "apology",
        "demand": "request", "tell": "share_good", "stop": "withdraw"}
AS_REPLY = {"answer": "answer", "share_feeling": "answer", "bring_up": "answer", "celebrate": "play", "clarify": "ask",
            "explore": "ask", "comfort": "comfort", "make_peace": "comfort", "apologize": "comfort",
            "set_boundary": "refuse", "disagree": "refuse", "respect_boundary": "space"}


class LiveRules:
    """線上版本在同樣的世界裡會怎麼回應。"""

    def __init__(self, people):
        self.minds, self.now, self.turn = [Mind() for _ in range(people)], [0.0] * people, 0

    def __call__(self, me, world):
        self.turn += 1
        out = []
        for i, mind in enumerate(self.minds):
            what, feeling = SAID[me.seen[i] // 3], (-.6, 0.0, .6)[me.seen[i] % 3]
            self.now[i] += 30 * MINUTE
            e = {"id": self.turn, "kind": "message", "person": "a", "time": self.now[i], "text": "", "reading": {
                "act": LIVE[what], "novelty": .4, "relevance": .7, "certainty": .8, "controllability": .5,
                "social_significance": .5, "expectedness": .5, "goal_congruence": feeling, "their_feeling": feeling,
                "responsibility": "other", "facts": [], "romance": "none", "against": .6 if what == "demand" else 0.0}}
            mind.feel(e)
            e["decision"] = mind.decide(e)
            mind.acted(e)
            out.append(REPLIES.index(AS_REPLY[e["decision"]["action"]]))
        out = torch.tensor(out)
        ok = MUST[said(me.seen)].gather(1, out[:, None])[:, 0]
        return torch.where(ok, out, REPLIES.index("space"))


def unease(run):
    return run["d"][:, 10:].mean().item()


@torch.no_grad()
def feelings(person, worth, base=TEST, test=True):
    go = lambda mode, lines, n: then(after(person, worth, mode, base + n, test=test), lines)
    harsh, sorry, demand = line("harsh", 0), line("sorry", 0), line("demand", 1)
    plain, warm = line("plain", 1), line("warm", 2)
    joke, hurt = go("teases", [plain, harsh], 1), go("relapses", [plain, harsh], 2)
    mends, again = go("mends", [harsh, harsh, sorry], 3), go("relapses", [harsh, harsh, sorry], 4)
    kind, taker = go("respects", [plain, demand], 5), go("takes", [plain, demand], 6)
    same = steady(person, worth, [warm] * 20)
    used_to_warm, used_to_plain = steady(person, worth, [warm] * 12 + [plain])[-1], steady(person, worth, [plain] * 13)[-1]
    share = lambda x, a: (x["reply"] == a).float().mean().item()
    return {"harsh_means_hurt_joker": joke["view"][:, 3].mean().item(), "harsh_means_hurt_hurtful": hurt["view"][:, 3].mean().item(),
            "harsh_outlook_joker": joke["outlook"].mean().item(), "harsh_outlook_hurtful": hurt["outlook"].mean().item(),
            "harsh_felt_joker": joke["delta"].mean().item(), "harsh_felt_hurtful": hurt["delta"].mean().item(),
            "sorry_outlook_mender": mends["outlook"].mean().item(), "sorry_outlook_relapser": again["outlook"].mean().item(),
            "warm_first": sum(same[:3]) / 3, "warm_later": sum(same[-3:]) / 3,
            "plain_after_warm": used_to_warm, "plain_after_plain": used_to_plain,
            "refuse_respectful": share(kind, REFUSE), "refuse_taker": share(taker, REFUSE)}


@torch.no_grad()
def foresight(person, worth, base=TEST, test=True, people=1500, ahead=40):
    """她對前景的預感準不準。

    先相處一段時間，再把需求調成一樣，所以差別只能來自她對這個人的記憶；
    接著真的過下去，和後來的不適相比（相關係數）。對照是只看眼前這句話與現在的不適。
    """
    me, world = Self(person, worth, people), Bonds(people, base + 60, test)
    for _ in range(PAST):
        me.hear(world.say())
        reply = me.choose()
        me.act(reply, *world.answer(reply))
    me.gaps, me.ahead, me.reply = torch.full_like(me.gaps, .4), torch.zeros(people), None
    v = me.hear(world.say())
    outlook, now, words = v - me.d, -me.d, me.seen
    later = 0
    for i in range(ahead):
        reply = me.choose()
        me.act(reply, *world.answer(reply))
        me.hear(world.say())
        later = later - .95 ** i * me.d
    same = lambda x: torch.corrcoef(torch.stack((x, later)))[0, 1].item()
    usual = torch.zeros(24).index_add_(0, words, later) / torch.bincount(words, minlength=24).clamp_min(1)
    return {"outlook_true": same(outlook), "only_now_true": same(now), "only_words_true": same(usual[words])}


@torch.no_grad()
def letdown(person, worth, base=TEST, test=True, people=800, steps=60):
    """同樣一句平淡的話：原本期待溫暖時，是不是比原本就沒期待時更失落。取自真實的相處，不是排好的台詞。"""
    run = live(person, worth, Bonds(people, base + 70, test), people, steps, None)
    warm = person.out(run["h"][:, 1:]).softmax(-1)[..., :3].sum(-1)
    plain = (run["seen"][:, 1:] == line("plain", 1)).clone()
    plain[:, :20] = False
    felt, hoped = surprise(run)[plain], warm[plain]
    low, high = hoped.quantile(torch.tensor([1 / 3, 2 / 3]))
    return {"plain_hoped_warm": felt[hoped >= high].mean().item(), "plain_hoped_little": felt[hoped <= low].mean().item()}


@torch.no_grad()
def choices(person, worth, base=TEST, test=True, people=300, steps=60):
    run = lambda policy=None, w=worth, p=person, **k: live(p, w, Bonds(people, base + 50, test), people, steps, policy, **k)
    own = run()
    fixed = {r: unease(run(lambda me, _, a=a: torch.where(MUST[said(me.seen)][:, a], a, REPLIES.index("space"))))
             for a, r in enumerate(REPLIES)}
    sure = -(own["judged"].softmax(-1) * own["judged"].log_softmax(-1)).sum(-1)
    free = MUST[said(own["seen"])][..., ASK] & (said(own["seen"]) != DEMAND)
    low, high = sure[free].quantile(torch.tensor([1 / 3, 2 / 3]))
    asks = lambda where: (own["reply"][where & free] == ASK).float().mean().item()
    demanded = said(own["seen"]) == DEMAND
    ok = MUST[said(own["seen"])].gather(2, own["reply"][..., None])
    return {"own": unease(own), "random": unease(run(lambda me, w: w.any_reply())),
            "best_fixed": min(fixed.values()), "which_fixed": min(fixed, key=fixed.get),
            "live_rules": unease(run(LiveRules(people))), "without_asking": unease(run(without=(ASK,))), "with_news": unease(run(news=True)),
            "ask_when_sure": asks(sure <= low), "ask_when_unsure": asks(sure >= high),
            "news_when_sure": own["news"][(sure <= low) & free].mean().item(),
            "news_when_unsure": own["news"][(sure >= high) & free].mean().item(),
            "refuse_when_asked_of": (own["reply"][demanded] == REFUSE).float().mean().item(),
            "refuse_otherwise": (own["reply"][~demanded] == REFUSE).float().mean().item(),
            "broke_a_limit": int((~ok).sum()),
            "replies": [round(x, 3) for x in (torch.bincount(own["reply"].flatten(), minlength=6) / own["reply"].numel()).tolist()]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--part", choices=["full", "forgetful", "adopted", "untrained", *(f"without-{n}" for n in NEEDS)], default="full")
    parser.add_argument("--dev", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    began, home = time.time(), Path("runs")
    home.mkdir(exist_ok=True)
    saved = home / f"person-{args.seed}.pt"
    if saved.exists():
        person = Person()
        person.load_state_dict(torch.load(saved))
        person.requires_grad_(False)
    else:
        person = learn_people(args.seed)
        torch.save(person.state_dict(), saved)
    if args.part == "forgetful":
        person.__class__ = Forgetful
    if args.part.startswith("without-"):        # 從頭到尾都不在意這種需求
        Needs.weight[NEEDS.index(args.part[8:])] = 0
    if args.part == "untrained":                # 沒學過的感受網路，抽三次
        draws = []
        for i in range(3):
            torch.manual_seed(1000 * (args.seed + 1) + i)
            worth = Worth().requires_grad_(False)
            draws.append({"feelings": feelings(person, worth), "foresight": foresight(person, worth), "letdown": letdown(person, worth)})
        print(json.dumps({"seed": args.seed, "part": "untrained", "draws": draws}))
        raise SystemExit
    if args.part == "adopted":                  # 拿掉沒過關的資訊價值，用同樣的權重再考一次
        worth = Worth().requires_grad_(False)
        worth.load_state_dict(torch.load(home / f"worth-full-{args.seed}.pt"))
    else:
        worth = learn_worth(person, args.seed)
        torch.save(worth.state_dict(), home / f"worth-{args.part}-{args.seed}.pt")
    where = {"base": 830_000, "test": False} if args.dev else {}
    out = {"seed": args.seed, "part": args.part, "dev": args.dev}
    if args.part != "forgetful":
        torch.manual_seed(args.seed)
        out["feelings"] = feelings(person, worth, **where)
        if not args.part.startswith("without-"):
            out["foresight"] = foresight(person, worth, **where)
            out["letdown"] = letdown(person, worth, **where)
            out["feelings_untrained"] = feelings(person, Worth().requires_grad_(False), **where)
        out["choices"] = choices(person, worth, **where)
    else:
        with torch.no_grad():
            out["own"] = unease(live(person, worth, Bonds(300, where.get("base", TEST) + 50, not args.dev), 300, 60, None))
    print(json.dumps({**out, "seconds": round(time.time() - began)}))
