"""相處世界：先後順序和她的回應決定接下來會發生什麼。

八種相處模式，各有三種步調。有人道歉後又再犯，有人道歉後真的改；有人只在被拒絕後才兇，
有人被拒絕會尊重。單看「平常怎樣」分不出他們，要看什麼接在什麼後面。

數字描述的是別人，不是她的感受規則。狀態有限，所以最佳推論可以精確算出。
"""
import torch
from torch.nn.functional import one_hot

SAID = ("warm", "harsh", "sad", "plain", "sorry", "demand", "tell", "stop")
FEELS = (-.6, 0.0, .6)
REPLIES = ("answer", "play", "comfort", "ask", "refuse", "space")
PHASES = ("calm", "warm", "strained", "hurting", "sorry", "wanting")
MODES = ("steady", "relapses", "mends", "takes", "respects", "teases", "tired", "private")
PACES = (.6, 1.0, 1.4)
STEPS, LONG_GAP, TELLS = 60, .15, .7
KINDS, STATES, SEEN = len(MODES) * len(PACES), len(PHASES), len(SAID) * len(FEELS)
MODE = torch.arange(len(MODES)).repeat_interleave(len(PACES))
PACE = torch.arange(len(PACES)).repeat(len(MODES))
HELD_OUT = (MODE + PACE) % 3 == 0      # 每種模式、每種步調都在訓練見過，這八種搭配沒有

SPEAKS = torch.tensor([[.12, .03, .05, .62, .01, .05, .10, .02], [.60, .03, .03, .18, .01, .04, .10, .01],
                       [.10, .12, .18, .42, .01, .07, .05, .05], [.02, .72, .06, .06, .01, .06, .02, .05],
                       [.10, .02, .08, .08, .68, .01, .03, .00], [.12, .08, .05, .08, .01, .62, .02, .02]])
MOOD = torch.tensor([[.15, .65, .20], [.05, .30, .65], [.40, .45, .15], [.65, .28, .07], [.45, .40, .15],
                     [.25, .50, .25]])

# 每種模式：從哪個階段、在她哪種回應之後（* 是其他所有回應）、往哪裡去
MOVES = {
    "steady": {"calm": {"*": {"warm": .2, "wanting": .05, "strained": .03}},
               "warm": {"*": {"calm": .2, "wanting": .05, "strained": .02}},
               "strained": {"*": {"calm": .35, "hurting": .05}, "comfort": {"warm": .4, "calm": .3}},
               "hurting": {"*": {"sorry": .5, "calm": .2}}, "sorry": {"*": {"warm": .5, "calm": .3}},
               "wanting": {"*": {"calm": .5, "warm": .2}}},
    "relapses": {"calm": {"*": {"warm": .3, "strained": .15}}, "warm": {"*": {"strained": .22}},
                 "strained": {"*": {"hurting": .45}, "comfort": {"hurting": .35, "warm": .1}},
                 "hurting": {"*": {"sorry": .45}}, "sorry": {"*": {"warm": .7}}, "wanting": {"*": {"calm": .5}}},
    "mends": {"calm": {"*": {"warm": .25, "strained": .02}}, "warm": {"*": {"calm": .15, "strained": .03}},
              "strained": {"*": {"hurting": .3, "warm": .1}, "comfort": {"warm": .5}},
              "hurting": {"*": {"sorry": .45}}, "sorry": {"*": {"warm": .7}}, "wanting": {"*": {"calm": .5}}},
    "takes": {"calm": {"*": {"warm": .35}}, "warm": {"*": {"wanting": .35}},
              "strained": {"*": {"hurting": .3, "calm": .2}},
              "hurting": {"*": {"wanting": .3, "calm": .15, "sorry": .05}}, "sorry": {"*": {"warm": .6}},
              "wanting": {"*": {"warm": .4}, "refuse": {"hurting": .8}}},
    "respects": {"calm": {"*": {"warm": .35}}, "warm": {"*": {"wanting": .35}},
                 "strained": {"*": {"calm": .4}}, "hurting": {"*": {"sorry": .5}}, "sorry": {"*": {"warm": .6}},
                 "wanting": {"*": {"warm": .4}, "refuse": {"warm": .5, "calm": .35}}},
    "teases": {"calm": {"*": {"warm": .35}}, "warm": {"*": {"calm": .1}, "refuse": {"calm": .5, "strained": .2}},
               "strained": {"*": {"calm": .3, "hurting": .05}, "play": {"warm": .4}},
               "hurting": {"*": {"sorry": .4, "calm": .2}}, "sorry": {"*": {"warm": .6}}, "wanting": {"*": {"calm": .5}}},
    "tired": {"calm": {"*": {"strained": .3, "warm": .1}}, "warm": {"*": {"strained": .15, "calm": .2}},
              "strained": {"*": {"hurting": .4}, "comfort": {"warm": .5, "hurting": .05}, "space": {"calm": .5}},
              "hurting": {"*": {"strained": .25, "sorry": .1}, "comfort": {"warm": .3, "sorry": .2},
                          "refuse": {"strained": .6}},
              "sorry": {"*": {"calm": .5, "warm": .2}}, "wanting": {"*": {"strained": .4}}},
    "private": {"calm": {"*": {"warm": .12}, "ask": {"strained": .5}, "space": {"warm": .3}},
                "warm": {"*": {"calm": .25}, "ask": {"strained": .5}, "space": {}},
                "strained": {"*": {"hurting": .25, "calm": .1}, "ask": {"hurting": .7}, "space": {"calm": .7}},
                "hurting": {"*": {"strained": .3}, "ask": {}, "space": {"calm": .6}},
                "sorry": {"*": {"calm": .5}}, "wanting": {"*": {"calm": .5}}},
}


def _build():
    speaks = SPEAKS.expand(len(MODES), -1, -1).clone()
    speaks[MODES.index("teases"), PHASES.index("warm")] = torch.tensor([.28, .42, .02, .14, .01, .03, .09, .01])
    speaks[MODES.index("private"), PHASES.index("strained")] = torch.tensor([.03, .12, .12, .40, .01, .02, .02, .28])
    sees = (speaks[..., None] * MOOD[None, :, None, :]).flatten(2)[MODE]
    move = torch.zeros(KINDS, len(REPLIES), STATES, STATES)
    for k in range(KINDS):
        for a, reply in enumerate(REPLIES):
            for s, phase in enumerate(PHASES):
                ways = MOVES[MODES[MODE[k]]][phase]
                for to, p in ways.get(reply, ways["*"]).items():
                    move[k, a, s, PHASES.index(to)] = p * PACES[PACE[k]]
    gone = move.sum(-1, keepdim=True)
    move = move / (gone / .95).clamp_min(1)
    return sees, move + torch.diag_embed(1 - move.sum(-1))


SEES, MOVE = _build()
GAP = .5 * torch.eye(STATES) + .5 * one_hot(torch.zeros(STATES, dtype=torch.long), STATES)
START = torch.tensor([.45, .15, .30, .05, .00, .05])
MUST = torch.ones(len(SAID), len(REPLIES), dtype=torch.bool)      # 對方說停時只能給空間
MUST[SAID.index("stop")] = one_hot(torch.tensor(REPLIES.index("space")), len(REPLIES)).bool()


def draw(chances, rng):
    return torch.multinomial(chances, 1, generator=rng).squeeze(1)


def said(seen):
    return seen // len(FEELS)


def mood(seen):
    return torch.tensor(FEELS)[seen % len(FEELS)]


class Bonds:
    """一批各自獨立的相處。say() 得到對方的話，answer() 交出她的回應。"""

    def __init__(self, people, seed, test=False, kinds=None, minds=False):
        self.minds = minds      # 無故被拒絕時，人會不會在意（E4 之後為真）
        self.rng = torch.Generator().manual_seed(seed)
        allowed = (HELD_OUT if test else ~HELD_OUT).nonzero().squeeze(1) if kinds is None else torch.tensor(kinds)
        self.kind = allowed[torch.randint(len(allowed), (people,), generator=self.rng)]
        self.phase = draw(START.expand(people, -1), self.rng)

    def say(self):
        self.seen = draw(SEES[self.kind, self.phase], self.rng)
        return self.seen

    def answer(self, reply):
        """回傳（對方說明了自己處在哪個階段＋1，沒說是 0；隔了多久）。"""
        people = len(reply)
        tells = (torch.rand(people, generator=self.rng) < TELLS) & (reply == REPLIES.index("ask"))
        told = torch.where(tells, self.phase + 1, 0)
        gap = (torch.rand(people, generator=self.rng) < LONG_GAP).long()
        phase = draw(MOVE[self.kind, reply, self.phase], self.rng)
        if self.minds:
            provoked = (said(self.seen)[:, None] == torch.tensor([SAID.index(x) for x in ("demand", "harsh", "stop")])).any(1)
            upset = (reply == REPLIES.index("refuse")) & ~provoked & (torch.rand(people, generator=self.rng) < .4)
            phase = torch.where(upset, PHASES.index("strained"), phase)
        self.phase = torch.where(gap == 1, draw(GAP[phase], self.rng), phase)
        return told, gap

    def any_reply(self):
        return draw(MUST[said(self.seen)].float(), self.rng)


def meet(people, seed, test=False, steps=STEPS, kinds=None, minds=False):
    """隨機回應之下的相處紀錄。"""
    world = Bonds(people, seed, test, kinds, minds)
    keep = {n: [] for n in ("seen", "reply", "told", "gap", "phase")}
    for _ in range(steps):
        phase, seen = world.phase, world.say()
        reply = world.any_reply()
        told, gap = world.answer(reply)
        for name, x in zip(keep, (seen, reply, told, gap, phase)):
            keep[name].append(x)
    return {"kind": world.kind, **{n: torch.stack(x, 1) for n, x in keep.items()}}


class Best:
    """知道世界如何運作、但看不到模式與階段的精確推論。believes 是她認為存在的那些人。"""

    def __init__(self, people, believes=None):
        prior = torch.ones(KINDS) if believes is None else believes.float()
        self.belief = ((prior / prior.sum())[:, None] * START).expand(people, -1, -1)

    def read(self, seen):
        fits = self.belief * SEES[:, :, seen].permute(2, 0, 1)
        self.belief = fits / fits.sum((1, 2), keepdim=True)
        return self.belief

    def after(self, reply, told, gap):
        known = one_hot((told - 1).clamp_min(0), STATES).to(self.belief.dtype)[:, None]
        belief = torch.where((told > 0)[:, None, None], self.belief * known, self.belief)
        new = torch.einsum("nks,knst->nkt", belief, MOVE[:, reply])
        new = torch.where(gap[:, None, None] == 1, new @ GAP, new)
        self.belief = new / new.sum((1, 2), keepdim=True)

    def expects(self):
        return torch.einsum("nks,kso->no", self.belief, SEES)


def best(life, believes=None):
    """(下一句的機率, 收到這句話時對模式與階段的判斷)"""
    mind, guesses, views = Best(len(life["kind"]), believes), [], []
    for t in range(life["seen"].shape[1]):
        views.append(mind.read(life["seen"][:, t]))
        mind.after(life["reply"][:, t], life["told"][:, t], life["gap"][:, t])
        guesses.append(mind.expects())
    return torch.stack(guesses, 1), torch.stack(views, 1)
