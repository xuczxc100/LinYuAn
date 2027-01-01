"""感受與決定：需求的預期改變產生感受，想像後果來選擇回應。

人工給定的只有 `Needs` 裡的東西（見 docs/DESIGN.md 第 1 節）。這裡沒有任何情緒名稱，
也沒有「聽到某種話就如何」的規則：一句話代表什麼，來自從對方的說明裡學會的判斷。
"""
from functools import partial

import torch
from torch import nn
from torch.nn.functional import cross_entropy, one_hot

from . import bonds
from .bonds import MUST, PHASES, REPLIES, SAID, SEEN, STATES, said
from .bond_minds import INPUTS, notice

Bonds, meet = partial(bonds.Bonds, minds=True), partial(bonds.meet, minds=True)   # 無故拒絕人，人會在意
ASK, REFUSE = REPLIES.index("ask"), REPLIES.index("refuse")
HARSH, DEMAND, TELL = (SAID.index(x) for x in ("harsh", "demand", "tell"))
WARM, HURTING = PHASES.index("warm"), PHASES.index("hurting")
NEEDS = ("novelty", "competence", "connection", "autonomy")
GAMMA = .95
TOLD = len(PHASES) + 1                         # 對方沒說明，或說了六種階段之一
# 她能想像的做法：六種回應，其中「問」再分成得到哪種說明
WAYS = [(a, 0) for a in range(len(REPLIES))] + [(ASK, t) for t in range(1, TOLD)]


class Person(nn.Module):
    """對一個人的理解：猜下一句，也猜他現在到底是怎麼回事（只從對方親口說明過的例子學）。"""

    def __init__(self, hidden=32):
        super().__init__()
        self.hidden = hidden
        self.memory = nn.GRU(INPUTS, hidden, batch_first=True)
        self.out = nn.Linear(hidden, SEEN)
        self.view = nn.Linear(hidden, STATES)
        self.said = nn.Embedding(SEEN, STATES)

    def step(self, seen, reply, told, gap, h):
        x = notice({"seen": seen[:, None], "reply": reply[:, None], "told": told[:, None], "gap": gap[:, None]})
        return self.memory(x, h[None])[1][0]

    def judge(self, h, seen):
        return self.view(h) + self.said(seen)


def learn_people(seed, updates=2000, people=128, rate=1e-2, at_once=64, mind=None):
    torch.manual_seed(seed)
    mind = mind or Person()
    optimizer = torch.optim.Adam(mind.parameters(), lr=rate)
    plan = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, updates, rate / 20)
    for step in range(updates):
        if step % at_once == 0:
            crowd = meet(people * at_once, 10_000_000 * (seed + 1) + step)
        life = {k: v[step % at_once * people:(step % at_once + 1) * people] for k, v in crowd.items()}
        h = mind.memory(notice(life))[0]
        before = torch.cat((torch.zeros_like(h[:, :1]), h[:, :-1]), 1)
        told = life["told"] > 0
        loss = (cross_entropy(mind.out(h[:, :-1]).flatten(0, 1), life["seen"][:, 1:].flatten())
                + .3 * cross_entropy(mind.judge(before[told], life["seen"][told]), life["told"][told] - 1))
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(mind.parameters(), 1.0)
        optimizer.step()
        plan.step()
    return mind.requires_grad_(False)


class Needs:
    """四種天生的需求。新鮮和連結會隨時間變大；能力和自主只在看走眼、被侵犯時變大，時間會慢慢平復。"""
    GROWS = torch.tensor([.015, -.01, .02, -.01])
    LONG = 4.0                                  # 隔很久時，時間的影響是平常的幾倍
    weight = torch.full((len(NEEDS),), 1.0)     # 總和固定為 4，人格只能改變比例

    @staticmethod
    def learnt(after, before):
        """新鮮：對這個人的看法改變了多少（KL）。"""
        p, q = after.log_softmax(-1), before.log_softmax(-1)
        return (.3 * (p.exp() * (p - q)).sum(-1)).clamp(0, .2)

    @staticmethod
    def told_something(seen):
        """新鮮：對方說了自己的新鮮事。"""
        return torch.where(said(seen) == TELL, .15, 0.0)

    @staticmethod
    def mastery(ahead):
        """能力：最近是不是和她自以為的一樣懂。比自以為的差，就是看走眼。

        不和陌生人比：那樣只有特別的人才有回報，她會覺得平穩的朋友無趣。
        """
        return (.1 * ahead).clamp(-.1, .1)

    @staticmethod
    def understood(judged, told):
        """連結：對方說明之後才發現完全誤會，缺口變大。本來就懂不加分，否則她會一直要人解釋。"""
        right = judged.softmax(-1).gather(-1, (told - 1).clamp_min(0)[..., None])[..., 0]
        return torch.where(told > 0, .6 * (right - 1 / STATES).clamp_max(0), 0.0)

    @staticmethod
    def closeness(judged):
        """連結：她判斷對方是靠近她，還是想傷害她。同一句話怎麼算，取決於她的判斷。"""
        p = judged.softmax(-1)
        return .1 * p[..., WARM] - .2 * p[..., HURTING]

    @staticmethod
    def heeded(asked_of, reply, seen):
        """自主：對方要求時，拒絕後被聽進去就補上，被無視就變大；違心照做也變大一些。"""
        refused, wanted = reply == REFUSE, asked_of == DEMAND
        ignored = (said(seen) == HARSH) | (said(seen) == DEMAND)
        return torch.where(wanted & refused, torch.where(ignored, -.25, .25), torch.where(wanted, -.1, 0.0))


class Worth(nn.Module):
    """預期：從現在起，每種需求帶來的不適各會減少或增加多少。

    分開預期，人格改變需求的比重時就不必重學，也說得出難過是因為哪一種需求。
    """

    def __init__(self, hidden=32, knows_person=True, people_size=32):
        super().__init__()
        self.knows = knows_person
        self.of_person = nn.Linear(people_size, hidden, bias=False)
        self.of_words = nn.Embedding(SEEN, hidden)
        self.of_now = nn.Linear(STATES + len(NEEDS) * 2 + 1, hidden)
        self.out = nn.Linear(hidden, len(NEEDS))
        nn.init.normal_(self.of_words.weight, 0, .1)

    def forward(self, h, seen, judged, gaps, ahead):
        """h 可以少一些維度再自動展開，所以想像很多種下一句時不必重算對這個人的部分。"""
        now = self.of_now(torch.cat((judged.softmax(-1), gaps, gaps ** 2, ahead[..., None]), -1))
        whole = now + self.of_words(seen)
        if self.knows:
            whole = whole + self.of_person(h)
        return self.out(whole.tanh())


class Self:
    """她此刻的內在狀態，以及一次相處中的一步。"""

    def __init__(self, person, worth, people, weight=None, gaps=None):
        self.person, self.worth = person, worth
        self.weight = Needs.weight if weight is None else weight
        self.h = torch.zeros(people, person.hidden)
        self.gaps = torch.full((people, len(NEEDS)), .4) if gaps is None else gaps
        self.ahead = torch.zeros(people)        # 最近猜得比自以為的準多少
        self.reply = self.asked_of = None

    def hear(self, seen):
        """聽到一句話：更新需求，算出現在的預期。"""
        gaps, self.ahead = self._hear(seen, self.h, self.gaps, self.ahead, self.asked_of, self.reply)
        self.gaps, self.seen = gaps, seen
        self.judged = self.person.judge(self.h, seen)
        self.each = self.worth(self.h, seen, self.judged, gaps, self.ahead)
        self.v, self.d = (self.each * self.weight).sum(-1), (gaps ** 2 * self.weight).sum(-1)
        return self.v

    def _hear(self, seen, h, gaps, ahead, asked_of, reply):
        guess = self.person.out(h).log_softmax(-1)
        hoped = (guess.exp() * guess).sum(-1)       # 她自以為會猜得多準
        known = guess.expand(*seen.shape, SEEN).gather(-1, seen[..., None])[..., 0]
        first = reply is None
        ahead = ahead if first else .8 * ahead + .2 * (known - hoped)
        fill = torch.zeros_like(gaps)
        fill[..., 0] = Needs.told_something(seen)
        fill[..., 1] = Needs.mastery(ahead)
        fill[..., 2] = Needs.closeness(self.person.judge(h, seen))
        if not first:
            fill[..., 3] = Needs.heeded(asked_of, reply, seen)
        return (gaps - fill).clamp(0, 1), ahead

    def _reply(self, reply, told, gap, seen, h, gaps, judged):
        new = self.person.step(seen, reply, told, gap, h)
        fill = torch.zeros_like(gaps)
        fill[..., 0] = Needs.learnt(self.person.out(new), self.person.out(h))
        fill[..., 2] = Needs.understood(judged, told)
        grows = Needs.GROWS * torch.where(gap == 1, Needs.LONG, 1.0)[..., None]
        return new, (gaps + grows - fill).clamp(0, 1)

    @torch.no_grad()
    def imagine(self):
        """每種回應之後大概會如何：(期望值, 不確定)。問問題的價值來自想像聽到說明之後會怎樣。"""
        n, w, s = len(self.seen), len(WAYS), SEEN
        each = lambda x: x[:, None].expand(n, w, *x.shape[1:]).flatten(0, 1)
        reply, told = (torch.tensor(x).repeat(n) for x in zip(*WAYS))
        none = torch.zeros_like(reply)
        h, gaps = self._reply(reply, told, none, each(self.seen), each(self.h), each(self.gaps), each(self.judged))
        chance = self.person.out(h).softmax(-1)
        wide = lambda x: x[:, None]            # 多一維給「下一句」，靠自動展開共用計算
        nxt = torch.arange(s).expand(n * w, s)
        g2, ahead = self._hear(nxt, wide(h), wide(gaps).expand(-1, s, -1), wide(each(self.ahead)),
                               wide(said(each(self.seen))), wide(reply))
        v = self.worth(wide(h), nxt, self.person.judge(wide(h), nxt), g2, ahead)
        value = self.d.repeat_interleave(w)[:, None] + ((GAMMA * v - g2 ** 2) * self.weight).sum(-1)
        mean = (chance * value).sum(-1)
        spread = (chance * (value - mean[:, None]) ** 2).sum(-1)
        mean, spread = mean.view(n, w), spread.view(n, w)
        tells = torch.cat((torch.full((n, 1), .3), .7 * self.judged.softmax(-1)), 1)
        asks = torch.cat((mean[:, [ASK]], mean[:, len(REPLIES):]), 1)
        out = mean[:, :len(REPLIES)].clone()
        out[:, ASK] = (tells * asks).sum(1)
        self.news = (tells * asks).sum(1) - asks[:, 0]      # 聽到說明比沒聽到好多少：資訊的價值
        return out, spread[:, :len(REPLIES)].sqrt()

    def choose(self, rng=None, heat=0.0, without=(), news=False):
        """底線先決定能選什麼，再選想像中最好的。"""
        value, _ = self.imagine()
        if not news:                                # 不把「問了會聽到說明」算進去
            value[:, ASK] -= self.news
        allowed = MUST[said(self.seen)].clone()
        for a in without:
            allowed[:, a] = False
        value = value.masked_fill(~allowed, -1e9)
        if heat and rng is not None:
            return torch.multinomial((value / heat).softmax(-1), 1, generator=rng).squeeze(1)
        return value.argmax(-1)

    def act(self, reply, told, gap):
        self.h, self.gaps = self._reply(reply, told, gap, self.seen, self.h, self.gaps, self.judged)
        self.reply, self.asked_of = reply, said(self.seen)


def live(person, worth, world, people, steps, policy, heat=0.0, rng=None, weight=None, without=(), news=False):
    """過一段日子。回傳每一步的紀錄，包含可以用來學習的落差。"""
    me, keep = Self(person, worth, people, weight), []
    me.news = torch.zeros(people)
    for _ in range(steps):
        phase, seen = world.phase, world.say()
        v = me.hear(seen)
        reply = me.choose(rng, heat, without, news) if policy is None else policy(me, world)
        row = {"seen": seen, "phase": phase, "reply": reply, "h": me.h, "judged": me.judged, "gaps": me.gaps,
               "ahead": me.ahead, "v": v, "d": me.d, "news": me.news}
        told, gap = world.answer(reply)
        me.act(reply, told, gap)
        keep.append({**row, "told": told, "gap": gap})
    return {k: torch.stack([r[k] for r in keep], 1) for k in keep[0]}


def surprise(run):
    """δ：事情比她預期的好或壞多少。"""
    return run["d"][:, :-1] - run["d"][:, 1:] + GAMMA * run["v"][:, 1:] - run["v"][:, :-1]


def learn_worth(person, seed, rounds=100, people=96, steps=40, knows_person=True, weight=None, rate=1e-2, lessons=40, recent=20):
    """邊過日子邊從落差學習（時序差分）。一開始多嘗試，後來多照自己的判斷。"""
    torch.manual_seed(seed + 777)
    worth = Worth(knows_person=knows_person)
    slow_copy = Worth(knows_person=knows_person)
    slow_copy.load_state_dict(worth.state_dict())
    optimizer = torch.optim.Adam(worth.parameters(), lr=rate)
    rng, kept = torch.Generator().manual_seed(seed + 778), []
    for i in range(rounds):
        heat = .3 * (1 - i / rounds) + .03
        with torch.no_grad():
            run = live(person, worth, Bonds(people, 20_000_000 * (seed + 1) + i), people, steps, None, heat, rng, weight)
        kept = [*kept, run][-recent:]
        for _ in range(lessons):
            r = kept[torch.randint(len(kept), (), generator=rng)]
            pick = torch.randint(people, (64,), generator=rng)
            s = [r[k][pick] for k in ("h", "seen", "judged", "gaps", "ahead")]
            with torch.no_grad():
                later = slow_copy(*s)[:, 1:]
                pain = r["gaps"][pick] ** 2
                aim = pain[:, :-1] - pain[:, 1:] + GAMMA * later
            loss = ((worth(*s)[:, :-1] - aim) ** 2).sum(-1).mean()
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(worth.parameters(), 1.0)
            optimizer.step()
        with torch.no_grad():
            for a, b in zip(slow_copy.parameters(), worth.parameters()):
                a.lerp_(b, .3)
    return worth.requires_grad_(False)
