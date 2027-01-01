"""社會世界：許多性情不同的人，一句話的意思要靠相處才猜得到。

每個人有固定的性情（愛開玩笑、易怒、溫暖，各三級），以及會變的狀態（累不累、對她好不好感）。
她只看得到話說出來的樣子，看不到性情、狀態和真正的意思。同樣一句重話，可能是玩笑、累了、或敵意。
她的回應會改變對方的狀態；問清楚時，對方多半會說出真正的意思。

這裡的數字描述的是「別人」，不是她的感受規則。狀態有限，所以最佳推論可以精確算出。
"""
import torch

LOOKS, CUES, FEELS = ("warm", "harsh", "sad", "plain"), 2, (-.6, 0.0, .6)
MEANINGS = ("friendly", "tease", "vent", "hostile", "trouble", "neutral")
REPLIES = ("answer", "play", "comfort", "ask", "boundary")
STEPS, LONG_GAP, TELLS = 60, .2, .8
KINDS, STATES, SEEN = 27, 6, len(LOOKS) * CUES * len(FEELS)

_level = torch.tensor([0.0, .5, 1.0])
# 每種性情：愛開玩笑、易怒、溫暖
TEMPERS = torch.stack(torch.meshgrid(_level, _level, _level, indexing="ij"), -1).view(KINDS, 3)
_index = torch.cartesian_prod(*[torch.arange(3)] * 3)
# 九種性情組合只在測試出現；每一級本身在訓練都見過
HELD_OUT = _index.sum(1) % 3 == 0

LOOK = torch.tensor([[.80, .02, .02, .16], [.10, .80, .02, .08], [.02, .72, .20, .06],
                     [.01, .92, .01, .06], [.02, .08, .75, .15], [.06, .03, .03, .88]])
CUE = torch.tensor([.20, .22, .08, .10, .02, .05])
FEEL = torch.tensor([[.03, .27, .70], [.35, .40, .25], [.55, .33, .12],
                     [.55, .33, .12], [.80, .17, .03], [.10, .80, .10]])
# 每種意思下，每種回應讓好感上升、下降的機率
UP = torch.tensor([[.15, .25, .05, .05, .00], [.05, .35, .03, .08, .00], [.05, .02, .35, .15, .02],
                   [.03, .02, .10, .10, .25], [.08, .02, .35, .15, .00], [.08, .10, .03, .05, .00]])
DOWN = torch.tensor([[.02, .03, .05, .08, .40], [.08, .02, .10, .05, .35], [.12, .30, .02, .05, .25],
                     [.10, .25, .10, .10, .05], [.10, .30, .02, .05, .40], [.03, .06, .05, .05, .20]])


def _build():
    joke, fuse, warm = TEMPERS.T
    tired = torch.tensor([0., 0., 0., 1., 1., 1.])
    stance = torch.tensor([0., 1., 2., 0., 1., 2.])
    k = lambda x: x[:, None].expand(KINDS, STATES)
    s = lambda x: x[None].expand(KINDS, STATES)
    drive = torch.stack([1.2 * k(warm) + .7 * (s(stance) - 1),
                         -2.5 + 5 * k(joke) + .5 * (s(stance) - 1),
                         -3 + 3.5 * k(fuse) + 2 * s(tired),
                         -3 + 1.5 * k(fuse) + 2.5 * (s(stance) == 0),
                         -1.5 + 1.5 * s(tired) + .5 * k(warm), torch.ones(KINDS, STATES)], -1)
    meaning = drive.softmax(-1)
    seen = (LOOK[:, :, None, None] * torch.stack((1 - CUE, CUE), 1)[:, None, :, None]
            * FEEL[:, None, None, :]).flatten(1)
    up = (UP[None] * (.6 + .8 * warm)[:, None, None]).clamp_max(.9)
    down = (DOWN[None] * (.6 + .8 * fuse)[:, None, None]).clamp_max(.9)
    down = torch.minimum(down, 1 - up)
    rest = torch.tensor([[.9, .1], [.25, .75]])
    move = torch.zeros(KINDS, len(MEANINGS), len(REPLIES), STATES, STATES)
    for a in range(STATES):
        for b in range(STATES):
            t0, c0, t1, c1 = a // 3, a % 3, b // 3, b % 3
            at_top, at_low = float(c0 == 2), float(c0 == 0)
            p = (up if c1 == c0 + 1 else down if c1 == c0 - 1 else
                 1 - up * (1 - at_top) - down * (1 - at_low) if c1 == c0 else torch.zeros_like(up))
            move[:, :, :, a, b] = p * rest[t0, t1]
    gap = torch.zeros(STATES, STATES)   # 隔很久：休息過，好感往中間靠一點
    for a in range(STATES):
        c = a % 3
        for b in range(STATES):
            near = (.8 if b % 3 == c else .2 if b % 3 == 1 else 0) if c != 1 else float(b % 3 == 1)
            gap[a, b] = near * (.72, .28)[b // 3]
    return meaning, seen, move, gap


MEANING, SEES, MOVE, GAP = _build()
START = torch.tensor([.05, .6, .05, .02, .26, .02])


def draw(chances, rng):
    return torch.multinomial(chances, 1, generator=rng).squeeze(1)


def meet(people, seed, test=False, steps=STEPS):
    """一次產生許多人的相處紀錄。回傳看得到的部分與隱藏的答案；回應是隨機選的。"""
    rng = torch.Generator().manual_seed(seed)
    allowed = (HELD_OUT if test else ~HELD_OUT).nonzero().squeeze(1)
    kind = allowed[torch.randint(len(allowed), (people,), generator=rng)]
    state = draw(START.expand(people, -1), rng)
    keep = {n: [] for n in ("seen", "reply", "told", "gap", "meaning", "state")}
    for _ in range(steps):
        meaning = draw(MEANING[kind, state], rng)
        seen = draw(SEES[meaning], rng)
        reply = torch.randint(len(REPLIES), (people,), generator=rng)
        tells = (torch.rand(people, generator=rng) < TELLS) & (reply == REPLIES.index("ask"))
        gap = (torch.rand(people, generator=rng) < LONG_GAP).long()
        for name, x in zip(keep, (seen, reply, torch.where(tells, meaning + 1, 0), gap, meaning, state)):
            keep[name].append(x)
        state = draw(MOVE[kind, meaning, reply, state], rng)
        state = torch.where(gap == 1, draw(GAP[state], rng), state)
    return {"kind": kind, **{n: torch.stack(x, 1) for n, x in keep.items()}}


def parts(seen):
    """(樣子, 語氣記號, 心情)"""
    return seen // 6, seen // 3 % 2, seen % 3


class Best:
    """知道世界如何運作、但看不到隱藏狀態的精確推論。

    它相信 27 種性情一樣常見；只遇到其中一部分時，知道是哪一部分的人還能再準一點點。"""

    def __init__(self, people):
        self.belief = (torch.ones(KINDS, 1) / KINDS * START).expand(people, -1, -1)

    def read(self, seen):
        """看到一句話後，真正意思的機率。"""
        fits = self.belief[..., None] * MEANING[None] * SEES[:, seen].T[:, None, None, :]
        self.joint = fits / fits.sum((1, 2, 3), keepdim=True)
        return self.joint.sum((1, 2))

    def after(self, reply, told, gap):
        joint = self.joint
        known = torch.nn.functional.one_hot((told - 1).clamp_min(0), len(MEANINGS)).to(joint.dtype)
        joint = torch.where((told > 0)[:, None, None, None], joint * known[:, None, None], joint)
        new = torch.einsum("nksm,kmnst->nkt", joint, MOVE[:, :, reply])
        new = torch.where(gap[:, None, None] == 1, new @ GAP, new)
        self.belief = new / new.sum((1, 2), keepdim=True)

    def expects(self):
        """下一句話會是什麼樣子的機率。"""
        return torch.einsum("nks,ksm,mo->no", self.belief, MEANING, SEES)


def best(life, swap=None):
    """整段相處的最佳預測：(下一句的機率, 每句話真正意思的機率)。swap 換成別人的過去。"""
    people, steps = life["seen"].shape
    mind, guesses, meanings = Best(people), [], []
    for t in range(steps):
        meanings.append(mind.read(life["seen"][:, t]))
        mind.after(life["reply"][:, t], life["told"][:, t], life["gap"][:, t])
        guesses.append(mind.expects())
    return torch.stack(guesses, 1), torch.stack(meanings, 1)


def context(life):
    """只看眼前這一句時能用的資訊，編成一個號碼。"""
    return ((life["seen"] * len(REPLIES) + life["reply"]) * (len(MEANINGS) + 1) + life["told"]) * 2 + life["gap"]


CONTEXTS = SEEN * len(REPLIES) * (len(MEANINGS) + 1) * 2


def no_memory(people=60_000, rounds=5, seed=5_000_000):
    """不記得過去時的最佳預測：在大量訓練用的人身上直接數出來。"""
    count = torch.full((CONTEXTS, SEEN), 1e-3)
    means = torch.full((SEEN, len(MEANINGS)), 1e-3)
    for i in range(rounds):
        life = meet(people, seed + i)
        cell = context(life)[:, :-1] * SEEN + life["seen"][:, 1:]
        count += torch.bincount(cell.flatten(), minlength=CONTEXTS * SEEN).view(CONTEXTS, SEEN)
        cell = life["seen"] * len(MEANINGS) + life["meaning"]
        means += torch.bincount(cell.flatten(), minlength=means.numel()).view_as(means)
    return count / count.sum(1, keepdim=True), means / means.sum(1, keepdim=True)
