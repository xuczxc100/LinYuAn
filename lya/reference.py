"""不需訓練的參考策略。貝氏策略使用世界的真實規則，但只看得到自己的經驗。"""
import torch

from .world import PLACES, RESOURCES, STEPS, SWITCH, TYPES, World


class Bayes:
    """知道世界規則、只靠自身經驗的參考策略；可限制它看不到某些訊號。

    選擇只看眼前期望的舒緩量，不為了探索而犧牲，所以是「短視」參考，不是最佳上限。

    mood="infer"：推測現在是哪套地圖，兩套記憶分開存（近似貝氏，逐步投影回獨立信念）。
    mood="told" ：直接被告知是哪套地圖（特權，用來量上限）。
    mood="none" ：只有一套記憶，靠遺忘率 forget 追上變化。
    """

    def __init__(self, world, mood="infer", forget=0.0, use_taste=True, use_need=True):
        self.world, self.mood, self.forget = world, mood, forget
        self.use_taste, self.use_need = use_taste, use_need
        self.belief = torch.full((world.lives, 2, PLACES, len(TYPES)), 1 / len(TYPES))
        self.scene = torch.tensor([1.0, 0.0]).repeat(world.lives, 1)

    def look(self):
        if self.mood == "told":
            self.scene = torch.eye(2)[self.world.scene[self.world.t]]

    def act(self, world):
        self.look()
        worth = torch.ones(world.lives, RESOURCES)
        if self.use_taste:
            worth = worth * world.taste
        if self.use_need:
            worth = worth * world.need
        belief = (self.scene[:, :, None, None] * self.belief).sum(1)
        return ((belief @ TYPES) * worth[:, None]).sum(2).argmax(1)

    def learn(self, place, got):
        rows = self.world.rows
        like = torch.where(got[:, None] > 0, TYPES, 1 - TYPES).prod(2)
        old = self.belief[rows, :, place]
        seen = old * like[:, None]
        total = seen.sum(2)
        if self.mood == "infer":
            self.scene = self.scene * total
            self.scene = self.scene / self.scene.sum(1, keepdim=True)
        here = self.scene[:, :, None]
        self.belief = self.belief.clone()
        self.belief[rows, :, place] = here * seen / total[..., None] + (1 - here) * old
        self.belief = (1 - self.forget) * self.belief + self.forget / len(TYPES)
        if self.mood == "infer":
            self.scene = self.scene * (1 - SWITCH) + self.scene.flip(1) * SWITCH


def live(world, act, learn=lambda place, got: None):
    """過完一生，回傳每條生命的平均收益。"""
    total = torch.zeros(world.lives)
    for _ in range(STEPS):
        place = act(world)
        got, reward = world.step(place)
        learn(place, got)
        total += reward
    return total / STEPS


def score_references(lives, seed, test=True, raw=False):
    """以亂走為 0、全知為 1，回傳各參考策略的成績。"""
    def run(make):
        world = World(lives, seed, test)
        return live(world, *make(world)).mean().item()

    def bayes(**limits):
        def make(world):
            mind = Bayes(world, **limits)
            return mind.act, mind.learn
        return make

    last = {}

    def stay_if_good(world):          # 有收穫就留下，沒有就換下一個
        last["place"] = torch.zeros(world.lives, dtype=torch.long)

        def learn(place, got):
            good = got.sum(1) > 0
            last["place"] = torch.where(good, place, (place + 1) % PLACES)
        return (lambda _: last["place"]), learn

    policies = {
        "random": lambda w: ((lambda x: (x.choice_luck[x.t] * PLACES).long()),),
        "always_first_place": lambda w: ((lambda x: torch.zeros(x.lives, dtype=torch.long)),),
        "win_stay_lose_shift": stay_if_good,
        "omniscient": lambda w: ((lambda x: (x.yields() * x.worth()[:, None]).sum(2).argmax(1)),),
        "bayes": bayes(),
        "bayes_no_taste": bayes(use_taste=False),
        "bayes_no_need": bayes(use_need=False),
        "bayes_told_scene": bayes(mood="told"),
        **{f"bayes_one_memory_{f}": bayes(mood="none", forget=f)
           for f in (0.0, 0.02, 0.05, 0.1, 0.2)},
    }
    pain = {name: run(make) for name, make in policies.items()}
    if raw:
        return pain
    low, high = pain["random"], pain["omniscient"]
    return {name: (value - low) / (high - low) for name, value in pain.items()}
