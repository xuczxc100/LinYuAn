"""會學習的心智。共同介面：begin(世界) 取得初始狀態，act 給出選擇分數，learn 吸收結果。"""
import torch
from torch import nn

from .world import PLACES, RESOURCES


def mlp(inputs, hidden, outputs):
    return nn.Sequential(nn.Linear(inputs, hidden), nn.Tanh(), nn.Linear(hidden, outputs))


class Core(nn.Module):
    """LYA 核心：分情境的記憶、由意外推動的心境、由需求與偏好決定的取捨。

    結構是人給的，數值規則全是學來的：意外如何改變心境、記憶寫入多快、
    信念與不確定如何變成選擇。moods=1 就是拿掉心境的版本（改由學來的遺忘追上變化）。
    """

    def __init__(self, moods=2, hidden=16):
        super().__init__()
        self.moods = moods
        self.prior = nn.Parameter(torch.zeros(()))          # 對陌生地點的預期
        self.drift = nn.Parameter(torch.tensor(-2.0))       # 心境自行轉變的傾向
        self.fade = nn.Parameter(torch.tensor(-4.0))        # 記憶淡忘的速度
        self.surprise = mlp(2 * RESOURCES + 1, hidden, 1)   # 結果與某套記憶有多合
        self.write = mlp(RESOURCES + 1, hidden, 1)          # 這次要改寫多少
        self.appraise = mlp(3 * RESOURCES + 1, hidden, 1)   # 每個地點值不值得去

    def begin(self, world):
        shape = (world.lives, self.moods, PLACES)
        mood = torch.zeros(world.lives, self.moods)
        mood[:, 0] = 1.0
        return {"memory": self.prior.sigmoid().expand(*shape, RESOURCES),
                "visits": torch.zeros(shape), "mood": mood}

    def act(self, state, taste, need):
        mood = state["mood"][:, :, None]
        recalled = (mood[..., None] * state["memory"]).sum(1)
        familiar = (mood * state["visits"]).sum(1)[..., None]
        worth = (taste * need)[:, None].expand_as(recalled)
        return self.appraise(torch.cat(
            (recalled, worth, 4 * recalled * worth, (1 + familiar).log()), 2)).squeeze(2)

    def learn(self, state, place, got, taste, need):
        rows = torch.arange(len(place))
        memory, visits, mood = state["memory"], state["visits"], state["mood"]
        old, count = memory[rows, :, place], visits[rows, :, place]
        seen = got[:, None].expand_as(old)
        known = (1 + count).log()[..., None]
        if self.moods > 1:
            fit = self.surprise(torch.cat((seen, old, known), 2)).squeeze(2)
            mood = (mood.clamp_min(1e-6).log() + fit).softmax(1)
        speed = self.write(torch.cat(((seen - old).abs(), known), 2)).sigmoid()
        here = nn.functional.one_hot(place, PLACES).to(got.dtype)[:, None, :] * mood[..., None]
        change = (speed * (seen - old))[:, :, None, :]
        memory = memory + here[..., None] * change
        fade = self.fade.sigmoid()
        memory = (1 - fade) * memory + fade * self.prior.sigmoid()
        visits = (1 - fade) * (visits + here)
        if self.moods > 1:
            drift = self.drift.sigmoid()
            mood = (1 - drift) * mood + drift * mood.flip(1)
        return {"memory": memory, "visits": visits, "mood": mood}


class Recurrent(nn.Module):
    """通用對照：看到完全相同的資訊，但沒有任何指定結構的 GRU。"""

    def __init__(self, hidden=64):
        super().__init__()
        self.hidden = hidden
        self.cell = nn.GRUCell(PLACES + 3 * RESOURCES, hidden)
        self.choose = mlp(hidden + 3 * RESOURCES, hidden, PLACES)

    def begin(self, world):
        return torch.zeros(world.lives, self.hidden)

    def act(self, state, taste, need):
        return self.choose(torch.cat((state, taste, need, 4 * taste * need), 1))

    def learn(self, state, place, got, taste, need):
        where = nn.functional.one_hot(place, PLACES).to(got.dtype)
        return self.cell(torch.cat((where, got, taste, need), 1), state)


class SharedRecurrent(nn.Module):
    """較強的通用對照：四個地點共用同一個 GRU，並互相看得到平均狀態。

    它和核心一樣不分地點先後，但沒有指定記憶、心境或取捨的結構。
    """

    def __init__(self, hidden=32):
        super().__init__()
        self.hidden = hidden
        self.cell = nn.GRUCell(1 + 2 * RESOURCES + hidden, hidden)
        self.choose = mlp(2 * hidden + 3 * RESOURCES, hidden, 1)

    def begin(self, world):
        return torch.zeros(world.lives, PLACES, self.hidden)

    def act(self, state, taste, need):
        drives = torch.cat((taste, need, 4 * taste * need), 1)[:, None]
        everywhere = state.mean(1, keepdim=True).expand_as(state)
        return self.choose(torch.cat(
            (state, everywhere, drives.expand(-1, PLACES, -1)), 2)).squeeze(2)

    def learn(self, state, place, got, taste, need):
        here = nn.functional.one_hot(place, PLACES).to(got.dtype)[..., None]
        news = got[:, None].expand(-1, PLACES, -1)
        everywhere = state.mean(1, keepdim=True).expand_as(state)
        seen = torch.cat((here, here * news, news, everywhere), 2)
        return self.cell(seen.flatten(0, 1), state.flatten(0, 1)).view_as(state)


def size(mind):
    return sum(p.numel() for p in mind.parameters())


MINDS = {
    "core": lambda: Core(moods=2),
    "core_one_memory": lambda: Core(moods=1),
    "gru_same_size": lambda: Recurrent(hidden=7),
    "shared_gru_same_size": lambda: SharedRecurrent(hidden=6),
    "shared_gru_large": lambda: SharedRecurrent(hidden=32),
    "gru_large": lambda: Recurrent(hidden=96),
}
