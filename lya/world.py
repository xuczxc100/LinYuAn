"""覓食世界：一次模擬許多條生命，每條生命有四個地點、三種資源。

每一步核心選一個地點，只看得到那個地點的結果。

* 記憶：地點的產出要靠親身經驗累積，沒去過就不知道。
* 動機：需求會隨時間上升，得到資源才會下降，所以該追求什麼一直在變。
* 人格：每條生命有固定的偏好向量，決定各資源有多重要。
* 心境：世界在「日」「夜」兩套地圖間來回切換，核心看不見現在是哪一套，
  只能從意外察覺。認出來就能喚回舊記憶，認不出來就得每次重學。
"""
import torch

PLACES, RESOURCES, STEPS = 4, 3, 200
HIGH, LOW = 0.9, 0.1
SWITCH = 0.12                    # 每步日夜切換的機率
GROWTH, RELIEF = 0.08, 0.25      # 需求上升量、得到資源後剩下的比例
# 四種地點：貧瘠，或只盛產某一種資源
TYPES = torch.full((RESOURCES + 1, RESOURCES), LOW)
TYPES[torch.arange(1, RESOURCES + 1), torch.arange(RESOURCES)] = HIGH


def held_out(taste):
    """偏好空間切成格子，約四分之一的格子只用於測試。"""
    cell = (taste[:, :2] * 6).long()
    return (cell[:, 0] * 2 + cell[:, 1] * 3) % 4 == 0


def sample_taste(n, rng, test):
    kept, count = [], 0
    while count < n:
        raw = -torch.rand(4 * n, RESOURCES, generator=rng).clamp_min(1e-9).log()
        taste = raw / raw.sum(1, keepdim=True)
        taste = taste[held_out(taste) == test]
        kept.append(taste)
        count += len(taste)
    return torch.cat(kept)[:n]


class World:
    """一批互相獨立的生命。所有亂數在出生時抽好，不同策略面對同一個世界。"""

    def __init__(self, lives, seed, test=False):
        rng = torch.Generator().manual_seed(seed)
        self.lives, self.rows = lives, torch.arange(lives)
        self.taste = sample_taste(lives, rng, test)
        # 兩套地圖在一生中固定不變；每條生命都從 0 號地圖開始
        self.maps = torch.randint(len(TYPES), (lives, 2, PLACES), generator=rng)
        flips = torch.rand(STEPS, lives, generator=rng) < SWITCH
        flips[0] = False
        self.scene = flips.long().cumsum(0) % 2
        self.luck = torch.rand(STEPS, lives, PLACES, RESOURCES, generator=rng)
        self.choice_luck = torch.rand(STEPS, lives, generator=rng)
        self.need = 0.2 + 0.6 * torch.rand(lives, RESOURCES, generator=rng)
        self.t = 0

    def yields(self):
        """各地點目前真正的產出機率。只有全知參考與訓練目標可用。"""
        return TYPES[self.maps[self.rows, self.scene[self.t]]]

    def worth(self):
        """每種資源此刻的價值。"""
        return self.taste * self.need

    def step(self, place):
        got = (self.luck[self.t][self.rows, place]
               < self.yields()[self.rows, place]).float()
        need = torch.where(got > 0, self.need * RELIEF, self.need)
        self.need = (need + GROWTH).clamp_max(1.0)
        reward = -self.worth().sum(1)      # 不適感：仍未滿足的重要需求
        self.t += 1
        return got, reward
