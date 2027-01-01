"""考題檢查器。任何一項不過，就不准用這個世界評斷心智。

    python -m lya.check
"""
import json
import sys

import torch

from .reference import score_references
from .world import STEPS, TYPES, World, held_out

NEEDED = 0.10        # 拿掉某種能力至少要掉這麼多分（亂走 0、全知 1）


def check(seeds=(700_001, 700_002, 700_003), lives=2000):
    runs = [score_references(lives, seed) for seed in seeds]
    score = {name: min(r[name] for r in runs) if name == "bayes" else max(r[name] for r in runs)
             for name in runs[0]}
    one_memory = max(v for k, v in score.items() if k.startswith("bayes_one_memory"))
    blind = {"人格（看不到偏好）": score["bayes_no_taste"],
             "動機（看不到需求）": score["bayes_no_need"],
             "心境（只有一套記憶，取最佳遺忘率）": one_memory}
    shortcuts = {k: score[k] for k in ("random", "always_first_place", "win_stay_lose_shift")}

    train, test = World(lives, 1), World(lives, 2, test=True)
    value = (test.yields() * test.worth()[:, None]).sum(2)
    best = (value >= value.max(1, keepdim=True).values - 1e-6).float()
    share = (best / best.sum(1, keepdim=True)).mean(0).max().item()   # 平手時平分
    kinds = torch.bincount(test.maps.flatten(), minlength=len(TYPES)) / test.maps.numel()
    again = World(lives, 2, test=True)
    results = {
        **{f"需要{name}": (score["bayes"] - value >= NEEDED, round(score["bayes"] - value, 3))
           for name, value in blind.items()},
        "沒有捷徑": (score["bayes"] - max(shortcuts.values()) >= NEEDED,
                 {k: round(v, 3) for k, v in shortcuts.items()}),
        "答案不偏向某個地點": (share < 0.30, round(share, 3)),
        "四種地點都夠常見": (kinds.min().item() > 0.20, [round(x, 3) for x in kinds.tolist()]),
        "測試偏好沒在訓練出現": (bool(held_out(test.taste).all()
                                and not held_out(train.taste).any()), None),
        "日夜都會出現": (0.4 < test.scene.float().mean().item() < 0.6,
                   round(test.scene.float().mean().item(), 3)),
        "同一種子得到同一世界": (torch.equal(test.luck, again.luck)
                        and torch.equal(test.scene, again.scene), None),
        "還有進步空間": (score["bayes"] < 0.95, round(score["bayes"], 3)),
    }
    return {"steps": STEPS, "needed": NEEDED, "references": runs,
            "checks": {k: {"ok": bool(ok), "value": value} for k, (ok, value) in results.items()}}


if __name__ == "__main__":
    report = check()
    print(json.dumps(report, ensure_ascii=False, indent=1))
    sys.exit(not all(c["ok"] for c in report["checks"].values()))
