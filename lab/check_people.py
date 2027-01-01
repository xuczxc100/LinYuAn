"""社會世界的考題檢查。任何一項不過，就不准用它評斷心智。

    python -m lab.check_people
"""
import json
import sys

import torch

from .people import (FEELS, HELD_OUT, LOOKS, MEANINGS, MOVE, GAP, MEANING, SEES, TEMPERS, best, context, meet,
                     no_memory, parts)

SETTLED = 20   # 相處這麼多句之後才計分


def miss(chance, life):
    """預測下一句的平均誤差（nats），越低越好。"""
    next_ = life["seen"][:, SETTLED + 1:]
    return -chance[:, SETTLED:-1].gather(2, next_[..., None]).clamp_min(1e-9).log().mean().item()


def check(people=2000, seed=700_001):
    life = meet(people, seed, test=True)
    table, means = no_memory()
    full, meant = best(life)
    now = table[context(life)]
    usual = meet(50_000, 1)["seen"]
    usual = (torch.bincount(usual.flatten(), minlength=SEES.shape[1]) / usual.numel()).expand_as(now)
    # 前半段換成別人的過去，後半段是自己的：還沒重新認識前應該猜不準
    half = SETTLED
    other = {k: (torch.cat((v.roll(1, 0)[:, :half], v[:, half:]), 1) if v.dim() == 2 else v) for k, v in life.items()}
    window = slice(half, half + 8)
    near = lambda p: -p[:, window].gather(2, life["seen"][:, half + 1:half + 9, None]).log().mean().item()
    harsh = parts(life["seen"])[0] == LOOKS.index("harsh")
    harsh[:, :SETTLED] = False
    right = lambda p: (p.argmax(-1) == life["meaning"])[harsh].float().mean().item()
    mix = torch.bincount(life["meaning"][harsh], minlength=len(MEANINGS)) / harsh.sum()
    gain = miss(now, life) - miss(full, life)
    early = -full[:, 1:6].gather(2, life["seen"][:, 2:7, None]).log().mean().item()
    train = meet(people, 2)
    results = {
        "需要記得經歷（誤差差距 ≥ 0.05）": (gain >= .05, round(gain, 4)),
        "重話的意思要靠經歷（猜對率差 ≥ 0.10）": (right(meant) - right(means[life["seen"]]) >= .10,
                                [round(right(means[life["seen"]]), 3), round(right(meant), 3)]),
        "換成別人的過去會猜得更差（≥ 0.02）": (near(best(other)[0]) - near(full) >= .02,
                                round(near(best(other)[0]) - near(full), 4)),
        "越認識越準": (early > miss(full, life), [round(early, 4), round(miss(full, life), 4)]),
        "重話的意思沒有一種獨大（< 0.6）": (mix.max().item() < .6, {m: round(x, 3) for m, x in zip(MEANINGS, mix.tolist())}),
        "測試的性情沒在訓練出現，但每一級都見過": (
            bool(HELD_OUT[life["kind"]].all() and not HELD_OUT[train["kind"]].any()
                 and all(len(TEMPERS[~HELD_OUT][:, i].unique()) == 3 for i in range(3))), None),
        "機率都加總為一": (all(torch.allclose(x.sum(-1), torch.ones_like(x.sum(-1)), atol=1e-5)
                        and bool((x >= -1e-7).all()) for x in (MOVE, GAP, MEANING, SEES)), None),
    }
    return {"誤差": {"只看平常": round(miss(usual, life), 4), "只看眼前": round(miss(now, life), 4),
                   "最佳推論": round(miss(full, life), 4)},
            "checks": {k: {"ok": bool(ok), "value": v} for k, (ok, v) in results.items()}}


if __name__ == "__main__":
    report = check()
    print(json.dumps(report, ensure_ascii=False, indent=1))
    sys.exit(not all(c["ok"] for c in report["checks"].values()))
