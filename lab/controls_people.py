"""E2 的補充對照：什麼都不看、沒有過去、換掉先驗、沒訓練過的網路。

    python -m lab.controls_people
"""
import json

import torch

from . import people
from .check_people import miss
from .people import HELD_OUT, KINDS, START, Best, best, meet
from .person_minds import MINDS, SETTLED, TEST_PEOPLE, TEST_SEED, feeling_error, just_after, limits, notice, train
from .probe_people import harsh_ones, read_out


def best_believing(life, allowed):
    """同樣的精確推論，但只相信 allowed 裡的性情存在。"""
    usual = Best.__init__

    def begin(self, n):
        prior = allowed.float() / allowed.sum()
        self.belief = (prior[:, None] * START).expand(n, -1, -1)
    Best.__init__ = begin
    try:
        return best(life)[0]
    finally:
        Best.__init__ = usual


if __name__ == "__main__":
    torch.set_num_threads(2)
    life, school = meet(TEST_PEOPLE, TEST_SEED, test=True), meet(4000, 41)
    floor, ceiling = limits(TEST_SEED, True)
    out = {}
    share = torch.bincount(school["seen"].flatten(), minlength=people.SEEN) / school["seen"].numel()
    out["feeling_error_constant"] = feeling_error(share.expand(*life["seen"].shape, -1), life)
    for name, allowed in (("train_tempers", ~HELD_OUT), ("test_tempers", HELD_OUT), ("all", torch.ones(KINDS, dtype=bool))):
        out[f"gained_by_inference_believing_{name}"] = (floor - miss(best_believing(life, allowed), life)) / (floor - ceiling)
    late = {k: v[:, SETTLED:] if v.dim() == 2 else v for k, v in life.items()}
    with torch.no_grad():
        for name in ("counts", "gru"):
            with torch.enable_grad():
                mind = train(name, 0, 1500, 128, 1e-2)
            full, fresh = mind(notice(life)).softmax(-1), mind(notice(late)).softmax(-1)
            none = -fresh[:, :8].gather(2, late["seen"][:, 1:9, None]).log().mean().item()
            out[f"no_past_{name}"] = none - just_after(full, life)
    torch.manual_seed(0)
    blank = MINDS["gru"]().requires_grad_(False)
    recall = lambda x: blank.memory(x)[0]
    x, _, y, _ = harsh_ones(recall, school)
    tx, _, ty, _ = harsh_ones(recall, life)
    out["probe_untrained_gru"] = (read_out(x, y)(tx).argmax(-1) == ty).float().mean().item()
    print(json.dumps({k: round(v, 4) for k, v in out.items()}))
