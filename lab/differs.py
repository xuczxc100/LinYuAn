"""同樣的話，新核心主導和現在的規則各會怎麼做。語言模型不參與，所以差別只來自核心。

    python -m lab.differs 所有對話.jsonl        （第 6 關的對話）
"""
import json
import sys
from collections import Counter

from lya.heart import Heart
from lya.mind import UNPLEASANT, Mind


def through(readings, leads):
    """照順序經歷這些話，每一步回傳（做法，難受的程度）。"""
    mind, out = Mind(Heart() if leads else None, leads), []
    for i, reading in enumerate(readings):
        e = {"id": i + 1, "kind": "message", "person": "a", "time": 1.8e9 + 240 * i, "text": "", "reading": reading}
        felt = mind.feel(e)["felt"]
        e["decision"] = mind.decide(e)
        mind.acted(e)
        out.append((e["decision"]["action"], sum(x for k, x in felt.items() if k in UNPLEASANT)))
    return out


if __name__ == "__main__":
    every = Counter()
    for line in open(sys.argv[1]):
        talk = json.loads(line)
        readings = [t["reading"] for t in talk["turns"]]
        new, old = through(readings, True), through(readings, False)
        changed = [(a[0], b[0]) for a, b in zip(old, new) if a[0] != b[0]]
        every.update(total=len(new), changed=len(changed))
        print(json.dumps({"mode": talk["mode"], "changed": changed, "unpleasant_old": round(sum(x for _, x in old), 2),
                          "unpleasant_new": round(sum(x for _, x in new), 2)}, ensure_ascii=False))
    print(json.dumps(every))
