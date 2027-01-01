"""把同樣的相處紀錄交給線上的 lya，看它猜對方心情猜得多準。

    python -m lab.live_rules
"""
import argparse
import json

from lya import foresight
from lya.mind import HOUR, MINUTE, Mind

from .check_people import SETTLED
from .people import FEELS, meet, parts
from .person_minds import TEST_PEOPLE, TEST_SEED

ACT = ("affection", "criticism", "share_bad", "chat")
ACTION = ("answer", "celebrate", "comfort", "clarify", "set_boundary")


def events(life, i):
    look, cue, feel = (x[i].tolist() for x in parts(life["seen"]))
    now = 0.0
    for t, reply in enumerate(life["reply"][i].tolist()):
        mood = FEELS[feel[t]]
        reading = {"act": ACT[look[t]], "novelty": .4, "relevance": .7, "certainty": .8, "controllability": .5,
                   "social_significance": .5, "expectedness": .5, "goal_congruence": mood, "their_feeling": mood,
                   "responsibility": "other", "facts": [], "romance": "none"}
        yield {"id": t + 1, "kind": "message", "person": "a", "time": now, "text": "", "reading": reading,
               "decision": {"action": ACTION[reply], "romance": None, "expression": .5, "want": None}}
        now += 11 * HOUR if life["gap"][i, t] else 30 * MINUTE


def misses(life, weights=None):
    wrong = []
    for i in range(len(life["kind"])):
        mind = Mind()
        if weights:
            mind.trained[1], mind.versions["reactions"] = {"weights": weights}, 1
        for e in events(life, i):
            told = mind.relation("a").foresees
            if told and e["id"] > SETTLED + 1:
                wrong.append((told["guess"][0] - e["reading"]["their_feeling"]) ** 2)
            mind.live(e)
    return sum(wrong) / len(wrong)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--school", type=int, default=3, help="小網路跟哪一批人學")
    args = parser.parse_args()
    school = meet(12, args.school)
    pairs = [p for i in range(12) for p in foresight.collect(list(events(school, i)))][:foresight.MOST]
    life = meet(TEST_PEOPLE, TEST_SEED, test=True)
    weights = foresight._fit(pairs)
    print(json.dumps({"people": TEST_PEOPLE, "school": args.school, "pairs": len(pairs), "rules": round(misses(life), 5),
                      "small_network": round(misses(life, weights), 5)}))
