"""Guessing how someone will take a reply, and learning from how they really did.

Every exchange is an example, so this needs no teaching. What she learns is to
understand, not to please: nothing here rewards being liked, being answered or being
needed. A guess changes what surprises or disappoints her. Which reply she gives is
steered by mistakes that really happened (Mind.risk): being corrected, criticised, or
crossing a boundary. Someone leaving, or not wanting to talk, is never a mistake.
"""

from . import network
from .mind import FORESEEN, MISTAKES, REPLY_WITHIN, UNCLEAR, Mind

LEAST = 40     # exchanges needed before training
MOST = 600     # only the most recent ones are trained on
BLOCKS = 3     # how often to check on what came later
ROUNDS = 60


def collect(events):
    """Each reply with what she knew then, and how the person's next message turned out."""
    mind, pairs = Mind(), []
    for e in events:
        if e["kind"] != "message":
            mind.live(e)
            continue
        before = mind.relation(e["person"]).foresees
        mind.live(e)
        reading = e["reading"]
        if before and e["time"] - before["time"] <= REPLY_WITHIN and reading["certainty"] >= UNCLEAR:
            pairs.append({"x": before["x"], "base": before["base"], "weight": reading["certainty"],
                          "guess": before["guess"], "want": outcome(reading), "ids": [before["event"], e["id"]]})
    return pairs


def outcome(reading):
    return [reading["their_feeling"], reading["goal_congruence"], float(reading["act"] in MISTAKES)]


def miss(guess, want):
    """How wrong a guess was, from 0 to 1."""
    return (abs(guess[0] - want[0]) / 2 + abs(guess[1] - want[1]) / 2 + abs(guess[2] - want[2])) / 3


def _pull(sample, out):
    feeling, goal, mistake = network.foresee(out, sample["base"])
    want = sample["want"]
    return {0: feeling - want[0], 1: goal - want[1], 2: mistake - want[2]}


def _fit(pairs):
    return network.fit(pairs, FORESEEN, 3, _pull, rounds=ROUNDS, decay=2e-3)


def _error(pair, weights):
    """Squared, so that an honest chance beats a bold yes or no."""
    guess = network.foresee(network.raw(weights, pair["x"]), pair["base"]) if weights else pair["base"]
    return sum((g - w) ** 2 / scale for g, w, scale in zip(guess, pair["want"], (4, 4, 1))) / 3


def train(events, current=None, known=()):
    """Return (weights or None, report). Always judged on exchanges later than those learnt from."""
    from .learning import compare
    pairs = collect(events)[-MOST:]
    if len(pairs) < LEAST:
        return None, {"exchanges": len(pairs), "needed": LEAST, "passed": False}
    start = len(pairs) * 2 // 5
    edges = [start + (len(pairs) - start) * i // BLOCKS for i in range(BLOCKS + 1)]
    later, unseen = pairs[start:], []
    for a, b in zip(edges, edges[1:]):
        weights = _fit(pairs[:a])
        unseen += [_error(p, weights) for p in pairs[a:b]]
    plain = [_error(p, None) for p in later]
    report = {"exchanges": len(pairs)}
    if current:
        fresh = [i for i, p in enumerate(later) if p["ids"][1] not in set(known)]
        if not fresh:
            return None, {**report, "nothing_new": True, "passed": False}
        report.update(fresh=len(fresh), **compare([_error(later[i], current) for i in fresh],
                                                  [unseen[i] for i in fresh], .005))
        report["passed"] = report["passed"] and sum(unseen) <= sum(plain)
    else:
        report.update(fresh=len(later), **compare(plain, unseen, .005))
    if not report["passed"]:
        return None, report
    # Everything before the last one shaped what she knew at the time, so it all counts.
    last = pairs[-1]["ids"][1]
    report["learnt_from"] = [e["id"] for e in events if e["kind"] == "message" and e["id"] <= last]
    return _fit(pairs), report
