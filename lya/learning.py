"""Turning lessons into weights, and only keeping weights that prove themselves."""

import math

from . import network
from .mind import ACTIONS, ACTS, HALF_LIFE, INPUTS, Mind

FEELINGS = list(HALF_LIFE)
LEAST = 20       # lessons needed before training at all
FOLDS = 4
REMINDERS = 60   # untaught messages that ask her to stay as she is
CLOSE = .05      # a taught feeling this near counts as right
CHANCE = .01     # how easily luck may pass for learning


def _sample(event, changed, mind):
    return {"event": event["id"], "act": event["reading"]["act"], "x": changed["inputs"],
            "felt": {k: changed["plain"].get(f, 0.0) for k, f in enumerate(FEELINGS)},
            "scores": {ACTIONS.index(a): s for a, s in mind.weigh(event, plain=True).items()},
            "want_felt": {}, "want_action": None, "weight": .1, "lessons": []}


def collect(events):
    """Every taught message as a training sample, and some untaught ones as reminders."""
    lessons = {}
    for e in events:
        if e["kind"] == "lesson":
            lessons.setdefault(e["about"], []).append(e)
    mind, taught, reminders = Mind(), [], []
    for e in events:
        if e["kind"] != "message":
            mind.live(e)
            continue
        changed = mind.feel(e)
        sample, won = _sample(e, changed, mind), {}
        for lesson in lessons.get(e["id"], ()):  # a later lesson on the same thing wins
            if "action" in lesson and ACTIONS.index(lesson["action"]) not in sample["scores"]:
                continue  # what she would have brought up has been forgotten
            sample["weight"] = 1.0
            won[lesson.get("feeling", "action")] = lesson["id"]
            if "action" in lesson:
                sample["want_action"] = ACTIONS.index(lesson["action"])
            else:
                sample["want_felt"][FEELINGS.index(lesson["feeling"])] = lesson["strength"]
        sample["lessons"] = sorted(won.values())
        (taught if sample["lessons"] else reminders).append(sample)
        mind.acted(e)
    return taught, reminders[-REMINDERS:]


def ordinary(acts):
    """Made-up plain messages of kinds nobody taught about, so lessons do not spill over."""
    samples = []
    for act in acts:
        for good in (-.5, 0.0, .5):
            event = {"id": 0, "time": 0.0, "person": "", "text": "", "reading": {
                "act": act, "novelty": .4, "relevance": .7, "certainty": .8, "controllability": .5,
                "social_significance": .5, "expectedness": .5, "goal_congruence": good,
                "their_feeling": good, "responsibility": "other" if good else "circumstance", "facts": []}}
            mind = Mind()
            samples.append({**_sample(event, mind.feel(event), mind), "weight": .3})
    return samples


def choose(sample, weights):
    nudge = network.run(weights, sample["x"], len(FEELINGS))[1] if weights else [0.0] * len(ACTIONS)
    return max(sample["scores"], key=lambda a: sample["scores"][a] + nudge[a])


def error(sample, weights):
    """How far off she is on one taught message: 0 is as taught."""
    parts = []
    if sample["want_action"] is not None:
        parts.append(float(choose(sample, weights) != sample["want_action"]))
    if sample["want_felt"]:
        nudge = network.run(weights, sample["x"], len(FEELINGS))[0] if weights else [0.0] * len(FEELINGS)
        for k, want in sample["want_felt"].items():
            off = abs(network.nudged(sample["felt"][k], nudge[k]) - want)
            parts.append(0.0 if off < CLOSE else off)
    return sum(parts) / len(parts)


def compare(old, new, margin=.02):
    """Judge message by message, so that a few large gains cannot hide many losses."""
    better = sum(a - b > margin for a, b in zip(old, new))
    worse = sum(b - a > margin for a, b in zip(old, new))
    return {"before": round(sum(old) / len(old), 3), "after": round(sum(new) / len(new), 3),
            "better": better, "worse": worse,
            "passed": bool(better + worse) and _luck(better, better + worse) < CHANCE and sum(new) < sum(old)}


def _luck(wins, tries):
    """Chance of at least this many wins if each were a coin toss."""
    return sum(math.comb(tries, k) for k in range(wins, tries + 1)) / 2 ** tries


def train(events, current=None, known=()):
    """Return (weights or None, report). Each lesson is judged by weights that never saw it."""
    taught, reminders = collect(events)
    if len(taught) < LEAST:
        return None, {"lessons": len(taught), "needed": LEAST, "passed": False}

    calm = [*reminders, *ordinary(a for a in ACTS if a not in {s["act"] for s in taught})]

    def fit(samples):
        return network.fit([*samples, *calm], INPUTS, len(FEELINGS) + len(ACTIONS),
                           lambda s, out: network.toward_lessons(s, out, len(FEELINGS)))

    unseen = [0.0] * len(taught)
    for fold in range(FOLDS):
        weights = fit([s for i, s in enumerate(taught) if i % FOLDS != fold])
        for i in range(fold, len(taught), FOLDS):
            unseen[i] = error(taught[i], weights)
    plain = [error(s, None) for s in taught]
    if current:
        # Judged against the weights in use, on lessons those weights have not learnt from.
        fresh = [i for i, s in enumerate(taught) if set(s["lessons"]) - set(known)]
        if not fresh:
            return None, {"lessons": len(taught), "nothing_new": True, "passed": False}
        report = {"lessons": len(taught), "fresh": len(fresh),
                  **compare([error(taught[i], current) for i in fresh], [unseen[i] for i in fresh])}
        report["passed"] = report["passed"] and sum(unseen) <= sum(plain) + CLOSE * len(plain)
    else:
        report = {"lessons": len(taught), **compare(plain, unseen)}
    if not report["passed"]:
        return None, report
    weights = fit(taught)
    report["changed_choices"] = sum(choose(s, weights) != choose(s, current) for s in reminders)
    report["changed_feelings"] = sum(_stirred(s, weights, current) > .1 for s in reminders)
    report["reminders"] = len(reminders)
    report["learnt_from"] = sorted(i for s in taught for i in s["lessons"])
    return weights, report


def _stirred(sample, weights, current):
    """The largest change of a feeling between two sets of weights."""
    def feel(w):
        nudge = network.run(w, sample["x"], len(FEELINGS))[0] if w else [0.0] * len(FEELINGS)
        return [network.nudged(sample["felt"][k], n) for k, n in enumerate(nudge)]
    return max(abs(a - b) for a, b in zip(feel(weights), feel(current)))
