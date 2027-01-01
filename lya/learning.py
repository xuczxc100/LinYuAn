"""Turning lessons into weights, and only keeping weights that prove themselves."""

from . import network
from .mind import ACTIONS, HALF_LIFE, INPUTS, Mind

FEELINGS = list(HALF_LIFE)
LEAST = 20       # lessons needed before training at all
FOLDS = 4
REMINDERS = 60   # untaught messages that ask her to stay as she is
CLOSE = .05      # a taught feeling this near counts as right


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
        sample = {"event": e["id"], "x": changed["inputs"],
                  "felt": {k: changed["plain"].get(f, 0.0) for k, f in enumerate(FEELINGS)},
                  "scores": {ACTIONS.index(a): s for a, s in mind.weigh(e, plain=True).items()},
                  "want_felt": {}, "want_action": None, "weight": .1, "lessons": []}
        for lesson in lessons.get(e["id"], ()):  # a later lesson on the same thing wins
            sample["weight"] = 1.0
            sample["lessons"].append(lesson["id"])
            if "action" in lesson:
                sample["want_action"] = ACTIONS.index(lesson["action"])
            else:
                sample["want_felt"][FEELINGS.index(lesson["feeling"])] = lesson["strength"]
        (taught if sample["lessons"] else reminders).append(sample)
        mind.acted(e)
    return taught, reminders[-REMINDERS:]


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


def compare(old, new):
    """Judge message by message, so that a few large gains cannot hide many losses."""
    better = sum(a - b > .02 for a, b in zip(old, new))
    worse = sum(b - a > .02 for a, b in zip(old, new))
    return {"before": round(sum(old) / len(old), 3), "after": round(sum(new) / len(new), 3),
            "better": better, "worse": worse,
            "passed": better >= 3 and better > 2 * worse and sum(new) < sum(old)}


def train(events, current=None, known=()):
    """Return (weights or None, report). Each lesson is judged by weights that never saw it."""
    taught, reminders = collect(events)
    if len(taught) < LEAST:
        return None, {"lessons": len(taught), "needed": LEAST, "passed": False}

    def fit(samples):
        return network.fit([*samples, *reminders], INPUTS, len(FEELINGS), len(ACTIONS))

    unseen = [0.0] * len(taught)
    for fold in range(FOLDS):
        weights = fit([s for i, s in enumerate(taught) if i % FOLDS != fold])
        for i in range(fold, len(taught), FOLDS):
            unseen[i] = error(taught[i], weights)
    report = {"lessons": len(taught), **compare([error(s, None) for s in taught], unseen)}
    # Against the weights in use, only lessons those weights have not learnt from are fair.
    fresh = [i for i, s in enumerate(taught) if not set(s["lessons"]) & set(known)]
    if current and report["passed"]:
        if not fresh:
            return None, {**report, "passed": False, "nothing_new": True}
        old, new = [error(taught[i], current) for i in fresh], [unseen[i] for i in fresh]
        report["against_current"] = {"lessons": len(fresh), "before": round(sum(old) / len(old), 3),
                                     "after": round(sum(new) / len(new), 3)}
        report["passed"] = sum(new) < sum(old)
    if not report["passed"]:
        return None, report
    weights = fit(taught)
    report["changed_choices"] = sum(choose(s, weights) != choose(s, current) for s in reminders)
    report["reminders"] = len(reminders)
    report["learnt_from"] = sorted(i for s in taught for i in s["lessons"])
    return weights, report
