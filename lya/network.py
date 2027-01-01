"""The trained part: a small network that adjusts the hand-set rules.

It sees how a message was read and how things stand with that person, and nudges
each feeling and each possible action. It starts at zero, where LYA is exactly her
hand-set self, and its nudges are bounded. It cannot allow an action that the rules
of conduct exclude, because those are applied outside it.

Plain Python on purpose: LYA needs nothing installed to live.
"""

import math
import random

HIDDEN = 8
FEELING_REACH, ACTION_REACH = 2.5, 0.8  # in log-odds, and on the scale of action scores
SHARPNESS = 6.0  # how score differences turn into preferences while training
CHANCE_REACH = 3.0
FLOOR = 0.02


def raw(w, x):
    """Plain outputs, each between -1 and 1."""
    return _forward(w, sparse(x))[1]


def foresee(out, base):
    """A guess at someone's feeling, how well it goes and the chance of a mistake."""
    return [min(1.0, max(-1.0, base[0] + out[0])), min(1.0, max(-1.0, base[1] + out[1])),
            squash(log_odds(base[2]) + CHANCE_REACH * out[2])]


def sound(w, inputs, outputs):
    """Whether these weights fit this LYA: the right shape, and only ordinary numbers."""
    def rows(part, width):
        return all(len(r) == width and all(isinstance(v, (int, float)) and math.isfinite(v) for v in r)
                   for r in part)
    return (len(w["in"]) == HIDDEN and len(w["out"]) == outputs
            and rows(w["in"], inputs) and rows(w["out"], HIDDEN + 1))


def log_odds(p):
    p = min(1 - FLOOR, max(FLOOR, p))
    return math.log(p / (1 - p))


def squash(x):
    return 1 / (1 + math.exp(-x))


def nudged(amount, nudge):
    """A feeling after the network's nudge; without one it is left exactly as it was."""
    return amount if not nudge else min(.95, squash(log_odds(amount) + nudge))


def _forward(w, x):
    hidden = [math.tanh(sum(row[i] * v for i, v in x)) for row in w["in"]]
    out = [math.tanh(row[-1] + sum(a * h for a, h in zip(row, hidden))) for row in w["out"]]
    return hidden, out


def run(w, x, feelings):
    """Nudges for a dense input: (one per feeling, one per action)."""
    out = _forward(w, sparse(x))[1]
    return [FEELING_REACH * o for o in out[:feelings]], [ACTION_REACH * o for o in out[feelings:]]


def sparse(x):
    return [(i, v) for i, v in enumerate(x) if v]


def fit(samples, inputs, outputs, pull, rounds=120, rate=.03, decay=2e-4, seed=0):
    """Train on samples of {x, weight, ...}; pull(sample, out) says which way each output is off."""
    rng = random.Random(seed)
    w = {"in": [[rng.gauss(0, .3) for _ in range(inputs)] for _ in range(HIDDEN)],
         "out": [[0.0] * (HIDDEN + 1) for _ in range(outputs)]}
    rows = [*w["in"], *w["out"]]
    first = [[0.0] * len(r) for r in rows]
    second = [[0.0] * len(r) for r in rows]
    samples = [{**s, "x": sparse(s["x"])} for s in samples]
    step = 0
    for _ in range(rounds):
        rng.shuffle(samples)
        for start in range(0, len(samples), 16):
            batch = samples[start:start + 16]
            slope = [[decay * v * len(batch) for v in r] for r in rows]
            for s in batch:
                hidden, out = _forward(w, s["x"])
                back = [0.0] * HIDDEN
                for k, p in pull(s, out).items():  # d loss / d out, before the last tanh
                    p *= s["weight"] * (1 - out[k] ** 2)
                    row, grad = w["out"][k], slope[HIDDEN + k]
                    for j in range(HIDDEN):
                        back[j] += p * row[j]
                        grad[j] += p * hidden[j]
                    grad[HIDDEN] += p
                for j in range(HIDDEN):
                    b = back[j] * (1 - hidden[j] ** 2)
                    if b:
                        for i, v in s["x"]:
                            slope[j][i] += b * v
            step += 1
            for r, g, m, n in zip(rows, slope, first, second):
                for i, d in enumerate(g):
                    d /= len(batch)
                    m[i] = .9 * m[i] + .1 * d
                    n[i] = .999 * n[i] + .001 * d * d
                    r[i] -= rate * (m[i] / (1 - .9 ** step)) / (math.sqrt(n[i] / (1 - .999 ** step)) + 1e-8)
    return {part: [[round(v, 5) for v in row] for row in w[part]] for part in w}


def toward_lessons(s, out, feelings):
    """For samples of {felt, want_felt, scores, want_action}.

    want_felt maps a feeling's index to its taught strength. scores maps each permitted
    action's index to its hand-set score. A sample that teaches nothing asks the network
    to stay out of the way.
    """
    if not s["want_felt"] and s["want_action"] is None:
        return {k: 2 * o for k, o in enumerate(out)}
    pull = {}
    for k, want in s["want_felt"].items():
        got = squash(log_odds(s["felt"][k]) + FEELING_REACH * out[k])
        pull[k] = (got - want) * FEELING_REACH
    if s["want_action"] is not None:
        raw = {a: SHARPNESS * (v + ACTION_REACH * out[feelings + a]) for a, v in s["scores"].items()}
        top = max(raw.values())
        odds = {a: math.exp(v - top) for a, v in raw.items()}
        total = sum(odds.values())
        for a, o in odds.items():
            pull[feelings + a] = (o / total - (a == s["want_action"])) * SHARPNESS * ACTION_REACH
    return pull
