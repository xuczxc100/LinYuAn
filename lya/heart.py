"""The learnt core: feelings that come from what she expects, and expectations that come
from experience.

Trained in lab/ (see docs/DESIGN.md, docs/E3.md to E5.md) and run here in plain Python.
It follows the same events as the hand-set mind. Until it is switched on it only watches:
nothing it computes changes what she says.

What is given and not learnt: the four needs in `_hear` and `_reply`, how they grow and
heal, the names in `named`, and how character follows from what moved her.
"""

import hashlib
import json
import math
from pathlib import Path

HOUR, DAY = 3600.0, 86400.0
SAID = ("warm", "harsh", "sad", "plain", "sorry", "demand", "tell", "stop")
REPLIES = ("answer", "play", "comfort", "ask", "refuse", "space")
PHASES = ("calm", "warm", "strained", "hurting", "sorry", "wanting")
NEEDS = ("novelty", "competence", "connection", "autonomy")
SEEN = len(SAID) * 3
REFUSE = REPLIES.index("refuse")
GAMMA = .95
GROWS, LONG, APART = (.015, -.01, .02, -.01), 4.0, 8 * HOUR
STEP, CROWD = .03, 5        # how fast character follows, and the most one person may weigh: a fifth

# How a message, as the language model read it, looks to this core.
KIND = {"affection": "warm", "praise": "warm", "thanks": "warm", "promise_kept": "warm", "insult": "harsh",
        "criticism": "harsh", "promise_broken": "harsh", "share_bad": "sad", "apology": "sorry",
        "share_good": "tell", "promise": "tell", "withdraw": "stop", "boundary": "stop"}
DID = {"answer": "answer", "share_feeling": "answer", "bring_up": "answer", "celebrate": "play", "clarify": "ask",
       "explore": "ask", "comfort": "comfort", "make_peace": "comfort", "apologize": "comfort",
       "set_boundary": "refuse", "disagree": "refuse", "respect_boundary": "space"}


def look(reading):
    """One of 24 ways a message can look: what it does, and the mood it is said in."""
    kind = KIND.get(reading["act"], "plain")
    if reading.get("against", 0.0) >= .4 and kind != "harsh":
        kind = "demand"
    elif reading.get("romance") in ("flirt", "confess", "accept") and kind == "plain":
        kind = "warm"
    elif kind == "plain" and reading["act"] == "chat" and reading["novelty"] >= .6:
        kind = "tell"
    mood = reading["their_feeling"]
    return SAID.index(kind) * 3 + (0 if mood < -.25 else 2 if mood > .25 else 1)


def _times(rows, x):
    return [sum(a * b for a, b in zip(row, x) if b) for row in rows]


def _add(*parts):
    return [sum(p) for p in zip(*parts)]


def _softmax(x):
    top = max(x)
    e = [math.exp(v - top) for v in x]
    total = sum(e)
    return [v / total for v in e]


def _squash(x):
    return 1 / (1 + math.exp(-x)) if x > -700 else 0.0


def _clip(x, low=0.0, high=1.0):
    return min(high, max(low, x))


class Weights:
    """What was learnt, as plain lists. Never changed, so copies of a mind share it."""

    version = "made by hand"

    def __deepcopy__(self, _):
        return self

    def __init__(self, raw):
        self.__dict__.update({name.replace(".", "_"): value for name, value in raw.items()})
        self.size = len(self.person_out_bias) and len(self.person_memory_weight_hh_l0[0])

    @classmethod
    def load(cls):
        raw = Path(__file__).with_name("heart.json").read_bytes()
        weights = cls(json.loads(raw))
        weights.version = hashlib.sha256(raw).hexdigest()[:8]
        return weights

    def remember(self, h, seen, reply, gap):
        """One step of the memory of a person (a GRU)."""
        on = [seen // 3, 8 + seen % 3, 11 + reply, *([23] if gap else [])]
        n = self.size
        x = [sum(row[i] for i in on) + b for row, b in zip(self.person_memory_weight_ih_l0, self.person_memory_bias_ih_l0)]
        y = _add(_times(self.person_memory_weight_hh_l0, h), self.person_memory_bias_hh_l0)
        reset = [_squash(x[i] + y[i]) for i in range(n)]
        keep = [_squash(x[n + i] + y[n + i]) for i in range(n)]
        new = [math.tanh(x[2 * n + i] + reset[i] * y[2 * n + i]) for i in range(n)]
        return [keep[i] * h[i] + (1 - keep[i]) * new[i] for i in range(n)]

    def expects(self, h):
        """Chances of each way their next message may look."""
        return _softmax(_add(_times(self.person_out_weight, h), self.person_out_bias))

    def _view(self, h):
        return _add(_times(self.person_view_weight, h), self.person_view_bias)

    def judge(self, h, seen):
        """What is really going on with them, as far as she can tell."""
        return _softmax(_add(self._view(h), self.person_said_weight[seen]))

    def worth(self, of_person, seen, judged, gaps, ahead):
        """For each need, how much its discomfort should lessen from here on."""
        now = _add(_times(self.worth_of_now_weight, [*judged, *gaps, *(g * g for g in gaps), ahead]),
                   self.worth_of_now_bias)
        whole = [math.tanh(a + b + c) for a, b, c in zip(now, self.worth_of_words_weight[seen], of_person)]
        return _add(_times(self.worth_out_weight, whole), self.worth_out_bias)


def _sum_sure(chance):
    return sum(p * math.log(p) for p in chance if p > 0)


class Bond:
    """Her memory of one person."""

    def __init__(self, size):
        self.h = [0.0] * size
        self.ahead = 0.0
        self.reply = self.seen = self.time = None
        self.moved = [0.0] * len(NEEDS)      # how much each need was stirred by this person today


class Heart:
    def __init__(self, weights=None):
        self.w = weights or Weights.load()
        self.gaps = [.4] * len(NEEDS)
        self.weight = [1.0] * len(NEEDS)     # character: how much each need matters. Always sums to 4
        self.bonds, self.time, self.day = {}, None, None

    def bond(self, person):
        return self.bonds.setdefault(person, Bond(self.w.size))

    # ---- the needs: given, not learnt ---------------------------------------

    def _hear(self, seen, chance, judged, gaps, ahead, was_seen, reply):
        kind = seen // 3
        fill = [.15 if SAID[kind] == "tell" else 0.0, 0.0, .1 * judged[1] - .2 * judged[3], 0.0]
        if reply is not None:
            ahead = .8 * ahead + .2 * (math.log(max(chance[seen], 1e-12)) - _sum_sure(chance))
            if SAID[was_seen // 3] == "demand":
                ignored = SAID[kind] in ("harsh", "demand")
                fill[3] = (-.25 if ignored else .25) if reply == REFUSE else -.1
        fill[1] = _clip(.1 * ahead, -.1, .1)
        return [_clip(g - f) for g, f in zip(gaps, fill)], ahead

    def _reply(self, before, after, gaps, pace=1.0):
        learnt = sum(p * (math.log(max(p, 1e-12)) - math.log(max(q, 1e-12))) for p, q in zip(after, before))
        fill = [_clip(.3 * learnt, 0, .2), 0.0, 0.0, 0.0]
        return [_clip(g + grow * pace - f) for g, grow, f in zip(gaps, GROWS, fill)]

    def pain(self, gaps):
        return sum(w * g * g for w, g in zip(self.weight, gaps))

    # ---- one exchange --------------------------------------------------------

    def hear(self, person, seen, time):
        """Take in a message. Returns what it stirred, need by need, and how things look from here."""
        bond, w = self.bond(person), self.w
        self._grow_up(time)
        was = None
        # Time passes once, however many people she talks with.
        since = 0.0 if self.time is None else time - self.time
        pace = 0.0 if self.time is None else 1.0 if since < APART else LONG * max(1.0, since / DAY)
        alone = [_clip(g + grow * pace) for g, grow in zip(self.gaps, GROWS)]   # where time alone would bring her
        if bond.reply is not None:
            # Compared with how things stood just before this, so what others stirred is not put down to this person.
            was = [g * g for g in self.gaps], w.worth(
                _times(w.worth_of_person_weight, bond.h), bond.seen, bond.judged, self.gaps, bond.ahead)
            h = w.remember(bond.h, bond.seen, bond.reply, 1 if time - bond.time >= APART else 0)
            self.gaps = self._reply(w.expects(bond.h), w.expects(h), self.gaps, pace)
            bond.h = h
        else:
            self.gaps = alone
        self.time = time
        chance, judged = w.expects(bond.h), w.judge(bond.h, seen)
        self.gaps, bond.ahead = self._hear(seen, chance, judged, self.gaps, bond.ahead, bond.seen, bond.reply)
        expected = w.worth(_times(w.worth_of_person_weight, bond.h), seen, judged, self.gaps, bond.ahead)
        pain = [g * g for g in self.gaps]
        felt = [a - b + GAMMA * v - u for a, b, v, u in zip(was[0], pain, expected, was[1])] if was else [0.0] * 4
        if was:
            bond.moved = [m + abs(a * a - b) for m, a, b in zip(bond.moved, alone, pain)]
        bond.seen, bond.judged, bond.time = seen, judged, time
        return {"felt": dict(zip(NEEDS, felt)), "outlook": sum(
            k * (v - p) for k, v, p in zip(self.weight, expected, pain)), "means": dict(zip(PHASES, judged)),
            "expected": chance[seen], "gaps": dict(zip(NEEDS, self.gaps))}

    def imagine(self, person):
        """How each way of answering would probably turn out."""
        bond, w = self.bond(person), self.w
        before, now = w.expects(bond.h), self.pain(self.gaps)
        values = []
        for reply in range(len(REPLIES)):
            h = w.remember(bond.h, bond.seen, reply, 0)
            chance, view, of_person = w.expects(h), w._view(h), _times(w.worth_of_person_weight, h)
            gaps = self._reply(before, chance, self.gaps)
            total = 0.0
            for seen, p in enumerate(chance):
                judged = _softmax(_add(view, w.person_said_weight[seen]))
                g, ahead = self._hear(seen, chance, judged, gaps, bond.ahead, bond.seen, reply)
                v = w.worth(of_person, seen, judged, g, ahead)
                total += p * (now + sum(k * (GAMMA * a - b * b) for k, a, b in zip(self.weight, v, g)))
            values.append(total)
        return dict(zip(REPLIES, values))

    def choose(self, person):
        """What she would do. Asked to stop, there is only one answer."""
        if SAID[self.bond(person).seen // 3] == "stop":
            return "space"
        values = self.imagine(person)
        return max(values, key=values.get)

    def did(self, person, reply):
        self.bond(person).reply = REPLIES.index(reply)

    # ---- character -------------------------------------------------------------

    def _grow_up(self, time):
        """Once a day, needs that were stirred more come to matter a little more."""
        day = int(time // DAY)
        if self.day is not None and day > self.day:
            stirred = [b for b in self.bonds.values() if sum(b.moved) > 1e-6]
            if stirred:
                share = min(1 / len(stirred), 1 / CROWD)
                pull = [sum(share * (len(NEEDS) * b.moved[i] / sum(b.moved) - self.weight[i]) for b in stirred)
                        for i in range(len(NEEDS))]
                # With few people around, the rest of her is still who she was born as.
                rest = 1 - share * len(stirred)
                self.weight = [w + STEP * (p + rest * (1 - w)) for w, p in zip(self.weight, pull)]
            for b in self.bonds.values():
                b.moved = [0.0] * len(NEEDS)
        self.day = day if self.day is None else max(day, self.day)


def named(felt, outlook=0.0):
    """Words for what was stirred. Only a description: no number is set from here."""
    words = {}
    pairs = {"novelty": ("curiosity", None), "competence": (None, "confusion"),
             "connection": ("warmth", "sadness"), "autonomy": ("pride", "anger")}
    for need, x in felt.items():
        word = pairs[need][0 if x > 0 else 1]
        if word and abs(x) > .01:
            words[word] = round(min(1.0, abs(x) * 4), 2)
    if outlook < -1.0:
        words["unease"] = round(min(1.0, -outlook / 3), 2)
    return words


def watch(events, weights=None):
    """Live through recorded events as the new core would. Yields one line per message."""
    heart = Heart(weights)
    for e in events:
        if e["kind"] != "message":
            continue
        seen = look(e["reading"])
        now = heart.hear(e["person"], seen, e["time"])
        yield {"event": e["id"], "person": e["person"], "looks": SAID[seen // 3], **now,
               "would": heart.choose(e["person"]), "did": DID[e["decision"]["action"]],
               "character": dict(zip(NEEDS, heart.weight))}
        heart.did(e["person"], DID[e["decision"]["action"]])
