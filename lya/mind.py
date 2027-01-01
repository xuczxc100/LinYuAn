"""The mind: a pure fold over what happened.

Nothing here talks to a language model or a disk. The same events always give
the same mind, so every feeling can be traced to the events behind it, and
deleting an event removes its effect.

The numbers below are hand-set. A small trained network (network.py) may adjust
them; its weights arrive as an event, so what came before is not felt again.
"""

import math
from dataclasses import dataclass, field

from . import network
from .heart import DID, look

MINUTE, HOUR, DAY = 60.0, 3600.0, 86400.0

# How long each feeling takes to fade to half.
HALF_LIFE = {
    "joy": 3 * HOUR, "sadness": 6 * HOUR, "anger": 2 * HOUR, "fear": 2 * HOUR,
    "surprise": 10 * MINUTE, "disgust": 2 * HOUR, "curiosity": 2 * HOUR,
    "affection": 12 * HOUR, "disappointment": 5 * HOUR, "guilt": 8 * HOUR,
    "loneliness": 6 * HOUR, "anticipation": 4 * HOUR,
    "longing": 6 * HOUR, "jealousy": 6 * HOUR, "gratitude": 12 * HOUR, "pride": 6 * HOUR,
}
PLEASANT = ("joy", "curiosity", "affection", "anticipation", "gratitude", "pride")
UNPLEASANT = ("sadness", "anger", "fear", "disgust", "disappointment", "guilt", "loneliness", "jealousy")
MOOD_HALF_LIFE = 12 * HOUR
CONFLICT_HALF_LIFE = 14 * DAY
GONE = 0.01
CORE = 6  # raise when the rules below change: old events would then feel different

TRAITS = {
    "openness": 0.91, "conscientiousness": 0.76, "extraversion": 0.63,
    "agreeableness": 0.72, "neuroticism": 0.38, "curiosity": 0.95,
    "independence": 0.86, "empathy": 0.81, "persistence": 0.89,
    "sensitivity": 0.67, "assertiveness": 0.72, "adaptability": 0.84,
    "risk_tolerance": 0.55,
}
# Character moves slowly, but nothing limits how far a life may take it.
TRAIT_STEP, TRAIT_PER_DAY = 0.001, 0.004
# What is felt often comes more easily: how she feels is itself shaped by what she lives.
TEMPER_STEP, TEMPER_PER_DAY, TEMPER_HALF_LIFE = .02, .01, 180 * DAY
ECHO = .35  # how much of an old feeling returns when something reminds her of it
MISSING_GROWS, MISSING_FADES = 2 * DAY, 60 * DAY
OVERFLOWS = .6  # a feeling this strong is said, whatever the talk was about

RELATION = {
    "familiarity": 0.0, "trust": 0.4, "intimacy": 0.0, "respect": 0.5,
    "affection": 0.2, "perceived_safety": 0.5, "reciprocity": 0.5,
    "conflict": 0.0, "predictability": 0.3, "understanding": 0.0,
    "confidence": 0.0,
}
RELATION_RATE, RELATION_PER_DAY = 0.1, 0.15
OF_THE_HEART = ("affection", "intimacy")  # these slow down within a day, but never stop

# Needs grow on their own, per day, and are met by what happens.
NEEDS = {"connection": 0.25, "competence": 0.15, "respect": 0.05, "novelty": 0.3}

ACTIONS = ("answer", "clarify", "explore", "share_feeling", "comfort", "celebrate",
           "apologize", "make_peace", "set_boundary", "respect_boundary", "disagree",
           "bring_up")


@dataclass(frozen=True)
class Act:
    """What a kind of message does, before who said it and how surely is counted."""
    fit: dict
    relation: dict = field(default_factory=dict)
    verdict: float | None = None  # what it says about LYA's previous action
    eases: dict = field(default_factory=dict)
    traits: dict = field(default_factory=dict)


# Verdicts come from being right, useful, kept to one's word or respectful.
# How often someone writes, or how attached they are, is never a reward.
ACTS = {
    "chat": Act({"answer": .5, "explore": .4, "share_feeling": .3}, eases={"connection": .1}),
    "question": Act({"answer": .9, "clarify": .1}, eases={"connection": .05}),
    "request": Act({"answer": .9, "clarify": .2}, eases={"connection": .05}),
    "share_good": Act({"celebrate": .9, "explore": .4},
                      {"intimacy": .4, "trust": .2, "affection": .2}, eases={"connection": .2}),
    "share_bad": Act({"comfort": .9, "explore": .2},
                     {"intimacy": .6, "trust": .4}, eases={"connection": .2}),
    "praise": Act({"answer": .5, "share_feeling": .5},
                  {"respect": .4, "affection": .3, "perceived_safety": .2}, 1.0,
                  {"competence": .4, "respect": .2}),
    "thanks": Act({"answer": .6, "share_feeling": .4},
                  {"trust": .3, "reciprocity": .4, "affection": .2}, 1.0,
                  {"competence": .3}, {"empathy": 1}),
    "affection": Act({"share_feeling": .7, "answer": .4},
                     {"affection": .6, "intimacy": .4, "perceived_safety": .3},
                     eases={"connection": .3}, traits={"sensitivity": 1}),
    "apology": Act({"make_peace": .9, "share_feeling": .3},
                   {"conflict": -1.0, "trust": .3, "respect": .3, "perceived_safety": .3},
                   eases={"respect": .3}, traits={"adaptability": 1, "sensitivity": 1}),
    "correction": Act({"apologize": .5, "answer": .5, "clarify": .2},
                      {"respect": .1}, -0.6, traits={"conscientiousness": 1}),
    "criticism": Act({"clarify": .5, "apologize": .4, "answer": .3},
                     {"conflict": .3, "perceived_safety": -.2}, -0.6),
    "insult": Act({"set_boundary": .9, "clarify": .2},
                  {"conflict": .8, "respect": -.5, "perceived_safety": -.7, "affection": -.4,
                   "trust": -.3}, traits={"assertiveness": 1, "sensitivity": -1}),
    "withdraw": Act({"respect_boundary": 1.0}),
    "boundary": Act({"respect_boundary": 1.0}, {"understanding": .4}, -0.3),
    "release": Act({"answer": .7, "share_feeling": .3}, {"trust": .2}),
    "promise": Act({"answer": .6, "share_feeling": .3}, {"trust": .1}),
    "promise_kept": Act({"answer": .5, "celebrate": .4},
                        {"trust": .9, "predictability": .5, "respect": .4}, traits={"agreeableness": 1}),
    "promise_broken": Act({"clarify": .6, "share_feeling": .5},
                          {"trust": -.8, "predictability": -.5, "conflict": .3},
                          traits={"agreeableness": -1}),
    "goodbye": Act({"answer": .7, "share_feeling": .5}),
}
# Romance. What they show in a message; "minor" means they seem to be under 18.
ROMANCE = ("none", "flirt", "confess", "accept", "decline", "minor")
WARMING = {"flirt": .5, "confess": 1.0, "accept": 1.0}
WARM_ACTS = ("affection", "share_good", "share_bad", "thanks", "praise", "promise_kept")
HEART_RATE, HEART_PER_DAY, HEART_HALF_LIFE = .2, .08, 45 * DAY
CONFESS_AGAIN = 30 * DAY
ANSWER_WITHIN = 14 * DAY  # after this long without a word, she no longer waits for a yes
SAYS_YES, SPEAKS_UP = .3, .5  # how much she must be drawn to someone to accept, or to ask herself
STOP = ("withdraw", "boundary")
LET_GO = ("withdraw", "boundary", "goodbye")
# After being asked to stop, LYA does not press with questions or her own feelings.
WITHDRAWN_FOR, BOUNDARY_FOR = 6 * HOUR, 14 * DAY
PRESSING = ("explore", "clarify", "bring_up")
AGAINST = .4  # how much something must go against what she stands for before she says so
UNCLEAR = .4  # below this certainty a message may always be asked about

# How much of a feeling an action lets out, and the most it may ever let out.
EXPRESSION = {
    "answer": (.8, .9), "clarify": (.6, .7), "explore": (.8, .9), "share_feeling": (1.2, 1.0),
    "comfort": (.9, .9), "celebrate": (1.0, 1.0), "apologize": (.8, .8),
    "make_peace": (.9, .9), "set_boundary": (.8, .8), "respect_boundary": (.5, .5),
    "disagree": (.9, .9), "bring_up": (.8, .9),
}

UNIT = ("novelty", "relevance", "certainty", "controllability", "social_significance", "expectedness")
SIGNED = ("goal_congruence", "their_feeling")
CAUSES = ("self", "other", "circumstance")
INPUTS = 1 + len(ACTS) + len(UNIT) + len(SIGNED) + len(CAUSES) + len(RELATION) + 1  # what the network sees


def clip(x, low=0.0, high=1.0):
    return min(high, max(low, x))


def halve(x, seconds, half_life):
    return x * 0.5 ** (max(0.0, seconds) / half_life)


def bigrams(text):
    text = "".join(c for c in text.lower() if c.isalnum())
    return {text[i:i + 2] for i in range(len(text) - 1)} or ({text} if text else set())


# Word pairs so usual that sharing one says nothing.
COMMON = set().union(*map(bigrams, """我們 你們 他們 自己 今天 明天 昨天 現在 最近 以前 之前 之後 時候 有時 每天
    喜歡 討厭 覺得 想要 不想 不要 不是 不會 不能 沒有 還有 可以 可能 應該 需要 知道 因為 所以 但是 如果 雖然 而且 或是
    什麼 怎麼 為什麼 這個 那個 這樣 那樣 一個 一下 一點 有點 很多 非常 真的 已經 還是 就是 都是 也是 只是 開始 剛剛
    我在 我是 我的 我有 我想 我要 你的 你是 在做 事情 東西 名字 名叫 希望 計畫 打算""".split()))


@dataclass
class Feeling:
    """One event's share of one feeling."""
    event: int
    person: str
    emotion: str
    amount: float
    since: float


# What a thought of hers can be about: "view" is what she likes or thinks of anything in
# the world, "want" something she means to do or talk about.
ABOUT = ("them", "us", "self", "view", "want")
HER_OWN = ("self", "view")
GIVEN_UP = .35  # a belief less sure than this is no longer held
WANTS, WANT_LASTS = 3, 21 * DAY

# Writing first. She may, once a day; without an answer she lets a week pass.
REACH_AFTER, REACH_AGAIN, REACH_UNANSWERED = 8 * HOUR, DAY, 7 * DAY
REACH_KNOWN, REACH_URGE = 5, .3


@dataclass
class Memory:
    id: str
    event: int
    person: str
    kind: str  # said | guess | reflection
    text: str
    importance: float
    emotion: float
    confidence: float
    time: float
    sources: list
    replaced_by: str | None = None
    used: int = 0
    about: str = "them"  # for reflections, one of ABOUT
    doubts: list = field(default_factory=list)  # events that speak against it
    first: float = 0.0  # how sure she was when it first came to her
    feelings: dict = field(default_factory=dict)  # what she felt when it happened
    raised: bool = False  # a want she has brought up
    basis: int = 0  # how many events it first rested on


@dataclass
class Romance:
    """Where she stands with one person. Being a couple takes a yes from both."""
    heart: float = 0.0  # how drawn she is to them
    stage: str = "none"  # none | together | apart
    asked: bool = False  # she confessed and has not heard an answer
    confessed: float | None = None  # when she last said it
    declined: bool = False  # they said no; she does not bring it up again unless they do
    minor: bool = False  # never, whatever else is said


@dataclass
class Relation:
    values: dict = field(default_factory=lambda: dict(RELATION))
    expects: float = 0.0  # how well an exchange usually goes
    usual_feeling: float = 0.0
    usual_mistakes: float = 0.1
    inputs: list = field(default_factory=list)  # the message at hand, as the networks see it
    tried: dict = field(default_factory=dict)  # (kind of message, action) -> [answers seen, mistakes]
    foresees: dict | None = None  # how the last reply is expected to be taken
    habits: dict = field(default_factory=dict)  # action -> learnt worth with this person
    last_action: str | None = None
    nudge: dict = field(default_factory=dict)  # the network's say on the message at hand
    messages: int = 0
    last_time: float | None = None
    withdrawn_until: float = 0.0
    boundaries: list = field(default_factory=list)  # (event, their words, holding back until)
    romance: Romance = field(default_factory=Romance)
    may_reach: bool = True  # whether she may write first
    reached: float | None = None  # when she last did
    unanswered: bool = False
    just_raised: bool = False  # she brought something up, and now it is their turn


# What she goes by when guessing how a reply will be taken: the message, what she did, the usual.
FORESEEN = INPUTS + len(ACTIONS) + 3
MISTAKES = ("correction", "criticism", "boundary")
REPLY_WITHIN = 12 * HOUR  # after this, a message is no longer an answer to the last one
CAUTION = 1.5  # what a certain mistake costs an action
DOUBT = 2.0    # how much experience the usual rate of mistakes counts for
FADES = 14 * DAY  # half of what went wrong is let go in this time, so nothing is given up for good
SHAPES = {"lessons": (INPUTS, len(HALF_LIFE) + len(ACTIONS)), "reactions": (FORESEEN, 3)}


# How far the learnt core may move a choice, among the actions that fit the moment at all.
SWAY = .8
HURTFUL = ("insult", "criticism")


class Mind:
    def __init__(self, heart=None, leads=False):
        self.heart, self.leads = heart, bool(heart and leads)  # the learnt core; unless it leads it only watches
        self.sense = {}  # person -> what it made of their last message
        self.time = None
        self.feelings = []
        self.mood = 0.0
        self.needs = {name: 0.3 for name in NEEDS}
        self.traits = dict(TRAITS)
        self.temper = dict.fromkeys(HALF_LIFE, 0.0)  # how much more easily each feeling has come to her
        self.relations = {}
        self.memories = {}
        self.trained = {}  # training event -> that event
        self.versions = {}  # part of her that is trained -> training event in use
        self.spent = {}  # what -> [(when, how much)] over the last day

    def weights(self, part="lessons"):
        version = self.versions.get(part)
        return self.trained[version]["weights"] if version else None

    # ---- time -------------------------------------------------------------

    def pass_time(self, now):
        """Let feelings fade by the time that really passed."""
        if self.time is None:
            self.time = now
        elapsed = max(0.0, now - self.time)
        if now < self.time:  # the clock was corrected: keep what is felt, as of now
            for f in self.feelings:
                f.since -= self.time - now
            for relation in self.relations.values():
                relation.withdrawn_until -= self.time - now
                if relation.romance.confessed is not None:
                    relation.romance.confessed -= self.time - now
                if relation.reached is not None:
                    relation.reached -= self.time - now
                if relation.foresees:
                    relation.foresees["time"] -= self.time - now
                relation.boundaries = [(i, words, t and t - self.time + now)
                                       for i, words, t in relation.boundaries]
            for m in self.memories.values():
                m.time = min(m.time, now)
            self.spent = {what: [(t - self.time + now, x) for t, x in past]
                          for what, past in self.spent.items()}
        self.time = now
        self.mood = halve(self.mood, elapsed, MOOD_HALF_LIFE)
        for name, rate in NEEDS.items():
            self.needs[name] = clip(self.needs[name] + rate * elapsed / DAY)
        for relation in self.relations.values():
            relation.values["conflict"] = halve(relation.values["conflict"], elapsed, CONFLICT_HALF_LIFE)
            if relation.romance.stage != "together":
                relation.romance.heart = halve(relation.romance.heart, elapsed, HEART_HALF_LIFE)
        self.temper = {e: halve(x, elapsed, TEMPER_HALF_LIFE) for e, x in self.temper.items()}
        self.feelings = [f for f in self.feelings if self.strength(f) > GONE]

    def strength(self, feeling):
        linger = 1.0
        if feeling.emotion in UNPLEASANT:
            linger = 0.6 + self.traits["neuroticism"]
        return halve(feeling.amount, self.time - feeling.since, HALF_LIFE[feeling.emotion] * linger)

    def emotions(self, person=None):
        """Strength of each feeling now; with `person`, only the share they caused."""
        parts = {name: [] for name in HALF_LIFE}
        for f in self.feelings:
            if person is None or f.person == person:
                parts[f.emotion].append(self.strength(f))
        for other in self.relations if person is None else [person]:
            parts["longing"].append(self.missing(other))
        now = {}
        for name, strengths in parts.items():
            left = 1.0
            # Each further cause of the same feeling adds half as much as the one before.
            for i, x in enumerate(sorted(strengths, reverse=True)[:20]):
                left *= 1.0 - x * 0.5 ** i
            now[name] = 1.0 - left
        return now

    def missing(self, person):
        """How much she misses someone: by how close they are and how long it has been.

        It says something about her, not about them: no judgement of theirs is made of it.
        """
        relation = self.relations.get(person)
        if not relation or relation.last_time is None:
            return 0.0
        away = max(0.0, self.time - relation.last_time)
        close = max(relation.values["intimacy"], relation.romance.heart)
        return .95 * close * (1 - 0.5 ** (away / MISSING_GROWS)) * 0.5 ** (away / MISSING_FADES)

    def _echo(self, event):
        """Old feelings that come back because this brings something to mind."""
        said = set().union(*map(bigrams, [event.get("text", ""), *event["reading"].get("look_for", ())]))
        echo = {}
        for number in event.get("recalled", ()):
            memory = self.memories.get(number)
            if memory and said & bigrams(memory.text.replace("對方", "")) - COMMON:
                for e, x in memory.feelings.items():
                    echo[e] = max(echo.get(e, 0.0), ECHO * x)
        return {e: x for e, x in echo.items() if x > .03}

    def relation(self, person):
        return self.relations.setdefault(person, Relation())

    # ---- what an event does ----------------------------------------------

    def feel(self, event):
        """Take in one message. Returns what changed."""
        reading, person = event["reading"], event["person"]
        act = ACTS[reading["act"]]
        self.pass_time(event["time"])
        relation = self.relation(person)
        sure = reading["certainty"]
        if relation.last_time:
            kept = 0.5 ** (max(0.0, self.time - relation.last_time) / FADES)
            relation.tried = {k: [answers * kept, mistakes * kept]
                              for k, (answers, mistakes) in relation.tried.items()}
        told, relation.foresees = relation.foresees, None
        if told and self.time - told["time"] > REPLY_WITHIN:
            told = None
        surprise = reading["goal_congruence"] - (told["guess"][1] if told else relation.expects)

        inputs = [1.0, *(float(reading["act"] == a) for a in ACTS), *(reading[n] for n in UNIT + SIGNED),
                  *(float(reading["responsibility"] == c) for c in CAUSES),
                  *relation.values.values(), self.mood]
        relation.inputs = inputs
        signal = self.signal(event)
        if self.heart:
            self.sense[person] = self.heart.hear(person, look(reading), self.time)
        plain = self._arouse(reading, relation, surprise, signal, self.missing(person))
        for e, x in self._echo(event).items():
            plain[e] = 1 - (1 - plain.get(e, 0.0)) * (1 - x)
        meant = self.meant(event)
        plain = {e: x * meant if e in UNPLEASANT else x for e, x in plain.items()}
        felt, relation.nudge = plain, dict.fromkeys(ACTIONS, 0.0)
        if self.weights():
            feelings, actions = network.run(self.weights(), inputs, len(HALF_LIFE))
            felt = {e: network.nudged(plain.get(e, 0.0), n) for e, n in zip(HALF_LIFE, feelings)}
            felt = {e: x for e, x in felt.items() if x > .03}
            relation.nudge = dict(zip(ACTIONS, actions))
        if signal == "minor" or relation.romance.minor:
            felt.pop("jealousy", None)
        if reading["act"] == "apology":
            for f in self.feelings:
                if f.person == person and f.emotion in ("anger", "disappointment", "disgust"):
                    f.amount *= 1.0 - 0.6 * sure
        for emotion, amount in felt.items():
            self.feelings.append(Feeling(event["id"], person, emotion, amount, self.time))
            self.temper[emotion] += self._ration(
                ("temper", emotion), TEMPER_STEP * amount * (1 - self.temper[emotion]), TEMPER_PER_DAY)
        pleasant = max((felt.get(e, 0) for e in PLEASANT), default=0)
        unpleasant = max((felt.get(e, 0) for e in UNPLEASANT), default=0)
        self.mood = clip(self.mood + 0.15 * (pleasant - unpleasant), -1, 1)

        moved = self._relate(relation, person, act, sure * meant, surprise, len(reading["facts"]))
        together = relation.romance.stage == "together"
        drawn = self._court(person, reading, signal)
        if act.verdict is not None and relation.last_action:
            old = relation.habits.get(relation.last_action, 0.0)
            relation.habits[relation.last_action] = old + 0.2 * sure * (act.verdict - old)
        mistaken = reading["act"] in MISTAKES
        if told:
            # Correcting an answer is about what it said, not about having answered.
            wrong = mistaken and (reading["act"], told["situation"][1]) != ("correction", "answer")
            seen = relation.tried.setdefault(told["situation"], [0.0, 0.0])
            seen[0] += sure
            seen[1] += sure * wrong
        rate = 0.2 * sure
        relation.expects += rate * (reading["goal_congruence"] - relation.expects)
        relation.usual_feeling += rate * (reading["their_feeling"] - relation.usual_feeling)
        relation.usual_mistakes += rate / 2 * (mistaken - relation.usual_mistakes)
        for need, amount in act.eases.items():
            self.needs[need] = clip(self.needs[need] - amount)
        self.needs["novelty"] = clip(self.needs["novelty"] - 0.3 * reading["novelty"])
        grown = {}
        for trait, direction in act.traits.items():
            goal = clip(self.traits[trait] + direction * sure * TRAIT_STEP)
            change = self._ration(("trait", trait), goal - self.traits[trait], TRAIT_PER_DAY)
            self.traits[trait] += change
            if change:
                grown[trait] = change
        self._remember(event, felt)
        if reading["act"] == "withdraw" and sure >= UNCLEAR:
            relation.withdrawn_until = self.time + WITHDRAWN_FOR
        if reading["act"] == "boundary" and sure >= UNCLEAR:
            until = self.time + BOUNDARY_FOR if reading.get("stop_asking") else 0.0
            relation.boundaries = [*relation.boundaries, (event["id"], event["text"][:200], until)]
        if reading["act"] == "release" and sure >= UNCLEAR:
            relation.withdrawn_until = 0.0
            relation.boundaries = [b for b in relation.boundaries if b[0] not in reading.get("lifts", ())]
        relation.messages += 1
        relation.unanswered = False
        relation.last_time = self.time
        return {"felt": felt, "relation": moved, "traits": grown, "surprise": surprise,
                "heart": drawn,
                "left": together and relation.romance.stage != "together",
                "plain": plain, "inputs": inputs, "guessed": told["guess"] if told else None}

    def meant(self, event):
        """How much of a harsh message counts, by what she has learnt about who says it.

        The same words hurt less from someone who is teasing. At least a quarter always counts.
        What was lived through stays as it was, whichever core leads now.
        """
        led = event.get("led", self.leads and "decision" not in event)
        if not led or not self.heart or event["reading"]["act"] not in HURTFUL:
            return 1.0
        means = self.sense[event["person"]]["means"]
        return .25 + .75 * clip(means["hurting"] + means["strained"])

    def _arouse(self, r, relation, surprise, signal, missed):
        t, bond = self.traits, relation.values
        counts = r["relevance"] * (.4 + .6 * r["certainty"])
        good = max(0.0, r["goal_congruence"]) * counts
        bad = max(0.0, -r["goal_congruence"]) * counts
        by = {cause: 1.0 if r["responsibility"] == cause else 0.0 for cause in CAUSES}
        theirs, sure, hold = r["their_feeling"], r["certainty"], r["controllability"]
        # Their mood is shared, except the pleasure or upset of someone hurting LYA.
        share = 0.0 if r["act"] == "insult" else t["empathy"] * (1 - by["other"] * bad)
        raw = {
            "joy": good * (.5 + .5 * t["extraversion"]) + .4 * max(0, theirs) * share,
            "sadness": .6 * bad * (1 - .5 * hold) * (1 - .5 * by["other"])
                       + .5 * max(0, -theirs) * share,
            "anger": bad * by["other"] * sure * (.4 + .6 * r["social_significance"]),
            "fear": .7 * bad * (1 - hold) * (1 - .5 * sure),
            "surprise": r["novelty"] * (1 - r["expectedness"]),
            "disgust": .6 * bad * by["other"] * sure if r["act"] == "insult" else 0.0,
            "curiosity": r["novelty"] * r["relevance"] * t["curiosity"],
            "affection": (.7 * good + .3 * max(0, -theirs) * share)
                         * r["social_significance"] * (.5 + .5 * bond["affection"]),
            "disappointment": .6 * max(0, -surprise) * r["relevance"] * (.5 + .5 * bond["trust"])
                              * (1 - .5 * by["self"]),
            "guilt": .9 * bad * by["self"],
            "loneliness": .8 * bad * bond["intimacy"] if r["act"] in LET_GO else 0.0,
            "anticipation": .5 * r["relevance"] * max(0.2, good) if r["act"] == "promise" else 0.0,
        }
        heart = relation.romance.heart
        if signal in WARMING and r["act"] != "insult":
            raw["joy"] += .3 * sure * (.2 + heart)
            raw["affection"] += .5 * sure * (.2 + heart)
        elif signal == "decline":
            raw["sadness"] += .7 * sure * heart
        if r["act"] != "insult":
            raw["joy"] += .5 * missed
        raw["longing"] = .6 * missed
        raw["jealousy"] = r.get("rival", 0.0) * sure * heart
        raw["gratitude"] = .7 * good * by["other"] * (.5 + .5 * bond["trust"])
        raw["pride"] = .7 * good if r["act"] in ("praise", "thanks") else 0.0
        gain = .6 + .6 * t["sensitivity"]
        felt = {}
        for name, x in raw.items():
            tint = self.mood if name in PLEASANT else -self.mood if name in UNPLEASANT else 0.0
            x = clip(x * gain * (1 + .3 * tint) * (1 + self.temper[name]), 0, .95)
            if x > .03:
                felt[name] = x
        return felt

    # ---- romance ------------------------------------------------------------

    def signal(self, event):
        """What they showed, if it is clear enough and may count with this person."""
        reading, romance = event["reading"], self.relation(event["person"]).romance
        shown = reading.get("romance", "none")  # events from before she could love have none
        if shown == "minor":
            return shown  # when in doubt, too
        if romance.minor or reading["certainty"] < UNCLEAR:
            return "none"
        return shown

    def taken(self, person):
        """Whether she is together with someone else."""
        return any(p != person and r.romance.stage == "together" for p, r in self.relations.items())

    def waiting(self, person):
        """Whether someone else may still answer her confession."""
        return any(p != person and r.romance.asked and self.time - (r.last_time or 0) < ANSWER_WITHIN
                   for p, r in self.relations.items())

    def _court(self, person, reading, signal):
        """Let what they showed move her heart. Returns by how much."""
        relation = self.relation(person)
        romance, old, sure = relation.romance, relation.romance.heart, reading["certainty"]
        if signal == "minor":
            relation.romance = Romance(minor=True)
            self.feelings = [f for f in self.feelings if (f.person, f.emotion) != (person, "jealousy")]
            for m in self.memories.values():
                if m.person == person:
                    m.feelings.pop("jealousy", None)
            return -old
        if romance.minor:
            return 0.0
        if signal == "decline":
            romance.stage = "apart" if romance.stage == "together" else romance.stage
            romance.declined, romance.asked, romance.heart = True, False, .7 * old
            return romance.heart - old
        if reading["act"] == "insult":
            romance.heart = max(0.0, old - .15 * sure)
            return romance.heart - old
        if signal in WARMING:
            romance.declined = False
        # Her heart is her own: it can open to someone she has grown close to without being
        # courted, and a no or another love changes what she does about it, not what she feels.
        warm = WARMING.get(signal, 0.0)
        if not warm and reading["act"] in WARM_ACTS:
            warm = .5 * max(relation.values["intimacy"], old)
        fresh = .2 + .8 * reading["novelty"]  # the same words over and over move her less
        change = HEART_RATE * sure * warm * fresh * (1 - old) * (.5 + relation.values["trust"])
        romance.heart += self._ration(("heart", person), change, HEART_PER_DAY, slowing=True)
        return romance.heart - old

    def _choose_love(self, event, action):
        """Her own choice about being together: accept, not_yet, taken, confess, end or nothing."""
        person, act = event["person"], event["reading"]["act"]
        relation = self.relation(person)
        romance, bond = relation.romance, relation.values
        if romance.minor or action == "set_boundary" and romance.stage != "together":
            return None
        if romance.stage == "together":
            hurt = bond["trust"] < .2 or bond["conflict"] > .6
            return "end" if hurt and act not in LET_GO else None
        well = bond["trust"] >= .4 and bond["conflict"] < .3
        if self.signal(event) in ("confess", "accept"):
            if self.taken(person):
                return "taken"
            return "accept" if well and romance.heart >= SAYS_YES else "not_yet"
        # Saying what she feels is free, but a confession asks for an answer.
        held = self.time < max([relation.withdrawn_until, *(until for _, _, until in relation.boundaries)])
        hard = act in ("insult", "criticism", "share_bad") or event["reading"].get("against", 0.0) >= AGAINST
        lately = romance.confessed is not None and self.time - romance.confessed < CONFESS_AGAIN
        if (action == "share_feeling" and well and romance.heart >= SPEAKS_UP
                and not (held or hard or lately or romance.asked or romance.declined or self.taken(person) or self.waiting(person))):
            return "confess"
        return None

    def _ration(self, what, change, per_day, slowing=False):
        """Slow things stay slow: a flood within a day cannot buy trust or a new character.

        With `slowing` there is no limit, only less and less effect: each `per_day` halves it.
        """
        if not change:
            return 0.0
        key = (what, change > 0)
        past = [(t, x) for t, x in self.spent.get(key, ()) if self.time - t < DAY]
        spent = sum(x for _, x in past)
        if slowing:
            change *= 0.5 ** (spent / per_day)
        else:
            change = math.copysign(min(abs(change), max(0.0, per_day - spent)), change)
        self.spent[key] = [*past, (self.time, abs(change))] if change else past
        return change

    def _relate(self, relation, person, act, sure, surprise, learnt):
        wanted = dict(act.relation)
        wanted["familiarity"] = .2
        wanted["confidence"] = .2
        wanted["predictability"] = wanted.get("predictability", 0) + .3 * (.3 - abs(surprise))
        wanted["understanding"] = wanted.get("understanding", 0) + .3 * learnt
        moved = {}
        for name, direction in wanted.items():
            old = relation.values[name]
            room = 1.0 - old if direction > 0 else 1.0  # closeness gets harder to add to
            goal = clip(old + RELATION_RATE * sure * room * clip(direction, -1, 1))
            limit = RELATION_PER_DAY * (2 if direction < 0 or name == "conflict" else 1)
            change = self._ration(("relation", person, name), goal - old, limit, name in OF_THE_HEART)
            relation.values[name] = old + change
            if abs(change) > 1e-9:
                moved[name] = change
        return moved

    def _remember(self, event, felt):
        emotion = max(felt.values(), default=0.0)
        reading, person = event["reading"], event["person"]
        for i, fact in enumerate(reading["facts"]):
            if not fact["text"]:  # forgotten, but what it made outdated stays outdated
                if fact.get("replaces") in self.memories:
                    self.memories[fact["replaces"]].replaced_by = f"{event['id']}.{i}"
                continue
            new = Memory(f"{event['id']}.{i}", event["id"], person, fact["kind"], fact["text"],
                         fact["importance"], emotion, fact["confidence"], self.time, [event["id"]],
                         feelings={e: x for e, x in felt.items() if x > .1})
            self.memories[new.id] = new
            old = self.memories.get(fact.get("replaces"))
            if (old and old.person == person and old.id != new.id
                    and old.kind != "reflection"  # what she thinks changes by evidence, not by being told
                    and not (old.kind == "said" and new.kind == "guess")):
                old.replaced_by = new.id
        for used in event.get("recalled", ()):
            if used in self.memories:
                self.memories[used].used += 1

    def reflect(self, event):
        """Keep conclusions as conclusions: never as something that happened.

        What came later can make a belief surer, or overturn it. How sure is counted
        from the events for and against, not taken from the language model's word.
        """
        self.pass_time(event["time"])
        for i, thought in enumerate(event["reading"]["thoughts"]):
            number = f"{event['id']}.{i}"
            if thought.get("updates"):
                self._weigh_belief(self.memories.get(thought["updates"]), thought, event, number)
                continue
            sure = min(.6, thought["confidence"])
            self.memories[number] = Memory(
                number, event["id"], event["person"], "reflection", thought["text"], .6, 0.0, sure,
                self.time, thought["sources"], about=thought.get("about", "them"), first=sure,
                basis=len(thought["sources"]))

    def _weigh_belief(self, belief, thought, event, number):
        if not belief or belief.kind != "reflection" or belief.person != event["person"] or belief.replaced_by:
            return
        if belief.about == "want":
            if not thought["holds"]:  # done, or no longer wanted
                belief.replaced_by = number
            return
        known = {*belief.sources, *belief.doubts}
        fresh = [s for s in thought["sources"] if s not in known]
        if thought["holds"]:
            belief.sources = [*belief.sources, *fresh]
        else:
            belief.doubts = [*belief.doubts, *fresh]
        more = len(belief.sources) - belief.basis
        belief.confidence = min(.9, (2 * belief.first + more) / (2 + more + len(belief.doubts)))
        if not thought["holds"] and belief.confidence < GIVEN_UP:
            belief.replaced_by = number

    def beliefs(self, person, most=4):
        """What she has come to think, surest first: as much of her own as of them and the two of them."""
        held = [m for m in self.memories.values() if m.person == person and m.kind == "reflection"
                and m.about != "want" and not m.replaced_by]
        held.sort(key=lambda m: (-m.confidence, -m.time, m.id))
        return [*[m for m in held if m.about not in HER_OWN][:most], *self.stands(person, most)]

    def stands(self, person, most=4):
        """What she has come to like, think and know of herself."""
        held = [m for m in self.memories.values() if m.person == person and m.about in HER_OWN and not m.replaced_by]
        return sorted(held, key=lambda m: (-m.confidence, -m.time, m.id))[:most]

    def topic(self, person):
        """What she would bring up next: the want that has waited longest, each only once.

        Not one from before a boundary they set: it may be the very thing they meant.
        """
        since = max((number for number, _, _ in self.relation(person).boundaries), default=0)
        return next((m for m in reversed(self.wants(person)) if not m.raised and m.event > since), None)

    def wants(self, person):
        """What she means to do or talk about with them: first what she has not brought up, newest first."""
        open_ = [m for m in self.memories.values() if m.person == person and m.about == "want"
                 and not m.replaced_by and self.time - m.time < WANT_LASTS]
        return sorted(open_, key=lambda m: (m.raised, -m.time, m.id))[:WANTS]

    # ---- writing first -------------------------------------------------------

    def urge(self, person):
        """How much she wants to write to them herself."""
        relation = self.relation(person)
        close = max(relation.values["intimacy"], relation.romance.heart)
        return (.5 * self.needs["connection"] + .3 * close + .2 * bool(self.topic(person)) + .3 * self.missing(person)
                + .15 * (relation.romance.stage == "together") - .5 * relation.values["conflict"])

    def would_reach(self, person):
        """Whether she writes first now. Being asked not to press or disturb settles it."""
        relation = self.relations.get(person)
        if not relation or not relation.may_reach or relation.messages < REACH_KNOWN:
            return False
        if self.time < relation.withdrawn_until or any(until for _, _, until in relation.boundaries):
            return False
        if self.time - relation.last_time < REACH_AFTER:
            return False
        pause = REACH_UNANSWERED if relation.unanswered else REACH_AGAIN
        if relation.reached is not None and self.time - relation.reached < pause:
            return False
        return self.urge(person) >= REACH_URGE

    def reached_out(self, event):
        self.pass_time(event["time"])
        relation = self.relation(event["person"])
        relation.reached, relation.unanswered = self.time, True
        relation.last_action = relation.foresees = None  # what they say next is not about the reply before
        self.needs["connection"] = clip(self.needs["connection"] - .1)
        self._raise(event)

    def _raise(self, event):
        want = self.memories.get(event["decision"].get("want"))
        self.relation(event["person"]).just_raised = event["decision"]["action"] in ("bring_up", "reach_out")
        if want and want.person == event["person"]:
            want.raised = True

    # ---- remembering -------------------------------------------------------

    def recall(self, person, text, limit=8):
        """This person's memories only, best first: what fits the words, and a few that matter."""
        mine = [m for m in self.memories.values() if m.person == person and m.about != "want"]
        if not mine:
            return []
        grams = {m.id: bigrams(m.text) for m in mine}
        count = {}
        for g in grams.values():
            for x in g:
                count[x] = count.get(x, 0) + 1
        query = bigrams(text)
        weight = {x: math.log(1 + len(mine) / count[x]) for x in query if x in count}
        found = {m.id: sum(w for x, w in weight.items() if x in grams[m.id]) for m in mine}
        best = max(found.values()) or 1.0

        def score(m):
            age = max(0.0, self.time - m.time)
            value = (.30 * found[m.id] / best + .25 * m.importance + .20 * m.emotion
                     + .15 * 0.5 ** (age / (30 * DAY)) + .10 * min(1.0, m.used / 5))
            return value * (.5 if m.replaced_by else 1.0)

        ranked = sorted(mine, key=lambda m: (-score(m), m.id))
        fitting = [m for m in ranked if found[m.id]]
        return [*fitting, *[m for m in ranked if not found[m.id]][:2]][:limit]

    # ---- deciding ----------------------------------------------------------

    def weigh(self, event, plain=False):
        """Score every action that is allowed now; `plain` leaves the network out."""
        reading, person = event["reading"], event["person"]
        act, relation = ACTS[reading["act"]], self.relation(person)
        now, due, bond, t = self.emotions(), self.emotions(person), relation.values, self.traits
        allowed = ("respect_boundary",) if reading["act"] in STOP else ACTIONS
        if self.time < max([relation.withdrawn_until, *(until for _, _, until in relation.boundaries)]):
            unclear = reading["certainty"] < UNCLEAR
            allowed = tuple(a for a in allowed if a not in PRESSING or a == "clarify" and unclear)
        topic = self.topic(person)
        if not topic or relation.just_raised:
            allowed = tuple(a for a in allowed if a != "bring_up")
        pull = {
            "clarify": .5 * (1 - reading["certainty"]),
            "explore": .25 * now["curiosity"] * t["curiosity"] + .1 * self.needs["novelty"],
            "share_feeling": .3 * bond["intimacy"] + .1 * self.needs["connection"] - .3 * bond["conflict"],
            "comfort": .4 * t["empathy"] * max(0, -reading["their_feeling"]),
            "celebrate": .3 * max(0, reading["their_feeling"]),
            "apologize": .6 * due["guilt"],
            "set_boundary": .4 * due["anger"] * t["assertiveness"],
        }
        scores = {}
        for action in allowed:
            fit = act.fit.get(action, 0.0)
            scores[action] = (fit + pull.get(action, 0.0) + .2 * relation.habits.get(action, 0.0)
                              if fit else 0.0)
        against = reading.get("against", 0.0)
        # Her own good mood does not talk over a question, trouble or an apology: it shows in
        # the answer. What hurts may come first. When she is
        # insulted or pushed, standing up for herself is how the feeling comes out.
        counts = UNPLEASANT if reading["act"] in ("question", "request", "share_bad", "apology") else [
            e for e in due if e not in ("curiosity", "surprise")]
        strongest = max(due[e] for e in counts)
        pushed = reading["act"] == "insult" or against >= AGAINST and reading["certainty"] >= UNCLEAR
        if "share_feeling" in allowed and strongest >= OVERFLOWS and not pushed:  # too much to keep in
            scores["share_feeling"] = max(scores["share_feeling"], 1.3 * strongest)
        if "clarify" in allowed and reading["certainty"] < UNCLEAR:
            scores["clarify"] = max(scores["clarify"], .4 + pull["clarify"])
        if ("bring_up" in allowed and reading["act"] == "chat" and against < AGAINST
                and self.signal(event) in ("none", "flirt") and reading["their_feeling"] > -.3
                and reading["certainty"] >= UNCLEAR):
            # Small talk leaves room for what she has on her mind, more so the more her own way she goes.
            scores["bring_up"] = .4 + .4 * t["independence"] - .3 * reading["novelty"]
        # An insult calls for a boundary, which is standing up for herself already.
        if "disagree" in allowed and reading["act"] != "insult" and against >= AGAINST and reading["certainty"] >= UNCLEAR:
            scores["disagree"] = 1.5 * against * (.6 + .5 * t["assertiveness"])
        if relation.tried:
            # Standing by a boundary or by what she thinks is never unlearnt by being criticised for it.
            risk = {a: 0.0 if a.endswith("_boundary") or a == "disagree" else self.risk(relation, reading["act"], a)
                    for a in scores}
            least = min((risk[a] for a, s in scores.items() if s > 0), default=0.0)
            # Something that fits stays ahead of everything that does not.
            scores = {a: max(.05, s - CAUTION * max(0.0, risk[a] - least)) if s > 0 else s
                      for a, s in scores.items()}
        if not plain:
            scores = {a: s + relation.nudge.get(a, 0.0) for a, s in scores.items()}
        return scores

    def _led(self, event, scores):
        """Let the learnt core move the choice: it imagines how each way of answering would turn out.

        Only among actions that fit the moment, and after the limits have taken out what may not be done.
        """
        if not self.leads:
            return scores
        fitting = {a: s for a, s in scores.items() if s > 0}
        if len(fitting) < 2:
            return scores
        values = self.heart.imagine(event["person"])
        best = max(values[DID[a]] for a in fitting)
        spread = max(values.values()) - min(values.values()) or 1.0
        return {a: max(.01, s + SWAY * (values[DID[a]] - best) / spread) if s > 0 else s for a, s in scores.items()}

    def decide(self, event):
        """Choose what to do and how much feeling to show. Feelings push; limits hold."""
        scores = self._led(event, self.weigh(event))
        action = max(scores, key=lambda a: scores[a])
        now, due, t = self.emotions(), self.emotions(event["person"]), self.traits
        share, most = EXPRESSION[action]
        felt = max(.3 * now[e] + .7 * due[e] for e in now)  # others' doing shows little here
        show = min(most, felt * share * (.5 + .5 * t["extraversion"]))
        topic = self.topic(event["person"]) if action == "bring_up" else None
        return {"action": action, "expression": round(show, 3), "want": topic.id if topic else None,
                "romance": self._choose_love(event, action),
                "scores": {a: round(s, 3) for a, s in scores.items() if s}}

    def foresee(self, person, action):
        """How this person would probably take this action now."""
        relation = self.relation(person)
        base = [relation.usual_feeling, relation.expects, relation.usual_mistakes]
        x = [*relation.inputs, *(float(a == action) for a in ACTIONS), *base]
        weights = self.weights("reactions")
        guess = network.foresee(network.raw(weights, x), base) if weights else base
        return {"x": x, "base": base, "guess": guess}

    @staticmethod
    def risk(relation, act, action):
        """How often this went wrong with this person, in this kind of moment.

        From what really followed, not from the network: it has never seen what an
        untried action would have led to. Something untried is simply as usual, and being
        answered without trouble is no better than that: silence must not count against.
        """
        answers, mistakes = relation.tried.get((act, action), (0.0, 0.0))
        usual = relation.usual_mistakes
        return max(usual, (mistakes + DOUBT * usual) / (answers + DOUBT))

    def acted(self, event):
        relation, action = self.relation(event["person"]), event["decision"]["action"]
        relation.last_action = action
        if self.heart:
            self.heart.did(event["person"], DID[action])
        self._raise(event)
        romance, choice = relation.romance, event["decision"].get("romance")
        if choice and not romance.minor:
            romance.asked = choice == "confess"
            romance.confessed = self.time if romance.asked else romance.confessed
        if choice == "accept" and not romance.minor:
            # Forgetting can remove the end of an earlier love. The later choice stands.
            for other in self.relations.values():
                other.romance.asked = False
                if other.romance.stage == "together":
                    other.romance.stage = "apart"
            romance.stage = "together"
        elif choice == "end" and romance.stage == "together":
            romance.stage, romance.heart = "apart", romance.heart / 2
        relation.foresees = {**self.foresee(event["person"], action), "event": event["id"], "time": self.time,
                              "situation": (event["reading"]["act"], action)}

    def live(self, event):
        """Take in one recorded event completely."""
        if event["kind"] == "reflection":
            return self.reflect(event)
        if event["kind"] == "initiative":
            return self.reached_out(event)
        if event["kind"] == "setting":
            relation = self.relation(event["person"])
            relation.may_reach = event["may_reach"]
            relation.reached = event.get("reached", relation.reached)
            return None
        if event["kind"] == "lesson":  # counts once it is trained on
            return None
        if event["kind"] == "training":
            part = event.get("part", "lessons")
            # Undoing names the earlier versions, newest first; a deleted one is passed over.
            if event.get("undo"):
                self.versions[part] = next((i for i in event.get("before", ()) if i in self.trained), None)
            elif network.sound(event["weights"], *SHAPES[part]):
                self.trained[event["id"]] = event
                self.versions[part] = event["id"]
            return None
        changed = self.feel(event)
        self.acted(event)
        return changed
