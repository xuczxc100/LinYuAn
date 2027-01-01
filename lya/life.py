"""LYA's life: one file of events, and the mind that follows from them."""

import contextlib
import copy
import fcntl
import json
import os
import sqlite3
import time
from pathlib import Path

from . import foresight, language, learning
from .heart import Heart, named as feelings_named
from .mind import ACTIONS, COMMON, CORE, HALF_LIFE, Mind, bigrams

TRAINERS = {"lessons": learning.train, "reactions": foresight.train}
ENOUGH = {"lessons": 7, "reactions": 20}  # new examples before she trains by herself
RECENT = 6  # earlier exchanges shown to the language model
AWAKE = range(9, 22)  # hours of the day in which she may write first


def home():
    return Path(os.environ.get("LYA_HOME") or Path.home() / ".lya")


class Asleep(RuntimeError):
    pass


def named(person):
    """Who is meant. An empty name must never come to mean everyone."""
    person = language.clean(person)
    if not person:
        raise ValueError("需要說話的人")
    return person


def _called(person):
    """A name to give the language model. An account number is not one, and stays here."""
    return {} if person.isdecimal() else {"from": person}


class Lya:
    def __init__(self, folder=None, model=None, clock=time.time, writing=True, core=None):
        """`core` is what the learnt core does: off (the default), watch (no effect on her) or lead."""
        self.core = core or os.environ.get("LYA_CORE") or "off"
        if self.core not in ("off", "watch", "lead"):
            raise ValueError("LYA_CORE 只能是 off、watch 或 lead")
        folder = Path(folder or home())
        folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.lock = None
        if writing:
            self.lock = open(folder / "lock", "w")
            try:
                fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as error:
                self.lock.close()
                raise Asleep("LYA 正在另一個程式裡醒著，先關掉那邊。") from error
        path = folder / "life.db"
        if not path.exists():
            os.close(os.open(path, os.O_CREAT | os.O_WRONLY, 0o600))
        self.db = sqlite3.connect(path, isolation_level=None)
        self.db.execute("PRAGMA secure_delete=ON")
        self.db.execute("""CREATE TABLE IF NOT EXISTS events(
            id INTEGER PRIMARY KEY AUTOINCREMENT, time REAL NOT NULL, kind TEXT NOT NULL,
            person TEXT NOT NULL, body TEXT NOT NULL)""")
        self.model, self.clock = model, clock
        self.tried = {}
        self.mind = self.relive()

    def close(self):
        self.db.close()
        if self.lock:
            self.lock.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    # ---- the record ----------------------------------------------------------

    def events(self, person=None, last=None, kind=None):
        asked = {"person": person, "kind": kind}
        args = [v for v in asked.values() if v is not None]
        where = " AND ".join(f"{k}=?" for k, v in asked.items() if v is not None)
        where = f"WHERE {where}" if where else ""
        limit = f"LIMIT {int(last)}" if last else ""
        rows = self.db.execute(
            f"SELECT id,time,kind,person,body FROM events {where} ORDER BY id DESC {limit}", args)
        return [{"id": i, "time": t, "kind": k, "person": p, **json.loads(b)}
                for i, t, k, p, b in reversed(rows.fetchall())]

    def _write(self, event):
        self.db.execute("INSERT INTO events(id,time,kind,person,body) VALUES(?,?,?,?,?)",
                        (event["id"], event["time"], event["kind"], event["person"],
                         _body(event)))

    def _next_id(self):
        row = self.db.execute("SELECT seq FROM sqlite_sequence WHERE name='events'").fetchone()
        return (row[0] if row else 0) + 1

    def relive(self, until=None):
        events = self.events()
        mind = self._new_mind(events)
        for event in events:
            if until is not None and event["id"] > until:
                break
            mind.live(event)
        return mind

    def _new_mind(self, events):
        """The learnt core is also needed to live again through what it once led."""
        led = self.core != "off" or any(e.get("led") for e in events)
        return Mind(Heart() if led else None, self.core == "lead")

    # ---- living ----------------------------------------------------------------

    def hear(self, person, text):
        """Take in a message and answer it. If the language model fails, nothing happened."""
        person, text = named(person), language.clean(text)
        if not text:
            raise ValueError("需要說話的內容")
        now = self.clock()
        mind = copy.deepcopy(self.mind)
        mind.pass_time(now)
        recent, turns = self._recent(person)
        known = mind.recall(person, text)
        romance, stands = mind.relation(person).romance, mind.stands(person)
        reading = language.read(self.model, {
            "message": text, "recent": turns,
            "known": [{"id": m.id, "text": m.text, "kind": m.kind} for m in known if not m.replaced_by],
            "romance": {"stage": romance.stage, "asked": romance.asked},
            "stands": [{"text": m.text, "sure": round(m.confidence, 2)} for m in stands],
            "boundaries": [{"id": i, "text": words} for i, words, _ in mind.relation(person).boundaries]})
        event = {"id": self._next_id(), "time": now, "kind": "message", "person": person,
                 "text": text, "reading": reading, "model": self.model.name, "core": CORE}
        if mind.leads:
            event["led"] = mind.heart.w.version
        recalled = mind.recall(person, " ".join([text, *reading["look_for"]]))
        event["recalled"] = [m.id for m in recalled]
        recalled, wants = self._in_mind(mind, person, recalled)
        # Everything the language model saw, so that forgetting can find what came of it.
        event["seen"] = sorted({m.id for m in [*known, *stands, *recalled, *wants]})
        event["context"] = [e["id"] for e in recent]
        left = mind.feel(event)["left"]
        event["decision"] = mind.decide(event)
        event["reply"] = language.speak(self.model, self._state(mind, event, recalled, wants, turns, left))
        mind.acted(event)
        self._write(event)
        self.mind = mind
        return event

    def _recent(self, person):
        recent = [e for e in self.events(person) if e["kind"] in ("message", "initiative")][-RECENT:]
        return recent, [{"them": e["text"], "lya": "" if e["reply"] == REMOVED else e["reply"]} for e in recent]

    @staticmethod
    def _in_mind(mind, person, recalled):
        """What she goes into a reply with: what came up, what she believes, and what she wants."""
        there = {m.id for m in recalled}
        return [*recalled, *(m for m in mind.beliefs(person) if m.id not in there)], mind.wants(person)

    def may_write(self, person):
        """Whether she would write to them first at this moment."""
        now = self.clock()
        if time.localtime(now).tm_hour not in AWAKE:
            return False
        mind = copy.deepcopy(self.mind)
        mind.pass_time(now)
        return mind.would_reach(person)

    def reach_out(self, person):
        """Write first, if she wants to. Returns the event, or None."""
        person = named(person)
        if not self.may_write(person):
            return None
        now = self.clock()
        mind = copy.deepcopy(self.mind)
        mind.pass_time(now)
        recent, turns = self._recent(person)
        about = mind.recall(person, " ".join(w.text for w in mind.wants(person)))
        recalled, wants = self._in_mind(mind, person, about)
        topic = mind.topic(person)
        event = {"id": self._next_id(), "time": now, "kind": "initiative", "person": person, "text": "",
                 "reading": {"why": "", "look_for": [], "facts": []}, "recalled": [],
                 "seen": sorted({m.id for m in [*recalled, *wants]}), "context": [e["id"] for e in recent],
                 "decision": {"action": "reach_out", "romance": None, "want": topic.id if topic else None, "urge": round(mind.urge(person), 3),
                              "expression": round(min(.6, max(mind.emotions(person).values())), 3)},
                 "model": self.model.name, "core": CORE}
        event["reply"] = language.speak(self.model, self._state(mind, event, recalled, wants, turns, False))
        mind.live(event)
        self._write(event)
        self.mind = mind
        return event

    def let_reach(self, person, allowed):
        return self._record("setting", named(person), may_reach=bool(allowed))

    def _state(self, mind, event, recalled, wants, turns, left):
        person = event["person"]
        due = mind.emotions(person)
        strongest = sorted((e for e in due if due[e] > .08), key=lambda e: -due[e])[:4]
        relation = mind.relation(person)
        return {
            "message": event["text"], **_called(person), "recent": turns,
            "time": time.strftime("%Y-%m-%d %H:%M", time.localtime(event["time"])),
            "decision": {"action": event["decision"]["action"],
                         "expression": event["decision"]["expression"]},
            "feelings": [{"feeling": e, "strength": round(due[e], 2)} for e in strongest],
            "boundaries": [words for _, words, _ in relation.boundaries],
            "mood": round(mind.mood, 2), **self._sense(mind, person),
            "relation": {k: round(v, 2) for k, v in relation.values.items()},
            "romance": {"stage": relation.romance.stage, "heart": round(relation.romance.heart, 2),
                        "allowed": not relation.romance.minor, "taken": mind.taken(person),
                        "choice": language.LOVE.get("left" if left else event["decision"]["romance"], "")},
            "character": {k: round(v, 2) for k, v in mind.traits.items()},
            "understood_as": event["reading"]["why"],
            "memories": [{"text": m.text, "kind": "changed" if m.replaced_by else m.kind,
                          **({"about": m.about} if m.kind == "reflection" else {}),
                          "sure": round(m.confidence, 2),
                          "day": time.strftime("%Y-%m-%d", time.localtime(m.time))} for m in recalled],
            "wants": [m.text for m in wants],
            "bring_up": next((m.text for m in wants if m.id == event["decision"]["want"]), ""),
        }

    @staticmethod
    def _sense(mind, person):
        """What the learnt core makes of it, once it leads: what they really mean, and what that stirs."""
        now = mind.sense.get(person)
        if not mind.leads or not now:
            return {}
        return {"sense": {"them": {language.PHASE[p]: round(x, 2) for p, x in now["means"].items() if x >= .2},
                          "stirred": feelings_named(now["felt"], now["outlook"])}}

    def reflect(self, person, least=6):
        """Think back over what has not been thought about yet."""
        person = named(person)
        fresh = []
        for event in self.events(person):
            if event["kind"] == "reflection":
                fresh = []
            elif event["kind"] in ("message", "initiative"):
                fresh.append(event)
        fresh = fresh[-30:]
        if sum(e["kind"] == "message" for e in fresh) < least:
            return None
        held = [*self.mind.beliefs(person, 12), *self.mind.wants(person)]
        thoughts = language.reflect(self.model, {**_called(person), "thoughts": [
            {"id": m.id, "about": m.about, "text": m.text, "sure": round(m.confidence, 2)} for m in held],
            "turns": [
            {"id": e["id"], "them": e["text"], "lya": e["reply"], "understood_as": e["reading"]["why"],
             "action": e["decision"]["action"]} for e in fresh]})
        event = {"id": self._next_id(), "time": self.clock(),
                 "kind": "reflection", "person": person, "reading": {"thoughts": thoughts},
                 "context": [e["id"] for e in fresh], "recalled": [],
                 "seen": [m.id for m in held], "model": self.model.name,
                 "core": CORE}
        mind = copy.deepcopy(self.mind)
        mind.live(event)
        self._write(event)
        self.mind = mind
        return thoughts

    # ---- learning --------------------------------------------------------------

    def _record(self, kind, person, **body):
        event = {"id": self._next_id(), "time": self.clock(), "kind": kind, "person": person, **body}
        self._write(event)
        self.mind.live(event)
        return event

    def teach(self, person, number, action=None, feeling=None, strength=None):
        """Tell her what would have been better. It changes nothing until she is trained."""
        about = next((e for e in self.events(named(person), kind="message") if e["id"] == number), None)
        if about is None:
            raise ValueError("找不到這次對話")
        if action is not None:
            if action not in ACTIONS:
                raise ValueError("沒有這種回應方式")
            mind = self.relive(until=number - 1)
            mind.feel(about)
            if action not in mind.weigh(about):
                raise ValueError("她那時不能那樣回應：你想停或設了界線，或她沒有想提的事")
            return self._record("lesson", about["person"], about=number, action=action)
        if feeling not in HALF_LIFE or not isinstance(strength, (int, float)) or not 0 <= strength <= 1:
            raise ValueError("情緒強度要在 0 到 1 之間")
        return self._record("lesson", about["person"], about=number, feeling=feeling,
                            strength=float(strength))

    def train(self, part="lessons"):
        """Learn from lessons, or from how replies were taken. Only what proves better is used."""
        using = self.mind.trained.get(self.mind.versions.get(part))
        weights, report = TRAINERS[part](self.events(), self.mind.weights(part),
                                         using["learnt_from"] if using else ())
        if weights:
            learnt_from = report.pop("learnt_from")
            self._record("training", "", part=part, weights=weights, learnt_from=learnt_from,
                         before=self._lineage(part), report=report, core=CORE)
        return report

    def grow(self):
        """Train by herself on what has gathered. Yields what was taken up, as it happens."""
        events = self.events()
        for part, kind in (("lessons", "lesson"), ("reactions", "message")):
            last = next((e for e in reversed(events)
                         if e["kind"] == "training" and e.get("part", "lessons") == part), None)
            if last and last.get("undo"):
                continue  # someone did not like the result; wait until they ask
            since = max(last["id"] if last else 0, self.tried.get(part, 0))
            if sum(e["kind"] == kind and e["id"] > since for e in events) < ENOUGH[part]:
                continue
            self.tried[part] = events[-1]["id"]
            report = self.train(part)
            if report["passed"]:
                yield part, report

    def _lineage(self, part):
        """The version in use and the ones it replaced, newest first."""
        version = self.mind.versions.get(part)
        return [version, *self.mind.trained[version].get("before", ())] if version else []

    def untrain(self):
        """Go back to before the last training in use. Returns which part it was."""
        using = {version: part for part, version in self.mind.versions.items() if version}
        if not using:
            return None
        part = using[max(using)]
        self._record("training", "", part=part, undo=True, before=self._lineage(part)[1:], learnt_from=[])
        return part

    # ---- looking inside --------------------------------------------------------

    def why(self, number=None):
        """Everything behind one reply: the reading, what it changed and what was weighed."""
        events = self.events()
        mind = self._new_mind(events)
        found = None
        for event in events:
            if event["kind"] != "message" or (number and event["id"] != number):
                mind.live(event)
                continue
            mind.pass_time(event["time"])
            before = mind.emotions() if mind.time else dict.fromkeys(mind.emotions(), 0.0)
            before["longing"] = mind.emotions(event["person"])["longing"]  # missing others is not about them
            changed = mind.live(event)
            now = mind.emotions()
            now["longing"] = mind.emotions(event["person"])["longing"]
            found = {"event": event, "changed": changed, "before": before, "now": now,
                     "causes": {e: sorted(((f.event, mind.strength(f)) for f in mind.feelings
                                           if f.emotion == e), key=lambda c: -c[1])[:3]
                                for e in now if now[e] > .05},
                     "memories": [mind.memories[m] for m in event["recalled"] if m in mind.memories]}
            if number:
                break
        return found

    # ---- forgetting ------------------------------------------------------------

    def plan_forgetting(self, numbers):
        """What deleting these events takes with it: (deleted ids, changed events, lost memories).

        Everything LYA concluded or said while seeing a deleted event goes. Further down
        the conversation, so does whatever still shares its particular words. What people
        themselves said again stays. When in doubt this removes too much, not too little.
        """
        numbers = set(numbers)
        gone, touched, cleared, changed, lost = set(), set(), set(), [], []
        known, telltale = {}, {}  # word pairs, kept apart for each person
        for event in self.events():
            person, number = event["person"], event["id"]
            if event["kind"] == "lesson":
                if number in numbers or event["about"] in gone:
                    gone.add(number)
                continue
            if event["kind"] == "setting":
                if number in numbers:
                    gone.add(number)
                continue
            if event["kind"] == "training":  # weights remember what they were trained on
                if gone & set(event["learnt_from"]):
                    gone.add(number)
                continue
            mine, marks = known.setdefault(person, set()), telltale.setdefault(person, set())
            seen = event.get("seen", event.get("recalled", ()))
            around = set(event["context"])
            direct = bool(around & (gone | touched if event["kind"] == "reflection" else gone)
                          or any(m in cleared or int(m.split(".")[0]) in gone for m in seen))
            thoughts = [t["text"] for t in event["reading"].get("thoughts", ())]
            if (number in numbers or event["kind"] == "reflection"
                    and (direct or any(bigrams(t) & marks for t in thoughts))):
                gone.add(number)
                marks |= _wording(event) - mine - COMMON
                continue
            if event["kind"] in ("message", "initiative"):
                emptied = _scrub(event, direct, marks)
                if emptied is not None:
                    changed.append(event)
                    touched.add(number)
                    cleared |= {f"{number}.{i}" for i, _ in emptied}
                    lost += [text for _, text in emptied]
            mine |= _wording(event)
        return sorted(gone), changed, lost

    def forget(self, numbers):
        """Delete events for good, with their effects and what was said because of them."""
        gone, changed, _ = self.plan_forgetting(numbers)
        if not gone:
            return [], []
        reached = {p: r.reached for p, r in self.mind.relations.items() if r.reached is not None}
        self.db.execute("BEGIN IMMEDIATE")
        try:
            self.db.executemany("DELETE FROM events WHERE id=?", [(i,) for i in gone])
            self.db.executemany("UPDATE events SET body=? WHERE id=?",
                                [(_body(e), e["id"]) for e in changed])
            self.db.execute("COMMIT")
        except BaseException:
            self.db.execute("ROLLBACK")
            raise
        self.mind = self.relive()
        for person, when in reached.items():
            # Deleting what she wrote must not let her write again at once: keep only the time.
            now = self.mind.relations.get(person)
            if now and now.messages and (now.reached is None or now.reached < when):
                self._record("setting", person, may_reach=now.may_reach, reached=when)
        with contextlib.suppress(sqlite3.Error):  # only tidying: secure_delete has wiped the content
            self.db.execute("VACUUM")
        return gone, [e["id"] for e in changed]

    def forget_person(self, person):
        return self.forget(e["id"] for e in self.events(named(person)))


REMOVED = "（引用過已刪除的內容，已移除）"


def _body(event):
    return json.dumps({k: v for k, v in event.items() if k not in ("id", "time", "kind", "person")},
                      ensure_ascii=False)


def _wording(event):
    """Word pairs in what a person said and what was noted or concluded from it."""
    reading = event["reading"]
    texts = [event.get("text", ""), *(f["text"] for f in reading.get("facts", ())),
             *(t["text"] for t in reading.get("thoughts", ()))]
    return set().union(*(bigrams(part) for text in texts for part in text.split("對方")))


def _scrub(event, direct, marks):
    """Remove from a later event what came from a deleted one.

    Returns the (position, text) of emptied memories, or None if nothing changed.
    """
    before, reading = _body(event), event["reading"]
    own = bigrams(event["text"])
    marks = marks - own  # their own words in this message explain themselves
    if direct or bigrams(event["reply"]) & marks:
        event["reply"] = REMOVED
    if direct or bigrams(reading["why"]) & marks:
        reading["why"] = ""
    reading["look_for"] = [w for w in reading["look_for"] if not direct and not bigrams(w) & marks]
    emptied = []
    for i, fact in enumerate(reading["facts"]):
        # Emptied, not dropped: the position of a fact is part of its memory's id.
        words = bigrams(fact["text"].replace("對方", ""))
        if fact["text"] and (direct and (fact["kind"] == "guess" or not words & own) or words & marks):
            emptied.append((i, fact["text"]))
            fact["text"] = ""
    return emptied if _body(event) != before else None
