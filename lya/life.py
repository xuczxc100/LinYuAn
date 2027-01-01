"""LYA's life: one file of events, and the mind that follows from them."""

import copy
import fcntl
import json
import os
import sqlite3
import time
from pathlib import Path

from . import language
from .mind import CORE, Mind, bigrams

RECENT = 6  # earlier exchanges shown to the language model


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


class Lya:
    def __init__(self, folder=None, model=None, clock=time.time, writing=True):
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

    def events(self, person=None, last=None):
        where, args = ("WHERE person=?", [person]) if person is not None else ("", [])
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
        mind = Mind()
        for event in self.events():
            if until is not None and event["id"] > until:
                break
            mind.live(event)
        return mind

    # ---- living ----------------------------------------------------------------

    def hear(self, person, text):
        """Take in a message and answer it. If the language model fails, nothing happened."""
        person, text = named(person), language.clean(text)
        if not text:
            raise ValueError("需要說話的內容")
        now = self.clock()
        mind = copy.deepcopy(self.mind)
        mind.pass_time(now)
        recent = [e for e in self.events(person, 2 * RECENT) if e["kind"] == "message"][-RECENT:]
        turns = [{"them": e["text"], "lya": "" if e["reply"] == REMOVED else e["reply"]} for e in recent]
        known = mind.recall(person, text)
        reading = language.read(self.model, {
            "message": text, "recent": turns,
            "known": [{"id": m.id, "text": m.text, "kind": m.kind} for m in known if not m.replaced_by]})
        event = {"id": self._next_id(), "time": now, "kind": "message", "person": person,
                 "text": text, "reading": reading, "model": self.model.name, "core": CORE}
        recalled = mind.recall(person, " ".join([text, *reading["look_for"]]))
        event["recalled"] = [m.id for m in recalled]
        # Everything the language model saw, so that forgetting can find what came of it.
        event["seen"] = sorted({m.id for m in [*known, *recalled]})
        event["context"] = [e["id"] for e in recent]
        mind.feel(event)
        event["decision"] = mind.decide(event)
        event["reply"] = language.speak(self.model, self._state(mind, event, recalled, turns))
        mind.acted(event)
        self._write(event)
        self.mind = mind
        return event

    def _state(self, mind, event, recalled, turns):
        person = event["person"]
        due = mind.emotions(person)
        strongest = sorted((e for e in due if due[e] > .08), key=lambda e: -due[e])[:4]
        relation = mind.relation(person)
        return {
            "message": event["text"], "from": person, "recent": turns,
            "time": time.strftime("%Y-%m-%d %H:%M", time.localtime(event["time"])),
            "decision": {"action": event["decision"]["action"],
                         "expression": event["decision"]["expression"]},
            "feelings": [{"feeling": e, "strength": round(due[e], 2)} for e in strongest],
            "boundaries": [words for _, words in relation.boundaries],
            "mood": round(mind.mood, 2),
            "relation": {k: round(v, 2) for k, v in relation.values.items()},
            "character": {k: round(v, 2) for k, v in mind.traits.items()},
            "understood_as": event["reading"]["why"],
            "memories": [{"text": m.text, "kind": "changed" if m.replaced_by else m.kind,
                          "sure": round(m.confidence, 2),
                          "day": time.strftime("%Y-%m-%d", time.localtime(m.time))} for m in recalled],
        }

    def reflect(self, person, least=6):
        """Think back over what has not been thought about yet."""
        person = named(person)
        fresh = []
        for event in self.events(person):
            fresh = [] if event["kind"] == "reflection" else [*fresh, event]
        fresh = fresh[-30:]
        if len(fresh) < least:
            return None
        thoughts = language.reflect(self.model, {"person": person, "turns": [
            {"id": e["id"], "them": e["text"], "lya": e["reply"], "understood_as": e["reading"]["why"],
             "action": e["decision"]["action"]} for e in fresh]})
        event = {"id": self._next_id(), "time": self.clock(),
                 "kind": "reflection", "person": person, "reading": {"thoughts": thoughts},
                 "context": [e["id"] for e in fresh], "recalled": [], "seen": [], "model": self.model.name,
                 "core": CORE}
        mind = copy.deepcopy(self.mind)
        mind.live(event)
        self._write(event)
        self.mind = mind
        return thoughts

    # ---- looking inside --------------------------------------------------------

    def why(self, number=None):
        """Everything behind one reply: the reading, what it changed and what was weighed."""
        mind = Mind()
        found = None
        for event in self.events():
            if event["kind"] != "message" or (number and event["id"] != number):
                mind.live(event)
                continue
            mind.pass_time(event["time"])
            before = mind.emotions() if mind.time else dict.fromkeys(mind.emotions(), 0.0)
            changed = mind.live(event)
            now = mind.emotions()
            found = {"event": event, "changed": changed, "before": before, "now": now,
                     "causes": {e: sorted(((f.event, mind.strength(f)) for f in mind.feelings
                                           if f.emotion == e), key=lambda c: -c[1])[:3]
                                for e in now if now[e] > .05},
                     "memories": [mind.memories[m] for m in event["recalled"] if m in mind.memories]}
            if number:
                break
        return found

    # ---- forgetting ------------------------------------------------------------

    def forget(self, numbers):
        """Delete events for good, with their effects and what was said because of them.

        Anything LYA wrote while seeing a deleted event is removed. Further down the
        conversation, whatever still shares its particular wording is removed too.
        What people themselves said again later is theirs and stays.
        """
        numbers = set(numbers)
        events = self.events()
        doomed = [e for e in events if e["id"] in numbers]
        if not doomed:
            return [], []
        first = {}
        for e in doomed:
            first.setdefault(e["person"], e["id"])
        later = [e for e in events if e["id"] not in numbers and e["id"] > first.get(e["person"], e["id"])]
        after = {e["id"] for e in later}
        # Words known before, or that people typed in messages that stay, give nothing away.
        ordinary = set().union(*(
            bigrams(e.get("text", "")) if e["id"] in after else _wording(e)
            for e in events if e["id"] not in numbers))
        telling = {p: set().union(*(_wording(e) for e in doomed if e["person"] == p)) - ordinary
                   for p in first}
        gone, changed = set(numbers & {e["id"] for e in events}), []
        for event in later:
            direct = bool(gone & (set(event["context"]) | {int(m.split(".")[0]) for m in event["seen"]}))
            telltale = telling[event["person"]]
            if event["kind"] == "reflection":
                if direct or any(bigrams(t["text"]) & telltale for t in event["reading"]["thoughts"]):
                    gone.add(event["id"])
                continue
            if _scrub(event, direct, telltale):
                changed.append(event)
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
        self.db.execute("VACUUM")
        return sorted(gone), [e["id"] for e in changed]

    def forget_person(self, person):
        return self.forget(e["id"] for e in self.events(named(person)))


REMOVED = "（引用過已刪除的內容，已移除）"


def _body(event):
    return json.dumps({k: v for k, v in event.items() if k not in ("id", "time", "kind", "person")},
                      ensure_ascii=False)


def _wording(event):
    """Word pairs in everything one event holds."""
    reading = event["reading"]
    texts = [event.get("text", ""), event.get("reply", ""), reading.get("why", ""),
             *reading.get("look_for", ()), *(f["text"] for f in reading.get("facts", ())),
             *(t["text"] for t in reading.get("thoughts", ()))]
    return set().union(*(bigrams(part) for text in texts for part in text.split("對方")))


def _scrub(event, direct, telltale):
    """Remove from a later event what came, or may have come, from a deleted one."""
    before, reading = _body(event), event["reading"]
    if direct or bigrams(event["reply"]) & telltale:
        event["reply"] = REMOVED
    if direct or bigrams(reading["why"]) & telltale:
        reading["why"] = ""
    reading["look_for"] = [w for w in reading["look_for"] if not direct and not bigrams(w) & telltale]
    for fact in reading["facts"]:
        # Emptied, not dropped: the position of a fact is part of its memory's id.
        if (direct and fact["kind"] == "guess") or bigrams(fact["text"]) & telltale:
            fact["text"] = ""
    return _body(event) != before
