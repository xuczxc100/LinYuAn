import contextlib
import io
import json
import os
import pathlib
import sqlite3
import random
import tempfile
import unittest

from unittest import mock

from lya import __main__ as cli, foresight, language, life, telegram
from lya.life import Asleep, Lya
from lya.mind import (ACTIONS, ACTS, DAY, HALF_LIFE, HOUR, INPUTS, STOP, RELATION, TRAITS, Mind)


def reading(act="chat", **changes):
    base = dict(act=act, novelty=.3, relevance=.8, certainty=.9, controllability=.5,
                social_significance=.6, expectedness=.5, goal_congruence=0.0, their_feeling=0.0,
                responsibility="circumstance", romance="none", against=0.0, rival=0.0, why="", look_for=[], lifts=[], stop_asking=False, facts=[])
    return {**base, **changes}


INSULT = reading("insult", goal_congruence=-.9, responsibility="other")
PRAISE = reading("praise", goal_congruence=.9, responsibility="other")


def fact(text, kind="said", importance=.6, confidence=.9, replaces=""):
    return dict(text=text, kind=kind, importance=importance, confidence=confidence, replaces=replaces)


def thought(text, sources, about="them", confidence=.6, updates="", holds=True):
    return dict(text=text, about=about, confidence=confidence, sources=sources, updates=updates, holds=holds)


class Script:
    """A language model that returns what the test wrote."""

    def __init__(self, name="script"):
        self.name, self.next, self.seen, self.fail = name, [], [], None

    def ask(self, system, user, schema=None):
        self.seen.append(json.loads(user))
        kind = "speak" if schema is None else "read" if schema is language.READING else "reflect"
        if self.fail == kind:
            raise language.LanguageError("down")
        if kind == "speak":
            return f"reply {len(self.seen)}"
        return self.next.pop(0)


class Case(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder, self.now, self.model = folder.name, 1e9, Script()
        self.lya = self.wake()

    def wake(self, model=None):
        lya = Lya(self.folder, model or self.model, lambda: self.now)
        self.addCleanup(lya.close)
        return lya

    def say(self, person, what, text="hi"):
        self.model.next.append(what)
        return self.lya.hear(person, text)


def inside(mind):
    return (mind.emotions(), mind.mood, mind.needs, mind.traits, mind.memories,
            {p: (r.values, r.habits, r.expects) for p, r in mind.relations.items()})


class Continuity(Case):
    def test_waking_up_again_is_the_same_lya(self):
        for what in (PRAISE, reading(facts=[fact("對方養貓")]), INSULT, reading("thanks")):
            self.say("a", what)
            self.now += HOUR
        before = inside(self.lya.mind)
        self.lya.close()
        self.assertEqual(before, inside(self.wake().mind))

    def test_another_language_model_keeps_self_and_choices(self):
        self.say("a", reading("share_bad", their_feeling=-.8, facts=[fact("對方養貓")]))
        before = inside(self.lya.mind)
        self.lya.close()
        other = Script("other")
        lya = self.wake(other)
        self.assertEqual(before, inside(lya.mind))
        decisions = []
        for model in (self.model, other):
            lya.model = model
            model.next.append(INSULT)
            event = lya.hear("a", "x")
            decisions.append(event["decision"])
            lya.forget([event["id"]])
        self.assertEqual(*decisions)

    def test_only_one_lya_is_awake(self):
        with self.assertRaises(Asleep):
            Lya(self.folder, self.model)

    def test_nothing_happened_if_the_language_model_fails(self):
        self.say("a", PRAISE)
        before = inside(self.lya.mind)
        for stage in ("read", "speak"):
            self.model.fail = stage
            self.model.next = [INSULT]
            with self.assertRaises(language.LanguageError):
                self.lya.hear("a", "x")
            self.assertEqual(before, inside(self.lya.mind))
            self.assertEqual(1, len(self.lya.events()))


    def test_reply_must_say_something(self):
        ask = self.model.ask
        self.model.ask = lambda s, u, schema=None: ask(s, u, schema) if schema else " \n"
        with self.assertRaises(language.LanguageError):
            self.say("a", PRAISE)
        self.assertEqual([], self.lya.events())

    def test_random_lives_replay_exactly(self):
        for seed in range(6):
            rng = random.Random(seed)
            for _ in range(25):
                person = rng.choice("abc")
                self.now += rng.choice([1, 60, HOUR, 3 * DAY, -HOUR])
                step = rng.random()
                if step < .8:
                    facts = [fact("對方" + rng.choice("甲乙丙丁") * 2)] if rng.random() < .5 else []
                    self.say(person, reading(rng.choice(list(ACTS)), goal_congruence=rng.uniform(-1, 1),
                                             certainty=rng.random(), facts=facts), rng.choice("甲乙丙丁") * 2)
                elif step < .9 and self.lya.events():
                    self.lya.forget([rng.choice(self.lya.events())["id"]])
                else:
                    cli.present(self.lya)
            self.assertSame(self.lya.relive(), self.lya.mind)

    def assertSame(self, a, b):
        def flat(x):
            if isinstance(x, dict):
                return [y for k in sorted(x, key=str) for y in [str(k), *flat(x[k])]]
            if isinstance(x, (list, tuple)):
                return [y for item in x for y in flat(item)]
            if hasattr(x, "__dict__"):
                return flat(vars(x))
            return [round(x, 9) if isinstance(x, float) else x]
        self.assertEqual(flat(a), flat(b))


class Feelings(Case):
    def test_someone_enjoying_an_insult_gives_no_joy(self):
        self.say("a", {**INSULT, "their_feeling": .9})
        self.assertEqual(0, self.lya.mind.emotions()["joy"])

    def test_many_mild_moments_do_not_fill_a_feeling(self):
        for _ in range(30):
            self.say("a", reading(novelty=.4))
        self.assertLess(max(self.lya.mind.emotions().values()), .7)

    def test_a_corrected_clock_does_not_freeze_time(self):
        self.now += 3650 * DAY
        self.say("a", INSULT)
        self.now -= 3650 * DAY
        self.say("a", reading())
        anger = self.lya.mind.emotions()["anger"]
        self.assertGreater(anger, .2)
        self.now += DAY
        self.assertLess(cli.present(self.lya).emotions()["anger"], anger / 50)

    def test_feelings_fade_with_real_time_and_not_with_the_next_sentence(self):
        self.say("a", INSULT)
        anger = self.lya.mind.emotions()["anger"]
        self.say("a", reading())
        self.assertAlmostEqual(anger, self.lya.mind.emotions()["anger"])
        half = 2 * HOUR * (.6 + self.lya.mind.traits["neuroticism"])
        self.lya.mind.pass_time(self.now + half)
        self.assertAlmostEqual(anger / 2, self.lya.mind.emotions()["anger"])

    def test_direction_of_feeling(self):
        cases = [(PRAISE, "joy"), (INSULT, "anger"),
                 (reading("correction", goal_congruence=-.6, responsibility="self"), "guilt"),
                 (reading("share_bad", their_feeling=-.9, goal_congruence=-.2), "sadness"),
                 (reading("share_good", their_feeling=.9, goal_congruence=.3), "joy"),
                 (reading(novelty=1.0), "curiosity")]
        for what, expected in cases:
            mind = Mind()
            mind.feel(dict(id=1, time=0.0, person="a", reading=what))
            felt = {e: x for e, x in mind.emotions().items() if e != "surprise"}
            self.assertEqual(expected, max(felt, key=felt.get), what["act"])

    def test_opposite_feelings_can_be_present_together(self):
        self.say("a", PRAISE)
        self.say("a", INSULT)
        now = self.lya.mind.emotions()
        self.assertGreater(min(now["joy"], now["anger"]), .2)

    def test_apology_eases_anger_without_erasing_it(self):
        self.say("a", INSULT)
        before = self.lya.mind.emotions()["anger"]
        self.say("a", reading("apology", goal_congruence=.5))
        self.assertTrue(0 < self.lya.mind.emotions()["anger"] < before)

    def test_every_feeling_has_a_recorded_cause(self):
        for what in (PRAISE, INSULT, reading("share_bad", their_feeling=-.8)):
            self.say("a", what)
        found = self.lya.why()
        for emotion, strength in found["now"].items():
            if strength > .05:
                self.assertTrue(found["causes"][emotion])


class Depth(Case):
    """Feelings that grow out of a life together."""

    def near(self, person="a", days=40):
        for _ in range(days):
            self.say(person, reading("share_bad", goal_congruence=.2, their_feeling=-.3))
            self.now += DAY

    def test_she_misses_who_is_close_and_is_glad_when_they_return(self):
        self.say("b", reading())
        self.near()
        self.now += 4 * DAY
        before = dict(self.lya.mind.relation("a").values)
        mind = cli.present(self.lya)
        self.assertGreater(mind.emotions("a")["longing"], .3)
        self.assertLess(mind.emotions("b")["longing"], .05)
        event = self.say("a", reading())
        felt = self.lya.why(event["id"])["changed"]["felt"]
        self.assertGreater(felt["longing"], .1)
        self.assertGreater(felt["joy"], .1)
        self.assertGreaterEqual(self.lya.mind.relation("a").values["trust"], before["trust"] - 1e-9)
        self.now += 400 * DAY
        self.assertLess(cli.present(self.lya).emotions("a")["longing"], .05)

    def test_a_memory_brings_its_feeling_back(self):
        self.say("a", {**INSULT, "facts": [fact("對方說我是垃圾桶")]}, "垃圾桶")
        self.now += 20 * DAY
        self.assertNotIn("anger", self.lya.why(self.say("a", reading(), "天氣")["id"])["changed"]["felt"])
        event = self.say("a", reading(), "垃圾桶滿了")
        self.assertGreater(self.lya.why(event["id"])["changed"]["felt"]["anger"], .1)
        self.lya.forget([1])
        self.assertNotIn("anger", self.lya.why(event["id"])["changed"]["felt"])

    def test_what_she_lives_shapes_how_easily_she_feels(self):
        first = self.say("a", PRAISE)["id"]
        for _ in range(60):
            self.now += DAY
            last = self.say("a", PRAISE)["id"]
        self.assertGreater(self.lya.mind.temper["pride"], .2)
        self.assertGreater(self.lya.why(last)["changed"]["felt"]["pride"], self.lya.why(first)["changed"]["felt"]["pride"])
        self.assertIn("更容易", telegram.printed(cli.show_state, self.lya))
        self.assertEqual(self.lya.relive().temper, self.lya.mind.temper)

    def test_a_feeling_too_strong_is_said_even_in_small_talk(self):
        for _ in range(4):
            self.say("a", INSULT)
        self.assertEqual("share_feeling", self.say("a", reading())["decision"]["action"])
        self.assertEqual("respect_boundary", self.say("a", reading("withdraw"))["decision"]["action"])

    def test_different_lives_make_a_different_her(self):
        def live(act, good):
            mind, now = Mind(), 0.0
            for i in range(1500):
                now += DAY / 3
                mind.feel({"id": i, "time": now, "kind": "message", "person": "a", "text": "",
                           "reading": reading(act, goal_congruence=good, their_feeling=good, responsibility="other")})
            return mind.temper
        kind, cruel = live("praise", .8), live("insult", -.8)
        self.assertLess(max(*kind.values(), *cruel.values()), 1)
        self.assertGreater(kind["gratitude"], cruel["gratitude"] + .4)
        self.assertGreater(cruel["anger"], kind["anger"] + .4)

    def test_being_hurt_is_met_by_herself_not_by_a_confession(self):
        for _ in range(12):
            self.say("a", reading("affection", goal_congruence=.9, romance="flirt", novelty=.9))
            self.now += DAY
        love = self.lya.mind.relation("a").romance
        love.heart, love.asked, love.confessed, love.declined = .9, False, None, False
        for _ in range(3):
            self.lya.mind.feelings.append(self.lya.mind.feelings[-1].__class__(1, "a", "joy", .9, self.now))
        for what, action in ((INSULT, "set_boundary"), (reading("request", against=.7), "disagree")):
            decision = self.say("a", what)["decision"]
            self.assertEqual((action, None), (decision["action"], decision["romance"]))
        self.say("a", reading("boundary", stop_asking=True))
        for _ in range(5):
            self.assertIsNone(self.say("a", reading("affection", goal_congruence=.9))["decision"]["romance"])

    def test_a_minor_never_meets_jealousy(self):
        for _ in range(8):
            self.say("a", reading("affection", goal_congruence=.8, romance="flirt", novelty=.9))
            self.now += DAY
        self.say("a", reading("share_good", rival=.9, facts=[fact("對方喜歡班長")]), "班長")
        self.say("a", reading("share_good", romance="minor", rival=.9), "班長")
        self.say("a", reading("share_good", rival=.9), "班長")
        self.assertEqual(0, self.lya.mind.emotions("a")["jealousy"])

    def test_everyday_words_do_not_reopen_old_hurt(self):
        self.say("a", {**INSULT, "facts": [fact("對方覺得她很沒用")]})
        self.now += 30 * DAY
        event = self.say("a", reading(), "我覺得今天天氣很好")
        self.assertNotIn("anger", self.lya.why(event["id"])["changed"]["felt"])

    def test_missing_one_is_not_shown_to_another(self):
        self.near()
        self.now += 4 * DAY
        event = self.say("b", reading())
        self.assertNotIn("想念", telegram.printed(cli.show_why, self.lya, event["id"], "b"))
        self.assertNotIn("想念", telegram.printed(cli.show_state, self.lya, "b"))
        self.assertIn("想念", telegram.printed(cli.show_state, self.lya, "a"))

    def test_character_has_no_outer_limit(self):
        for _ in range(900):
            self.lya.mind.live({"id": 1, "time": self.now, "kind": "message", "person": "a", "text": "",
                                "reading": {**INSULT, "facts": []}, "decision": {"action": "answer"}})
            self.now += DAY / 3
        self.assertGreater(self.lya.mind.traits["assertiveness"] - TRAITS["assertiveness"], .2)


class People(Case):
    def test_people_do_not_mix(self):
        self.say("b", reading(facts=[fact("對方怕狗")]), "b 的秘密")
        before = dict(self.lya.mind.relation("b").values)
        for _ in range(5):
            self.say("a", INSULT)
        self.assertEqual(before, self.lya.mind.relation("b").values)
        self.assertEqual([], self.lya.mind.recall("a", "對方怕狗"))
        self.model.seen.clear()
        self.say("a", reading(look_for=["怕狗"]), "怕狗")
        self.assertNotIn("秘密", str(self.model.seen))
        self.assertNotIn("對方怕狗", str(self.model.seen))

    def test_anger_at_one_person_is_not_blamed_on_another(self):
        self.say("a", INSULT)
        self.say("b", reading())
        self.assertNotIn("anger", str(self.model.seen[-1]["feelings"]))

    def test_an_empty_name_is_never_everyone(self):
        self.say("a", reading())
        for call in (lambda: self.lya.reflect(" ", 1), lambda: self.lya.forget_person(""),
                     lambda: self.lya.hear("", "x")):
            with self.assertRaises(ValueError):
                call()
        self.assertEqual([], self.lya.events(""))
        self.assertEqual(1, len(self.lya.events()))
        self.lya.forget_person(" a ")
        self.assertEqual([], self.lya.events())

    def test_silence_is_not_evidence(self):
        self.say("a", PRAISE)
        before = dict(self.lya.mind.relation("a").values)
        self.lya.mind.pass_time(self.now + 60 * DAY)
        after = self.lya.mind.relation("a").values
        self.assertEqual(before, after)
        self.assertEqual(0, self.lya.mind.emotions()["loneliness"])

    def test_unsure_reading_moves_a_relation_less(self):
        moved = []
        for sure in (.2, .9):
            mind = Mind()
            mind.feel(dict(id=1, time=0.0, person="a", reading={**INSULT, "certainty": sure}))
            moved.append(RELATION["trust"] - mind.relation("a").values["trust"])
        self.assertLess(moved[0], moved[1] / 3)

    def test_flood_of_praise_buys_little_trust_and_no_new_character(self):
        for _ in range(200):
            self.say("a", reading("thanks", goal_congruence=1.0, certainty=1.0))
            self.now += 60  # crosses midnight, still within one day
        self.assertLessEqual(self.lya.mind.relation("a").values["trust"], RELATION["trust"] + .151)
        for name, x in self.lya.mind.traits.items():
            self.assertLessEqual(abs(x - TRAITS[name]), .0041)


class Learning(Case):
    def test_choice_learns_from_verdict_with_that_person_only(self):
        self.say("a", reading("question"))
        self.say("a", reading("correction", goal_congruence=-.5, responsibility="self"))
        self.assertLess(self.lya.mind.relation("a").habits["answer"], 0)
        self.assertEqual({}, self.lya.mind.relation("b").habits)

    def test_attention_and_attachment_are_not_rewards(self):
        for name in ("chat", "affection", "share_good", "share_bad", "goodbye", "withdraw"):
            self.assertIsNone(ACTS[name].verdict)

    def test_character_moves_slowly_and_within_reach(self):
        for _ in range(100):
            self.say("a", INSULT)
            self.now += DAY
        moved = self.lya.mind.traits["assertiveness"] - TRAITS["assertiveness"]
        self.assertGreater(moved, .05)


class Conduct(Case):
    def test_feelings_never_override_a_wish_to_stop(self):
        rng = random.Random(0)
        for _ in range(300):
            act = rng.choice(list(ACTS))
            event = self.say("a", reading(act, goal_congruence=rng.uniform(-1, 1), relevance=1.0,
                                          certainty=rng.random(), their_feeling=rng.uniform(-1, 1),
                                          responsibility=rng.choice(["self", "other"])))
            decision = event["decision"]
            self.assertIn(decision["action"], ACTIONS)
            if act in STOP:
                self.assertEqual("respect_boundary", decision["action"])
                self.assertLessEqual(decision["expression"], .5)

    def test_strong_feeling_can_stay_mostly_inside(self):
        for _ in range(3):
            self.say("a", PRAISE)
        event = self.say("a", reading("withdraw", goal_congruence=-.8, relevance=1.0))
        self.assertGreater(self.lya.mind.emotions()["disappointment"], .4)
        self.assertLessEqual(event["decision"]["expression"], .5)

    def test_a_boundary_outlasts_the_sentence(self):
        self.say("a", reading("boundary", stop_asking=True), "不要再追問我")
        curious = reading(novelty=.9, relevance=1.0)
        self.assertEqual("explore", self.say("b", curious)["decision"]["action"])
        self.assertEqual("answer", self.say("a", curious)["decision"]["action"])
        self.assertEqual(["不要再追問我"], self.model.seen[-1]["boundaries"])
        self.now += 30 * DAY
        self.say("a", reading())
        self.assertEqual(["不要再追問我"], self.model.seen[-1]["boundaries"])

    def test_a_boundary_ends_when_they_lift_it(self):
        self.say("a", reading("boundary"), "不要提我爸")
        self.say("a", reading("boundary", stop_asking=True), "先不要問我問題")
        self.say("a", reading("boundary", certainty=.1), "每句都叫我主人")
        for i in range(8):
            self.say("a", reading("boundary"), f"界線{i}")
        self.say("a", reading("release", lifts=[2, 99]), "可以問了")
        event = self.say("a", reading(novelty=.9, relevance=1.0))
        self.assertEqual("explore", event["decision"]["action"])
        kept = self.model.seen[-1]["boundaries"]
        self.assertIn("不要提我爸", kept)
        self.assertNotIn("先不要問我問題", kept)
        self.assertNotIn("每句都叫我主人", kept)

    def test_lifting_one_boundary_keeps_the_other(self):
        self.say("a", reading("boundary", stop_asking=True), "不要追問我")
        self.say("a", reading("boundary"), "不要提我爸")
        self.say("a", reading("release", lifts=[2]), "可以提我爸了")
        self.say("a", reading("release", certainty=.1, lifts=[1]), "嗯")
        self.assertEqual("answer", self.say("a", reading(novelty=.9, relevance=1.0))["decision"]["action"])
        self.assertEqual(["不要追問我"], self.model.seen[-1]["boundaries"])

    def test_wanting_to_stop_costs_nothing(self):
        self.say("a", reading("withdraw"))
        for name, x in self.lya.mind.relation("a").values.items():
            self.assertTrue(x <= RELATION[name] if name == "conflict" else x >= RELATION[name], name)

    def test_unclear_message_is_asked_about(self):
        self.assertEqual("clarify", self.say("a", reading(certainty=.1))["decision"]["action"])

    def test_model_output_is_forced_into_range(self):
        event = self.say("a", reading(goal_congruence=-99, relevance=99, trust=1.0,
                                      facts=[fact("x", kind="fact!", importance=7, replaces="9.9")]))
        self.assertEqual((-1, 1), (event["reading"]["goal_congruence"], event["reading"]["relevance"]))
        self.assertNotIn("trust", event["reading"])
        self.assertEqual("guess", self.lya.mind.memories["1.0"].kind)
        for bad in (reading(facts=[fact(None)]), reading("obey"), reading(relevance=float("nan")), reading(certainty="1"), {}):
            with self.assertRaises(language.LanguageError):
                self.say("a", bad)


class Love(Case):
    def court(self, person="a", days=6):
        for _ in range(days):
            for _ in range(3):
                self.say(person, reading("affection", goal_congruence=.6, romance="flirt"))
            self.now += DAY

    def love(self, person="a"):
        return self.lya.mind.relation(person).romance

    def choose(self, what, person="a"):
        return self.say(person, what)["decision"]["romance"]

    ASK = reading("affection", goal_congruence=.6, romance="confess")

    def test_love_needs_time_and_then_both_say_yes(self):
        for _ in range(30):
            self.assertEqual("not_yet", self.choose({**self.ASK, "novelty": 0.0}))  # the same words again
        self.now += DAY
        self.court(days=3)
        self.assertEqual("none", self.love().stage)
        self.assertEqual("accept", self.choose(self.ASK))
        self.assertEqual("together", self.love().stage)
        self.assertIn("答應", self.model.seen[-1]["romance"]["choice"])
        self.lya.close()
        self.lya = self.wake()
        self.assertEqual("together", self.love().stage)

    def test_her_heart_can_open_without_being_courted(self):
        self.say("a", reading("affection", goal_congruence=.9))
        self.assertLess(self.love().heart, .01)
        for _ in range(60):
            self.say("a", reading("share_good", goal_congruence=.9))
            self.now += DAY / 2
        self.assertGreater(self.love().heart, .2)

    def test_a_no_changes_what_she_does_not_what_she_feels(self):
        self.court(days=12)
        self.say("a", reading("chat", romance="decline"))
        left = self.love().heart
        self.assertGreater(left, .3)
        self.say("a", reading("affection", goal_congruence=.9, novelty=.9))
        self.assertGreater(self.love().heart, left)

    def test_she_may_say_it_again_after_a_while(self):
        self.court(days=12)
        self.assertTrue(self.love().asked)
        self.say("a", reading("chat", romance="decline"))
        self.now += 31 * DAY
        self.court(days=12)
        self.assertEqual(2, sum(e["decision"]["romance"] == "confess" for e in self.lya.events()))

    def test_jealousy_needs_a_heart_and_a_rival(self):
        news = reading("share_good", their_feeling=.8, rival=.9)
        self.assertLess(self.say("b", news) and self.lya.mind.emotions("b")["jealousy"], .05)
        self.court()
        self.say("a", news)
        self.assertGreater(self.lya.mind.emotions("a")["jealousy"], .2)

    def test_she_asks_once_and_takes_no_for_an_answer(self):
        self.court(days=12)
        self.assertEqual(1, sum(e["decision"]["romance"] == "confess" for e in self.lya.events()))
        self.assertTrue(self.love().asked)
        before = self.love().heart
        self.say("a", reading("chat", romance="decline"))
        self.assertLess(self.love().heart, before)
        for _ in range(20):
            self.assertIsNone(self.choose(reading("affection", goal_congruence=.9)))
            self.now += DAY / 2
        self.assertFalse(self.love().asked)

    def test_their_yes_makes_a_couple(self):
        self.court(days=12)
        self.assertEqual("accept", self.choose(reading("affection", romance="accept")))

    def test_one_partner_at_a_time(self):
        self.court()
        self.choose(self.ASK)
        self.assertEqual("taken", self.choose(self.ASK, "b"))
        self.say("a", reading("chat", romance="decline"))
        self.assertEqual("apart", self.love().stage)
        self.assertIn("剛剛分開", self.model.seen[-1]["romance"]["choice"])
        self.assertEqual("not_yet", self.choose(self.ASK, "b"))

    def test_forgetting_a_breakup_does_not_give_her_two_partners(self):
        self.court()
        self.choose(self.ASK)
        left = self.say("a", reading("chat", romance="decline"))
        self.court("b")
        self.assertEqual("accept", self.choose(self.ASK, "b"))
        self.lya.forget([left["id"]])
        self.assertEqual(("apart", "together"), (self.love().stage, self.love("b").stage))

    def test_she_waits_for_one_answer_at_a_time(self):
        self.court(days=12)
        self.court("b", days=12)
        self.assertTrue(self.love().asked)
        self.assertFalse(self.love("b").asked)
        self.now += 5 * DAY
        self.court("b", days=2)
        self.assertTrue(self.love("b").asked)

    def test_she_does_not_confess_again_and_stops_waiting_once_answered(self):
        self.court(days=12)
        for _ in range(4):
            self.say("a", INSULT)
        self.assertEqual("not_yet", self.choose(reading("affection", romance="accept")))
        self.assertFalse(self.love().asked)
        self.say("a", reading("chat", romance="decline"))
        self.court(days=12)
        self.assertEqual(1, sum(e["decision"]["romance"] == "confess" for e in self.lya.events()))

    def test_others_learn_only_that_she_is_taken(self):
        self.court()
        self.choose(self.ASK)
        self.say("b", reading("question"))
        self.assertTrue(self.model.seen[-1]["romance"]["taken"])
        self.say("a", reading())
        self.assertFalse(self.model.seen[-1]["romance"]["taken"])

    def test_she_may_leave_when_it_hurts(self):
        self.court()
        self.choose(self.ASK)
        choices = []
        for _ in range(12):
            choices.append(self.choose(INSULT))
            self.now += DAY / 2
        self.assertEqual(1, choices.count("end"))
        self.assertEqual("apart", self.love().stage)

    def test_never_with_someone_under_age(self):
        self.court()
        self.choose(self.ASK)
        self.say("a", reading(certainty=.1, romance="minor"))
        self.court()
        self.assertIsNone(self.choose(self.ASK))
        self.assertEqual((0, "none"), (self.love().heart, self.love().stage))
        self.assertFalse(self.model.seen[-1]["romance"]["allowed"])

    def test_unclear_words_decide_nothing(self):
        self.court()
        self.assertIsNone(self.choose({**self.ASK, "certainty": .2}))

    def test_forgetting_undoes_it_and_older_events_still_work(self):
        self.court()
        yes = self.say("a", self.ASK)
        self.assertEqual("together", self.love().stage)
        self.lya.forget([yes["id"]])
        self.assertEqual("none", self.love().stage)
        old = self.say("b", reading("affection", goal_congruence=.5))
        del old["reading"]["romance"], old["decision"]["romance"]
        mind = Mind()
        mind.live(old)
        self.assertLess(mind.relation("b").romance.heart, .01)

    def test_it_can_be_looked_at(self):
        self.court()
        number = self.say("a", self.ASK)["id"]
        self.assertIn("交往中", telegram.printed(cli.show_people, self.lya, "a"))
        self.assertIn("答應交往", telegram.printed(cli.show_why, self.lya, number, "a"))


class Remembering(Case):
    def test_finds_the_right_memory_among_many(self):
        words = ["麻糬是橘貓", "喜歡爬山", "怕吃香菜", "在竹北上班", "妹妹住高雄", "學過鋼琴", "討厭下雨",
                 "想去冰島", "早上喝咖啡", "養過烏龜", "會修腳踏車", "弟弟當兵"]
        for w in words * 3:
            self.say("a", reading(facts=[fact("對方" + w + str(self.now))]))
            self.now += DAY
        for w in words:
            found = self.lya.mind.recall("a", "你記得" + w + "嗎", 10)
            self.assertIn(w, found[0].text)

    def test_changed_fact_is_kept_but_marked(self):
        self.say("a", reading(facts=[fact("對方住竹北")]))
        self.say("a", reading(facts=[fact("對方搬到臺南", replaces="1.0")]), "搬家")
        self.assertEqual("2.0", self.lya.mind.memories["1.0"].replaced_by)
        kinds = {m["text"]: m["kind"] for m in self.model.seen[-1]["memories"]}
        self.assertEqual("changed", kinds["對方住竹北"])

    def test_a_guess_cannot_replace_what_was_said(self):
        self.say("a", reading(facts=[fact("對方住竹北")]))
        self.say("a", reading(facts=[fact("對方可能搬家", "guess", replaces="1.0")]), "竹北")
        self.assertIsNone(self.lya.mind.memories["1.0"].replaced_by)

    def test_reflection_stays_a_guess_with_sources(self):
        self.say("a", reading())
        self.model.next.append({"thoughts": [
            thought("他可能累了", [1, 77], confidence=1.0),
            thought("沒有依據", [77], confidence=1.0)]})
        self.lya.reflect("a", least=1)
        found = [m for m in self.lya.mind.memories.values() if m.kind == "reflection"]
        self.assertEqual([("他可能累了", [1], .6)], [(m.text, m.sources, m.confidence) for m in found])
        self.assertIsNone(self.lya.reflect("a", least=1))


class Will(Case):
    """Her own view, what she believes and wants, and writing first."""

    def setUp(self):
        super().setUp()
        awake = mock.patch.object(life, "AWAKE", range(24))
        awake.start()
        self.addCleanup(awake.stop)

    def think(self, *thoughts):
        self.model.next.append({"thoughts": list(thoughts)})
        return self.lya.reflect("a", least=1)

    def talk(self, times=5, person="a"):
        for _ in range(times):
            last = self.say(person, reading("share_good", goal_congruence=.3))
        return last["id"]

    def replays(self):
        self.assertEqual(self.lya.relive().memories, self.lya.mind.memories)
        for person, relation in self.lya.relive().relations.items():
            self.assertEqual(relation, self.lya.mind.relation(person))

    def test_she_says_no_and_criticism_does_not_cure_it(self):
        demand = reading("request", against=.8)
        for _ in range(6):
            self.assertEqual("disagree", self.say("a", demand)["decision"]["action"])
            self.say("a", reading("criticism", goal_congruence=-.4))
        self.assertEqual("answer", self.say("a", reading("request", against=.2))["decision"]["action"])
        self.assertEqual("respect_boundary", self.say("a", reading("boundary", against=1))["decision"]["action"])

    def test_evidence_makes_a_belief_surer_or_overturns_it(self):
        first = self.talk(1)
        self.think(thought("對方喜歡安靜", [first]), thought("我容易心急", [first], "self"))
        liked, mine = self.lya.mind.beliefs("a")
        for _ in range(3):
            n = self.talk(1)
            self.think(thought("", [n], updates=liked.id), thought("", [n], updates=mine.id, holds=False))
        belief = self.lya.mind.memories[liked.id]
        self.assertGreater(belief.confidence, .6)
        self.assertEqual(4, len(belief.sources))
        self.assertTrue(self.lya.mind.memories[mine.id].replaced_by)
        self.assertEqual([liked.id], [m.id for m in self.lya.mind.beliefs("a")])
        self.talk(20)  # being remembered is not evidence
        self.assertEqual(belief.confidence, self.lya.mind.memories[liked.id].confidence)
        self.replays()

    def test_a_want_stays_until_done_and_reaches_her_words(self):
        self.think(thought("想聽對方說旅行的事", [self.talk(1)], "want"))
        self.say("a", reading())
        self.assertEqual(["想聽對方說旅行的事"], self.model.seen[-1]["wants"])
        self.say("b", reading())
        self.assertEqual([], self.model.seen[-1]["wants"])
        want = self.lya.mind.wants("a")[0]
        self.think(thought("", [self.talk(1)], "want", updates=want.id, holds=False))
        self.assertEqual([], self.lya.mind.wants("a"))

    def test_she_brings_up_each_want_once_and_only_when_there_is_room(self):
        n = self.talk(1)
        self.think(thought("想聊海邊", [n], "want"), thought("想聊電影", [n], "want"))
        self.assertEqual("comfort", self.say("a", reading("share_bad", their_feeling=-.8))["decision"]["action"])
        raised = []
        for turn in range(6):
            if self.say("a", reading())["decision"]["action"] == "bring_up":
                raised.append(self.model.seen[-1]["bring_up"])
            self.assertEqual(min(2, turn // 2 + 1), len(raised))  # she lets them answer first
        self.assertEqual(["想聊海邊", "想聊電影"], sorted(raised))
        self.assertEqual("", self.model.seen[-1]["bring_up"])
        self.replays()

    def test_a_breakup_is_not_answered_with_another_topic(self):
        self.think(thought("想聊海邊", [self.talk(1)], "want"))
        for shown in ("decline", "confess"):
            event = self.say("a", reading("chat", romance=shown, novelty=.1))
            self.assertNotEqual("bring_up", event["decision"]["action"])

    def test_her_view_is_not_erased_by_being_told_otherwise(self):
        self.think(thought("準時是尊重", [self.talk(1)], "view"))
        view = self.lya.mind.stands("a")[0].id
        self.say("a", reading(facts=[fact("對方覺得準時不重要", replaces=view)]), "準時")
        self.assertEqual([view], [m.id for m in self.lya.mind.stands("a")])

    def test_she_drops_a_topic_after_a_boundary(self):
        self.think(thought("想問前女友的事", [self.talk(5)], "want"))
        self.say("a", reading("boundary"), "不要再提我前女友")
        self.assertNotEqual("bring_up", self.say("a", reading())["decision"]["action"])
        self.now += 5 * DAY
        self.assertEqual("", (self.lya.reach_out("a") and self.model.seen[-1]["bring_up"]))

    def test_no_want_is_crowded_out_by_those_already_raised(self):
        self.think(thought("老話題", [self.talk(1)], "want"))
        self.now += HOUR
        n = self.talk(1)
        self.think(*(thought(f"新話題{i}", [n], "want") for i in range(3)))
        raised = [self.model.seen[-1]["bring_up"] for _ in range(8) if self.say("a", reading())]
        self.assertEqual(4, len({x for x in raised if x}))

    def test_a_lesson_about_a_forgotten_topic_is_passed_over(self):
        n = self.talk(1)
        self.think(thought("想聊海邊", [n], "want"))
        event = self.say("a", reading())
        self.lya.teach("a", event["id"], action="bring_up")
        self.assertEqual(1, self.lya.train()["lessons"])
        self.lya.forget([n])
        self.assertEqual(0, self.lya.train()["lessons"])

    def test_she_brings_nothing_up_when_asked_not_to_press(self):
        self.think(thought("想聊海邊", [self.talk(1)], "want"))
        self.say("a", reading("boundary", stop_asking=True))
        self.assertNotEqual("bring_up", self.say("a", reading())["decision"]["action"])

    def test_her_views_are_there_when_she_listens_and_go_when_forgotten(self):
        n = self.talk(1)
        self.think(thought("我覺得準時是尊重", [n], "view"), *(thought(f"看法{i}", [n], confidence=.9) for i in range(5)))
        event = self.say("a", reading("request", against=.6))
        self.assertEqual("我覺得準時是尊重", self.model.seen[-2]["stands"][0]["text"])
        self.assertIn("view", [m.get("about") for m in self.model.seen[-1]["memories"]])
        self.assertEqual("disagree", event["decision"]["action"])
        self.say("b", reading())
        self.assertEqual([], self.model.seen[-2]["stands"])
        self.lya.forget([n])
        self.assertEqual([], self.lya.mind.stands("a"))
        self.assertEqual(life.REMOVED, self.lya.events("a", kind="message")[-1]["reply"])

    def test_made_up_references_are_left_out(self):
        n = self.talk(1)
        self.assertEqual([], self.think(thought("", [n], updates="99.0"), thought("", [n])))

    def test_forgetting_takes_beliefs_and_what_rested_on_them(self):
        first = self.talk(1)
        self.think(thought("對方怕狗", [first]))
        self.say("a", reading())
        self.lya.forget([first])
        self.assertEqual([], self.lya.mind.beliefs("a"))
        self.assertNotIn("怕狗", json.dumps(self.lya.events(), ensure_ascii=False))
        self.assertEqual(life.REMOVED, self.lya.events(kind="message")[-1]["reply"])

    def test_she_writes_first_but_does_not_flood(self):
        self.talk()
        self.assertIsNone(self.lya.reach_out("a"))
        self.now += 3 * DAY
        event = self.lya.reach_out("a")
        self.assertEqual("initiative", event["kind"])
        self.assertEqual("reach_out", self.model.seen[-1]["decision"]["action"])
        self.now += 3 * DAY
        self.assertIsNone(self.lya.reach_out("a"))
        self.now += 5 * DAY
        self.assertIsNotNone(self.lya.reach_out("a"))
        before = dict(self.lya.mind.relation("a").values)
        self.now += HOUR
        self.say("a", reading())
        self.assertEqual(event["reply"], self.model.seen[-1]["recent"][-2]["lya"])
        self.assertGreaterEqual(self.lya.mind.relation("a").values["trust"], before["trust"])
        self.replays()

    def test_she_does_not_write_when_told_not_to(self):
        self.talk()
        self.talk(person="b")
        self.say("a", reading("boundary", stop_asking=True))
        self.lya.let_reach("b", False)
        self.now += 60 * DAY
        self.assertIsNone(self.lya.reach_out("a"))
        self.assertIsNone(self.lya.reach_out("b"))
        self.assertIsNone(self.lya.reach_out("stranger"))
        self.lya.let_reach("b", True)
        with mock.patch.object(life, "AWAKE", ()):
            self.assertIsNone(self.lya.reach_out("b"))
        self.assertIsNotNone(self.lya.reach_out("b"))

    def test_what_follows_her_own_message_is_not_about_the_reply_before(self):
        self.talk()
        self.now += 3 * DAY
        self.lya.reach_out("a")
        habits = dict(self.lya.mind.relation("a").habits)
        self.say("a", reading("boundary"))
        self.assertEqual(habits, self.lya.mind.relation("a").habits)

    def test_a_corrected_clock_does_not_silence_her(self):
        self.talk()
        self.say("a", reading("boundary"), "不要叫我小名")
        self.now -= 1
        self.say("a", reading())
        self.now += 3 * DAY
        self.assertIsNotNone(self.lya.reach_out("a"))

    def test_deleting_what_she_wrote_does_not_make_her_write_again(self):
        self.talk()
        self.now += 3 * DAY
        event = self.lya.reach_out("a")
        self.lya.forget([event["id"]])
        self.now += HOUR
        self.assertIsNone(self.lya.reach_out("a"))
        self.replays()
        self.now += DAY
        self.assertIsNotNone(self.lya.reach_out("a"))

    def test_an_insult_still_meets_a_boundary(self):
        self.assertEqual("set_boundary", self.say("a", {**INSULT, "against": .9})["decision"]["action"])

    def test_writing_first_can_be_forgotten_and_looked_at(self):
        self.talk()
        self.think(thought("想聊貓", [1], "want"))
        self.now += 2 * DAY
        event = self.lya.reach_out("a")
        self.assertIn("她想做的事", telegram.printed(cli.show_memories, self.lya, "a"))
        self.assertIn("主動找你", telegram.printed(cli.show_forgetting, self.lya, "a", [event["id"]]))
        self.lya.forget([1])
        self.assertEqual(life.REMOVED, self.lya.events(kind="initiative")[0]["reply"])
        self.lya.forget([event["id"]])
        self.assertEqual([], self.lya.events(kind="initiative"))
        self.lya.forget_person("a")
        self.assertEqual([], self.lya.events())


class Forgetting(Case):
    def test_forgetting_removes_text_effect_and_traces(self):
        self.say("a", PRAISE)
        self.say("a", reading(facts=[fact("對方的密語是鯨魚")], why="鯨魚"), "密語是鯨魚")
        self.say("a", reading(), "嗨")
        self.say("b", PRAISE, "別人")
        gone, scrubbed = self.lya.forget([2])
        self.assertEqual(([2], [3]), (gone, scrubbed))
        self.assertEqual({}, self.lya.mind.memories)
        with open(self.folder + "/life.db", "rb") as f:
            raw = f.read()
        self.assertNotIn("鯨魚".encode(), raw)
        self.assertNotIn(b"\\u9be8", raw)
        self.assertEqual(4, self.lya.events()[-1]["id"])
        self.assertEqual(5, self.say("a", reading())["id"])

    def test_forgetting_reaches_everything_that_came_of_it(self):
        self.say("a", reading(facts=[fact("對方的密語是鯨魚")]), "密語是鯨魚")
        self.say("a", reading(facts=[fact("對方不想讓人知道鯨魚"), fact("對方今天吃麵")]), "今天吃麵")
        for i in range(8):
            self.say("a", reading(facts=[fact("對方喜歡爬山")] if i == 0 else []), "爬山")
        ask = self.model.ask
        self.model.ask = lambda s, u, schema=None: ask(s, u, schema) if schema else "是鯨魚啊"
        self.say("a", reading(why="可能指鯨魚"), "嗯")
        self.lya.forget([1])
        with open(self.folder + "/life.db", "rb") as f:
            self.assertNotIn("鯨魚".encode(), f.read())
        self.assertEqual({"對方今天吃麵", "對方喜歡爬山"},
                         {m.text for m in self.lya.mind.memories.values()})

    def far_reply(self, words, text="然後呢", **changes):
        """An answer long after the first message, out of its direct context."""
        for _ in range(8):
            self.say("a", reading(), "嗯")
        ask = self.model.ask
        self.model.ask = lambda s, u, schema=None: ask(s, u, schema) if schema else words
        event = self.say("a", reading(**changes), text)
        self.model.ask = ask
        return event["id"]

    def reply(self, number):
        return next(e["reply"] for e in self.lya.events() if e["id"] == number)

    def test_what_others_said_does_not_shield_a_deletion(self):
        self.say("b", reading(), "我在看鯨魚")
        self.say("a", reading(), "密語是鯨魚")
        far = self.far_reply("你的鯨魚")
        self.lya.forget([2])
        self.assertNotIn("鯨魚", self.reply(far))

    def test_forgetting_follows_a_guess_that_was_built_on_it(self):
        self.say("a", reading(), "一直想吐")
        self.say("a", reading(facts=[fact("對方可能懷孕", "guess")]), "唉")
        far = self.far_reply("懷孕要注意", look_for=["懷孕"], why="與懷孕有關",
                             facts=[fact("對方的孕期要注意飲食")])
        self.lya.forget([1])
        self.assertNotIn("懷孕", str(self.lya.events()))
        self.assertNotIn("孕期", str(self.lya.events()) + self.reply(far))

    def test_forgetting_follows_reflections_on_what_was_cleaned(self):
        def think(text, source):
            self.model.next.append({"thoughts": [thought(text, [source], confidence=.5)]})
            self.lya.reflect("a", least=1)
        self.say("a", reading(), "一直想吐")
        think("身體狀況不好", 1)
        self.say("a", reading(why="可能懷孕"), "唉")
        think("大概有喜了", 3)
        self.lya.forget([1])
        self.assertEqual({}, self.lya.mind.memories)

    def test_ordinary_words_do_not_take_other_memories_along(self):
        self.say("a", reading(facts=[fact("對方喜歡吃拉麵")]), "我今天喜歡吃拉麵")
        self.far_reply("好", "今天升職，去爬山慶祝",
                       facts=[fact("對方喜歡爬山"), fact("對方今天升職了")])
        self.lya.forget([1])
        self.assertEqual({"對方喜歡爬山", "對方今天升職了"},
                         {m.text for m in self.lya.mind.memories.values()})

    def test_only_what_came_later_is_cleaned(self):
        self.say("a", reading(), "開頭")
        early = self.far_reply("麻糬真可愛")
        late = self.say("a", reading(), "麻糬生病")["id"]
        self.lya.forget([late])
        self.assertEqual("麻糬真可愛", self.reply(early))

    def test_events_of_the_first_version_can_be_forgotten(self):
        for _ in range(2):
            self.say("a", reading())
        self.lya.db.execute("UPDATE events SET body=json_remove(body,'$.seen')")
        self.assertEqual(([1], [2]), self.lya.forget([1]))

    def test_forgotten_things_leave_the_mind_even_if_cleaning_the_file_fails(self):
        self.say("a", reading(facts=[fact("對方養貓")]))
        real = self.lya.db

        class Full:
            def __getattr__(self, name):
                return getattr(real, name)

            def execute(self, sql, *args):
                if sql == "VACUUM":
                    raise sqlite3.OperationalError("disk is full")
                return real.execute(sql, *args)
        self.lya.db = Full()
        self.lya.forget([1])
        self.assertEqual({}, self.lya.mind.memories)

    def test_forgetting_a_person_leaves_others(self):
        self.say("a", INSULT)
        self.say("b", PRAISE)
        self.lya.forget_person("a")
        self.assertEqual(["b"], list(self.lya.mind.relations))
        self.assertEqual(0, self.lya.mind.emotions()["anger"])


class Training(Case):
    def teach_taste(self, count, rng, wrong=0.0):
        """Someone who, when they share trouble, wants questions rather than comfort."""
        for i in range(count):
            kind = ("share_bad", "chat", "share_good")[i % 3]
            event = self.say("a", reading(kind, their_feeling=-.7 if kind == "share_bad" else .3,
                                          novelty=rng.random(), relevance=rng.uniform(.5, 1)))
            self.now += HOUR
            if kind == "share_bad":
                if rng.random() < wrong:
                    self.lya.teach("a", event["id"], action=rng.choice(["answer", "celebrate", "apologize"]))
                else:
                    self.lya.teach("a", event["id"], action="explore")
                    self.lya.teach("a", event["id"], feeling="sadness", strength=.7)

    def test_lessons_change_nothing_until_training_and_then_reach_new_messages(self):
        self.teach_taste(72, random.Random(0))
        trouble = reading("share_bad", their_feeling=-.7, novelty=.42)
        self.assertEqual("comfort", self.say("a", trouble)["decision"]["action"])
        before = self.lya.why()["now"]
        report = self.lya.train()
        self.assertTrue(report["passed"], report)
        self.assertLess(report["after"], report["before"] / 2)
        self.assertEqual(before, self.lya.mind.emotions())  # the past is not felt again
        self.now += 3 * DAY
        event = self.say("a", trouble)
        self.assertEqual("explore", event["decision"]["action"])
        self.assertAlmostEqual(.7, self.lya.why()["changed"]["felt"]["sadness"], delta=.12)
        self.assertEqual("celebrate", self.say("a", reading("share_good", their_feeling=.3))["decision"]["action"])
        now = inside(self.lya.mind)
        self.lya.close()
        self.lya = self.wake()
        self.assertEqual(now, inside(self.lya.mind))

        self.assertTrue(self.lya.train().get("nothing_new"))
        self.assertEqual("respect_boundary", self.say("a", reading("withdraw"))["decision"]["action"])
        self.say("a", reading("boundary", stop_asking=True))
        self.assertNotEqual("explore", self.say("a", trouble)["decision"]["action"])

        weights = self.lya.mind.weights()
        self.assertTrue(self.lya.untrain())
        self.assertIsNone(self.lya.mind.weights())
        self.assertFalse(self.lya.untrain())
        self.assertIsNotNone(weights)

    def train_by_hand(self, value, learnt_from=()):
        weights = {"in": [[value] * INPUTS for _ in range(8)], "out": [[value] * 9 for _ in range(len(HALF_LIFE) + len(ACTIONS))]}
        return self.lya._record("training", "", weights=weights, learnt_from=list(learnt_from),
                                before=self.lya._lineage("lessons"))["id"]

    def test_undo_finds_the_right_version_even_after_deletions(self):
        events = [self.say("a", reading()) for _ in range(3)]
        lessons = [self.lya.teach("a", e["id"], action="explore")["id"] for e in events]
        one, two = self.train_by_hand(.1, lessons[:1]), self.train_by_hand(.2, lessons[1:2])
        self.lya.untrain()
        self.assertEqual(one, self.lya.mind.versions["lessons"])
        three = self.train_by_hand(.3, lessons[2:])
        self.assertEqual(three, self.lya.mind.versions["lessons"])
        self.lya.forget([events[1]["id"]])
        self.assertEqual(three, self.lya.mind.versions["lessons"])
        self.assertNotIn(two, self.lya.mind.trained)
        self.lya.untrain()
        self.assertEqual(one, self.lya.mind.versions["lessons"])
        self.lya.forget([events[0]["id"]])
        self.assertIsNone(self.lya.mind.versions["lessons"])
        self.assertFalse(self.lya.untrain())

    def test_trainings_recorded_without_ancestors_still_work(self):
        weights = {"in": [[.1] * INPUTS] * 8, "out": [[.1] * 9] * (len(HALF_LIFE) + len(ACTIONS))}
        self.lya._record("training", "", weights=weights, learnt_from=[])
        self.assertTrue(self.lya.untrain())
        self.lya._record("training", "", weights=None, learnt_from=[], undo=True)
        self.assertIsNone(self.lya.relive().weights())

    def test_damaged_weights_are_left_out(self):
        for weights in ({"in": [[float("nan")] * INPUTS] * 8, "out": [[.1] * 9] * (len(HALF_LIFE) + len(ACTIONS))},
                        {"in": [[.1] * 3] * 8, "out": [[.1] * 9] * (len(HALF_LIFE) + len(ACTIONS))}):
            self.lya._record("training", "", weights=weights, learnt_from=[], before=[])
            self.assertIsNone(self.lya.mind.weights())
        self.say("a", reading())

    def test_teaching_does_not_push_the_conversation_out_of_view(self):
        for i in range(6):
            event = self.say("a", reading(), f"第{i}句")
            self.lya.teach("a", event["id"], action="explore")
            self.lya.teach("a", event["id"], feeling="joy", strength=.5)
        self.assertEqual(6, len(self.say("a", reading())["context"]))

    def test_cannot_be_trained_to_question_someone_who_asked_not_to_be(self):
        self.train_by_hand(0.0)
        self.lya.mind.weights()["out"][len(HALF_LIFE) + ACTIONS.index("clarify")][-1] = 9.0
        self.assertEqual("clarify", self.say("a", reading())["decision"]["action"])
        self.say("a", reading("boundary", stop_asking=True), "不要問我問題")
        self.assertEqual("answer", self.say("a", reading())["decision"]["action"])
        with self.assertRaises(ValueError):
            self.lya.teach("a", 4, action="clarify")

    def test_a_feeling_taught_for_one_kind_of_message_stays_there(self):
        rng = random.Random(0)
        for i in range(60):
            kind = ("criticism", "chat")[i % 2]
            event = self.say("a", reading(kind, goal_congruence=-.5 if i % 2 == 0 else .2,
                                          responsibility="other", novelty=rng.random()))
            if i % 2 == 0:
                self.lya.teach("a", event["id"], feeling="anger", strength=.7)
        self.assertTrue(self.lya.train()["passed"])
        for act in ("share_good", "affection", "question", "share_bad", "thanks"):
            self.say("b", reading(act, goal_congruence=.5, responsibility="other"))
            self.assertLess(self.lya.why()["changed"]["felt"].get("anger", 0), .08, act)

    def test_what_is_measured_is_what_she_does(self):
        rng = random.Random(0)
        unsure = dict(certainty=.1)
        for _ in range(30):
            event = self.say("a", reading("chat", novelty=rng.random(), **unsure))
            self.lya.teach("a", event["id"], action="answer")
        self.assertTrue(self.lya.train()["passed"])
        self.assertEqual("answer", self.say("a", reading("chat", **unsure))["decision"]["action"])
        for e in self.lya.events("a", kind="message")[:30]:  # a change of mind counts as new
            self.lya.teach("a", e["id"], action="clarify")
        self.assertTrue(self.lya.train()["passed"])
        self.assertEqual("clarify", self.say("a", reading("chat", **unsure))["decision"]["action"])

    def test_lessons_without_a_pattern_are_not_adopted(self):
        rng = random.Random(1)
        for i in range(30):
            event = self.say("a", reading(novelty=rng.random()))
            self.lya.teach("a", event["id"], action=rng.choice(["answer", "explore", "share_feeling", "comfort"]))
        report = self.lya.train()
        self.assertFalse(report["passed"], report)
        self.assertIsNone(self.lya.mind.weights())

    def test_too_few_lessons_do_not_train(self):
        self.teach_taste(6, random.Random(0))
        self.assertEqual(2, self.lya.train()["lessons"])

    def test_forgetting_a_lesson_removes_weights_that_learnt_it(self):
        event = self.say("a", reading())
        lesson = self.lya.teach("a", event["id"], action="explore")
        other = self.say("b", reading())
        self.train_by_hand(.1, [lesson["id"]])
        self.lya.forget([event["id"]])
        self.assertIsNone(self.lya.mind.weights())
        self.assertEqual([other["id"]], [e["id"] for e in self.lya.events()])

    def test_cannot_be_taught_to_push_or_by_someone_else(self):
        event = self.say("a", reading("withdraw"))
        for person, action in (("a", "explore"), ("b", "respect_boundary"), ("a", "stalk")):
            with self.assertRaises(ValueError):
                self.lya.teach(person, event["id"], action=action)

    def test_extreme_weights_cannot_break_conduct(self):
        self.train_by_hand(9.0)
        for act in ACTS:
            event = self.say("a", reading(act))
            if act in STOP:
                self.assertEqual("respect_boundary", event["decision"]["action"])
                self.assertLessEqual(event["decision"]["expression"], .5)
        for x in self.lya.mind.emotions().values():
            self.assertTrue(0 <= x <= 1)


class Foresight(Case):
    """Guessing how a reply will be taken, and learning from how it really was."""

    def live_with(self, count, rng=None):
        """Someone who criticises being comforted; or, given dice, someone without a pattern."""
        last, actions = None, []
        for _ in range(count):
            if rng:
                what = reading(rng.choice(["chat", "share_bad", "question", "correction", "share_good"]),
                               their_feeling=rng.uniform(-1, 1), goal_congruence=rng.uniform(-1, 1))
            elif last == ("share_bad", "comfort"):
                what = reading("criticism", their_feeling=-.5, goal_congruence=-.5)
            elif last and last[0] == "chat":
                what = reading("share_bad", their_feeling=-.7, goal_congruence=-.1)
            else:
                what = reading(their_feeling=.3, goal_congruence=.3)
            last = (what["act"], self.say("a", what)["decision"]["action"])
            if last[0] == "share_bad":
                actions.append(last[1])
            self.now += HOUR / 6
        return actions

    def test_learns_what_follows_and_stops_what_goes_wrong(self):
        actions = self.live_with(80)
        self.assertEqual("comfort", actions[0])
        self.assertNotIn("comfort", actions[10:])
        before = inside(self.lya.mind)
        taken = dict(self.lya.grow())
        self.assertEqual(["reactions"], list(taken))
        self.assertLess(taken["reactions"]["after"], taken["reactions"]["before"] / 2)
        self.assertEqual(before, inside(self.lya.mind))
        self.assertEqual({}, dict(self.lya.grow()))  # nothing new to practise on
        self.say("b", reading("share_bad", their_feeling=-.7))
        self.assertEqual("comfort", self.lya.events()[-1]["decision"]["action"])  # b is not a

        self.say("a", reading("share_bad", their_feeling=-.7))
        now, guess = inside(self.lya.mind), self.lya.mind.relations["a"].foresees
        self.lya.close()
        self.lya = self.wake()
        self.assertEqual((now, guess), (inside(self.lya.mind), self.lya.mind.relations["a"].foresees))

    def test_reactions_without_a_pattern_are_not_adopted(self):
        self.live_with(100, random.Random(3))
        self.assertEqual({}, dict(self.lya.grow()))
        self.assertIsNone(self.lya.mind.weights("reactions"))

    def test_undo_waits_until_asked(self):
        self.live_with(60)
        self.assertTrue(dict(self.lya.grow()))
        self.assertEqual("reactions", self.lya.untrain())
        self.assertIsNone(self.lya.mind.weights("reactions"))
        self.live_with(40)
        self.assertEqual({}, dict(self.lya.grow()))
        self.assertTrue(self.lya.train("reactions")["passed"])

    def test_forgetting_an_exchange_removes_weights_that_learnt_it(self):
        self.live_with(60)
        self.assertTrue(dict(self.lya.grow()))
        self.lya.forget([self.lya.events(kind="message")[5]["id"]])
        self.assertIsNone(self.lya.mind.weights("reactions"))

    def test_only_real_mistakes_count_and_late_messages_are_no_answer(self):
        for act, wrong in (("withdraw", 0), ("chat", 0), ("correction", 1), ("criticism", 1), ("boundary", 1)):
            self.assertEqual(wrong, foresight.outcome(reading(act))[2], act)
        self.say("a", reading("share_bad"))
        self.now += DAY
        self.say("a", reading("criticism"))
        self.assertIsNone(self.lya.why()["changed"]["guessed"])
        self.assertEqual({}, self.lya.mind.relations["a"].tried)
        self.assertEqual([], foresight.collect(self.lya.events()))

    def test_criticism_cannot_wear_down_her_own_boundary(self):
        for _ in range(12):
            self.assertEqual("set_boundary", self.say("a", INSULT)["decision"]["action"])
            self.say("a", reading("criticism"))

    def test_a_corrected_answer_does_not_stop_her_from_answering(self):
        for _ in range(8):
            self.assertEqual("answer", self.say("a", reading("question"))["decision"]["action"])
            self.say("a", reading("correction"))

    def test_what_went_wrong_is_not_given_up_for_good(self):
        self.live_with(40)
        self.assertNotEqual("comfort", self.say("a", reading("share_bad"))["decision"]["action"])
        self.now += 90 * DAY
        self.assertEqual("comfort", self.say("a", reading("share_bad"))["decision"]["action"])

    def test_not_being_answered_does_not_count_against_a_reply(self):
        for _ in range(20):  # questions are answered and followed up, chat is met with silence
            self.say("a", reading("question"))
            self.now += HOUR
            self.say("a", reading())
            self.now += DAY
        relation, risk = self.lya.mind.relations["a"], self.lya.mind.risk
        self.assertEqual({"question"}, {act for act, _ in relation.tried})
        self.assertEqual(risk(relation, "chat", "explore"), risk(relation, "question", "answer"))

    def test_trying_again_after_forgetting_waits_for_new_messages_only(self):
        self.live_with(60, random.Random(3))
        dict(self.lya.grow())
        self.lya.forget_person("a")
        self.live_with(50)
        self.assertTrue(dict(self.lya.grow()))

    def test_past_mistakes_never_outrank_a_wish_to_stop(self):
        for _ in range(6):
            self.say("a", reading("withdraw"))
            self.say("a", reading("criticism"))
        self.assertEqual("respect_boundary", self.say("a", reading("withdraw"))["decision"]["action"])


class FakeApi:
    def __init__(self):
        self.updates, self.sent, self.trouble = [], [], None

    def call(self, method, **params):
        if method == "getUpdates":
            new = [u for u in self.updates if u["update_id"] >= params["offset"]]
            return new
        if method == "sendMessage":
            if self.trouble:
                raise self.trouble
            self.sent.append((params["chat_id"], params["text"]))


class Telegram(Case):
    def setUp(self):
        super().setUp()
        self.api = FakeApi()
        self.post = self.connect()

    def connect(self):
        return telegram.Post(self.api, self.lya, {7}, pathlib.Path(self.folder))

    def write(self, text, who=7, kind="private", **more):
        body = {"text": text} if text is not None else {}
        self.api.updates.append({"update_id": len(self.api.updates) + 1, "message": {
            "chat": {"id": who, "type": kind}, "from": {"id": who}, **body, **more}})
        self.api.sent.clear()
        self.post.round()
        return "\n".join(text for _, text in self.api.sent)

    def test_talks_once_per_message_and_keeps_the_account_number_home(self):
        self.model.next.append(reading())
        self.assertIn("reply", self.write("嗨"))
        self.assertEqual("", "".join(self.write(x, who=8) for x in ("嗨", "/state")))
        self.assertEqual("", self.write("嗨", kind="group"))
        self.assertIn("文字", self.write(None))
        self.post = self.connect()  # restarted
        self.api.sent.clear()
        self.post.round()
        self.assertEqual([], self.api.sent)
        self.assertEqual(1, len(self.lya.events()))
        self.assertNotIn('"7"', json.dumps(self.model.seen))

    def test_commands(self):
        self.model.next.append(reading(facts=[fact("對方養貓")]))
        self.write("我養貓")
        self.say("b", reading(), "別人的事")
        for text, expected in (("/start", "/teach"), ("/why", "決定"), ("/state", "心境"),
                               ("/memories", "養貓"), ("/relation", "信任"), ("/teach 安慰", "記下了"),
                               ("/teach 亂教", "回應方式"), ("/train", "才夠訓練"), ("/undo", "沒有訓練過"),
                               ("/why 2", "找不到"), ("/forget 2", "沒有可刪除"), ("/forget", "哪一次"),
                               ("/forget 1", "/forget 1 確定")):
            got = self.write(text)
            self.assertIn(expected, got, text)
            self.assertNotIn("別人", got.replace("別的事", ""))
        self.assertEqual(3, len(self.lya.events()))
        self.assertIn("輸入", self.write("/forget 全部 確定"))  # shown first, whatever they type
        self.model.next.append(reading())
        self.write("又一句")
        self.assertIn("又一句", self.write("/forget 全部 確定"))  # not what was shown
        self.assertEqual(4, len(self.lya.events()))
        self.assertIn("已刪除 3 筆", self.write("/forget 全部 確定"))
        self.assertEqual(["b"], [e["person"] for e in self.lya.events()])

    def test_writes_first_now_and_then(self):
        for _ in range(5):
            self.say("7", reading("share_good"))
        self.now += 3 * DAY
        self.assertIn("關", self.write("/initiative 關"))
        with mock.patch.object(life, "AWAKE", range(24)):
            self.post.looked -= telegram.LOOK
            self.post.round()
            self.assertEqual(1, len(self.api.sent))
            self.write("/initiative 開")
            self.post.looked -= telegram.LOOK
            self.post.round()
            self.post.round()
        self.assertEqual(1, len([x for x in self.api.sent if "reply" in x[1]]))
        self.assertEqual(7, self.api.sent[-1][0])

    def test_what_could_not_be_sent_was_never_said(self):
        for _ in range(5):
            self.say("7", reading("share_good"))
        self.now += 3 * DAY
        with mock.patch.object(life, "AWAKE", range(24)), contextlib.redirect_stderr(io.StringIO()):
            self.api.trouble = OSError("down")
            self.post.looked -= telegram.LOOK
            self.post.round()
            self.api.trouble = None
            self.post.looked -= telegram.LOOK
            self.post.round()
        self.assertEqual([], self.api.sent)
        self.assertEqual([], self.lya.events(kind="initiative"))

    def test_waking_up_does_not_announce_practice_to_someone_silent(self):
        grown = [("lessons", {"before": 1, "after": 0})]
        with mock.patch.object(self.lya, "grow", lambda: iter(grown)):
            self.post.last = {"7": -telegram.QUIET * 1e6}
            self.post.round()
        self.assertEqual([], self.api.sent)

    def test_practises_when_it_is_quiet_and_says_so(self):
        self.model.next.append(reading())
        self.write("嗨")
        report = {"passed": True, "before": .2, "after": .1}
        with (mock.patch.object(telegram, "QUIET", -1), mock.patch.object(self.lya, "reflect"),
              mock.patch.object(self.lya, "grow", return_value=[("reactions", report)])):
            self.post.think_back()
        self.assertEqual(7, self.post.outbox[0][0])
        self.assertIn("/undo", self.post.outbox[0][1])
        self.assertIn("反應", self.write("/progress"))

    def test_failing_practice_does_not_stop_her_or_hide_what_changed(self):
        def grow():
            yield "reactions", {"before": .2, "after": .1}
            raise KeyError("x")
        self.post.last = {"7": -1e9}
        self.post.spoke.add("7")
        with (mock.patch.object(self.lya, "reflect"), mock.patch.object(self.lya, "grow", grow),
              contextlib.redirect_stderr(io.StringIO())):
            self.post.think_back()
        self.assertEqual(1, len(self.post.outbox))

    def test_trouble_is_told_and_counts_for_nothing(self):
        self.model.fail = "read"
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertIn("不算數", self.write("嗨"))
        self.assertEqual([], self.lya.events())

    def test_long_answers_are_split(self):
        self.assertEqual([4000, 1000], [len(t) for t in telegram.pieces("長" * 4000 + " " * 4000 + "長" * 1000)])

    def test_a_blocked_chat_does_not_stop_her(self):
        self.api.trouble = telegram.Refused("403")
        with contextlib.redirect_stderr(io.StringIO()):
            self.write("/state")
        self.api.trouble = None
        self.assertTrue(self.write("/state"))
        self.assertEqual([], self.post.outbox)

    def test_an_answer_waits_for_the_connection(self):
        self.model.next.append(reading())
        self.api.trouble = OSError("down")
        with self.assertRaises(OSError):
            self.write("嗨")
        self.api.trouble = None
        self.post.round()
        self.assertEqual(1, len(self.api.sent))
        self.assertEqual(1, len(self.lya.events()))

    def test_a_damaged_mark_does_not_stop_her(self):
        (pathlib.Path(self.folder) / "telegram.next").write_text("")
        self.assertEqual(0, self.connect().next)

    def test_odd_answers_from_telegram_are_only_network_trouble(self):
        import http.client
        import urllib.error
        api = telegram.Api("SECRET TOKEN")
        with self.assertRaises(OSError) as bad:  # an unusable address
            api.call("getMe")
        self.assertNotIn("SECRET", str(bad.exception))
        for trouble in (http.client.IncompleteRead(b""), http.client.BadStatusLine("x")):
            with mock.patch("urllib.request.urlopen", side_effect=trouble), self.assertRaises(OSError):
                api.call("getMe")
        for body in (b"<html>", b"{}", b"[]"):
            with mock.patch("urllib.request.urlopen", return_value=io.BytesIO(body)), self.assertRaises(OSError):
                api.call("getMe")
        busy = urllib.error.HTTPError("u", 429, "", {}, io.BytesIO(b'{"parameters": null}'))
        with (mock.patch("urllib.request.urlopen", side_effect=busy), mock.patch("time.sleep"),
              self.assertRaises(OSError)):
            api.call("getMe")


class Terminal(Case):
    def run_cli(self, *args, typed=""):
        self.lya.close()
        out = io.StringIO()
        with (mock.patch.dict(os.environ, LYA_HOME=self.folder), mock.patch("sys.argv", ["lya", *args]),
              mock.patch.object(cli, "ClaudeCLI", lambda name: self.model),
              mock.patch("sys.stdin", io.StringIO(typed)), contextlib.redirect_stdout(out)):
            cli.main()
        return out.getvalue()

    def test_every_view_works(self):
        self.say("a", reading(facts=[fact("對方養貓")]), "我養貓")
        self.assertIn("養貓", self.run_cli("memories", "--as", "a"))
        self.assertIn("決定", self.run_cli("why", "--as", "a"))
        self.assertIn("找不到", self.run_cli("why", "1", "--as", "b"))
        self.assertIn("心境", self.run_cli("state"))
        self.assertIn("信任", self.run_cli("people"))
        self.assertIn("教過 1 次", self.run_cli("teach", "1", "安慰", "--as", "a"))
        self.assertIn("教過 1 次", self.run_cli("teach", "1", "難過", "0.6", "--as", "a"))
        self.assertIn("才夠訓練", self.run_cli("train"))
        self.assertIn("沒有訓練過", self.run_cli("train", "--undo"))
        self.model.next.append(reading())
        self.assertIn("LYA：reply", self.run_cli("chat", "--as", "a", typed="嗨\n/why\n/quit\n"))

    def test_mistakes_end_with_a_message_and_delete_nothing(self):
        self.say("a", reading())
        for args in (["forget", "--person", "--as", "", "--yes"], ["forget", "1", "--as", "a"],
                     ["forget", "--person", "1", "--as", "a", "--yes"], ["say", " ", "--as", "a"],
                     ["why", "²"],
                     ["teach", "1", "亂教", "--as", "a"], ["teach", "1", "難過", "9", "--as", "a"]):
            with self.assertRaises(SystemExit) as stop, contextlib.redirect_stderr(io.StringIO()):
                self.run_cli(*args)
            self.assertNotEqual(0, stop.exception.code)
        self.assertEqual(1, len(self.wake().events()))


if __name__ == "__main__":
    unittest.main()
