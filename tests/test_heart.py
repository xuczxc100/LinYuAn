import contextlib
import copy
import io
import tempfile
import unittest

from lya.heart import NEEDS, PHASES, REPLIES, SAID, Heart, look, named, watch
from lya.__main__ import show_watch
from lya.life import Lya
from lya.mind import DAY, HOUR, Mind
from tests.test_lya import Script, inside, reading

INSULT = reading("insult", goal_congruence=-.8, their_feeling=-.6, responsibility="other")
NICE = reading("affection", goal_congruence=.7, their_feeling=.7, responsibility="other", romance="none")
SORRY = reading("apology", goal_congruence=.3, their_feeling=-.3, responsibility="other")
DEMAND = reading("request", against=.8, responsibility="other")


def live(mind, script, start=1e9, person="a", first=1, step=600):
    for i, what in enumerate(script):
        e = {"id": first + i, "kind": "message", "person": person, "time": start + i * step, "text": "", "reading": what}
        mind.feel(e)
        e["decision"] = mind.decide(e)
        mind.acted(e)
    return e


class Looks(unittest.TestCase):
    def test_every_reading_becomes_something_she_knows(self):
        from lya.mind import ACTS
        for act in ACTS:
            for mood in (-1, 0, 1):
                self.assertIn(look(reading(act, their_feeling=mood)), range(24))

    def test_pushing_is_a_demand_but_a_plain_request_is_not(self):
        self.assertEqual(SAID[look(DEMAND) // 3], "demand")
        self.assertEqual(SAID[look(reading("request")) // 3], "plain")
        self.assertEqual(SAID[look(reading("boundary", against=0.0)) // 3], "stop")


class Learnt(unittest.TestCase):
    def test_watching_changes_nothing_about_her(self):
        script = [NICE, INSULT, SORRY, DEMAND, reading("question"), reading("withdraw"), NICE] * 3
        alone, watched = Mind(), Mind(Heart())
        a, b = live(alone, script), live(watched, script)
        self.assertEqual(inside(alone), inside(watched))
        self.assertEqual(a["decision"], b["decision"])

    def test_leading_keeps_every_limit(self):
        for what in ("withdraw", "boundary"):
            e = live(Mind(Heart(), True), [NICE, INSULT, NICE, reading(what, stop_asking=True)])
            self.assertEqual(e["decision"]["action"], "respect_boundary")
        mind = Mind(Heart(), True)
        live(mind, [reading("boundary", stop_asking=True)])
        for i, what in enumerate([NICE, reading(), reading("question"), reading("share_bad")] * 4):
            e = live(mind, [what], 1e9 + 600 * (i + 1), first=2 + i)
            self.assertNotIn(e["decision"]["action"], ("explore", "clarify", "bring_up"))

    def test_she_only_does_what_fits_the_moment(self):
        # the learnt core may not answer a question with something that has nothing to do with it
        for script in ([NICE] * 6, [INSULT] * 6, [SORRY, INSULT] * 3):
            mind = Mind(Heart(), True)
            live(mind, script)
            e = {"id": 99, "kind": "message", "person": "a", "time": 1e9 + DAY / 2, "text": "", "reading": reading("question")}
            mind.feel(e)
            fits = {a for a, s in mind.weigh(e).items() if s > 0}
            self.assertIn(mind.decide(e)["action"], fits)

    def test_the_same_words_feel_different_after_a_different_past(self):
        def after(script):
            mind = Mind(Heart(), True)
            live(mind, script)
            e = {"id": 99, "kind": "message", "person": "a", "time": 1e9 + 600 * len(script), "text": "", "reading": INSULT}
            return mind.feel(e)["felt"]["anger"], mind.sense["a"]["means"]["hurting"]
        tease = reading("criticism", goal_congruence=.2, their_feeling=.6, responsibility="other")
        joker, cruel = after([NICE, tease] * 8), after([INSULT, INSULT, SORRY, NICE] * 4)
        self.assertLess(joker[1], cruel[1])
        self.assertLess(joker[0], cruel[0])

    def test_one_persons_words_do_not_change_what_she_knows_of_another(self):
        heart = Heart()
        for i in range(6):
            heart.hear("a", look(NICE), 1e9 + i)
            heart.did("a", "answer")
        before = copy.deepcopy(heart.bond("a").h)
        for i in range(20):
            heart.hear("b", look(INSULT), 1e9 + 10 + i)
            heart.did("b", "refuse")
        self.assertEqual(before, heart.bond("a").h)

    def test_long_silence_neither_runs_away_nor_breaks(self):
        heart = Heart()
        heart.hear("a", look(NICE), 1e9)
        heart.did("a", "answer")
        out = heart.hear("a", look(NICE), 1e9 + 3000 * DAY)
        self.assertTrue(all(0 <= g <= 1 for g in heart.gaps))
        self.assertTrue(abs(out["outlook"]) < 10)

    def test_character_moves_slowly_keeps_its_sum_and_one_person_counts_for_little(self):
        def year(people):
            heart, t = Heart(), 1e9
            for day in range(60):
                for p, script in people.items():
                    for what, did in script:
                        t += 60
                        heart.hear(p, look(what), t)
                        heart.did(p, did)
                t = 1e9 + (day + 1) * DAY
            return heart.weight
        calm = [(NICE, "answer"), (reading(), "answer"), (reading("share_good"), "play")]
        hard = [(DEMAND, "refuse"), (INSULT, "refuse"), (DEMAND, "refuse"), (INSULT, "refuse")]
        kind = year({f"p{i}": calm for i in range(6)})
        one = year({**{f"p{i}": calm for i in range(5)}, "x": hard})
        many = year({**{f"p{i}": hard for i in range(5)}, "x": calm})
        for w in (kind, one, many):
            self.assertAlmostEqual(sum(w), len(NEEDS), places=6)
            self.assertTrue(all(0 < x < len(NEEDS) for x in w))
        autonomy = NEEDS.index("autonomy")
        self.assertGreater(many[autonomy], kind[autonomy] + .1)
        self.assertLess(one[autonomy] - kind[autonomy], (many[autonomy] - kind[autonomy]) / 2)

    def test_what_someone_else_did_is_not_put_down_to_you(self):
        def after(others):
            heart, t = Heart(), 1e9
            for i in range(6):
                heart.hear("a", look(NICE), t := t + 60)
                heart.did("a", "answer")
            for i in range(others):
                heart.hear("b", look((DEMAND, INSULT)[i % 2]), t := t + 60)
                heart.did("b", "answer")
            return heart.hear("a", look(NICE), t + 60)["felt"]
        alone, hurt = after(0), after(8)
        for need in NEEDS:
            self.assertGreater(hurt[need], alone[need] - .1)
        self.assertFalse({"sadness", "anger"} & set(named(hurt)))

    def test_time_passes_once_however_many_people_there_are(self):
        def gap(people):
            heart = Heart()
            for p in people:
                heart.hear(p, look(reading()), 1e9)
                heart.did(p, "answer")
            for day in range(1, 4):
                heart.hear("b", look(reading()), 1e9 + day * DAY)
                heart.did("b", "answer")
            before = heart.gaps[2]
            heart.hear("a", look(reading()), 1e9 + 3 * DAY + 60)
            return heart.gaps[2] - before
        self.assertLess(gap(["a", "b"]), .1)

    def test_one_person_alone_can_never_remake_her(self):
        heart, t = Heart(), 1e9
        for day in range(500):
            for what in (DEMAND, INSULT, DEMAND):
                heart.hear("x", look(what), t := t + 60)
                heart.did("x", "refuse")
            t = 1e9 + (day + 1) * DAY
        self.assertAlmostEqual(sum(heart.weight), 4, places=6)
        self.assertTrue(all(.79 < w < 1.61 for w in heart.weight), heart.weight)

    def test_imagining_changes_nothing(self):
        heart = Heart()
        heart.hear("a", look(NICE), 1e9)
        before = (copy.deepcopy(heart.gaps), copy.deepcopy(heart.bond("a").h))
        self.assertEqual(set(heart.imagine("a")), set(REPLIES))
        self.assertEqual(before, (heart.gaps, heart.bond("a").h))

    def test_names_only_describe(self):
        self.assertEqual(named({"novelty": 0, "competence": 0, "connection": -.2, "autonomy": -.1}),
                         {"sadness": .8, "anger": .4})


class InALife(unittest.TestCase):
    def test_she_wakes_up_the_same_and_forgetting_undoes_it(self):
        with tempfile.TemporaryDirectory() as folder:
            model, now = Script(), [1e9]

            def say(lya, what):
                now[0] += HOUR
                model.next.append(what)
                return lya.hear("a", "hi")
            with Lya(folder, model, lambda: now[0], core="lead") as lya:
                say(lya, NICE)
                kept = copy.deepcopy(lya.mind.heart.__dict__["gaps"]), list(lya.mind.heart.bond("a").h)
                bad = say(lya, INSULT)["id"]
                state = list(lya.mind.heart.bond("a").h), lya.mind.heart.weight
            with Lya(folder, model, lambda: now[0], core="lead") as lya:
                self.assertEqual(state, (lya.mind.heart.bond("a").h, lya.mind.heart.weight))
                lya.forget([bad])
                self.assertEqual(kept, (lya.mind.heart.gaps, lya.mind.heart.bond("a").h))

    def test_the_language_model_hears_of_it_only_when_it_leads(self):
        for core, there in (("off", False), ("watch", False), ("lead", True)):
            with tempfile.TemporaryDirectory() as folder:
                model = Script()
                model.next.append(INSULT)
                with Lya(folder, model, lambda: 1e9, core=core) as lya:
                    lya.hear("a", "hi")
                self.assertEqual("sense" in model.seen[-1], there)

    def test_changing_what_leads_does_not_rewrite_the_past(self):
        for first, then in (("lead", "off"), ("off", "lead"), ("lead", "watch")):
            with tempfile.TemporaryDirectory() as folder:
                model, now = Script(), [1e9]
                with Lya(folder, model, lambda: now[0], core=first) as lya:
                    for what in (NICE, INSULT, SORRY, INSULT):
                        now[0] += 600
                        model.next.append(what)
                        lya.hear("a", "hi")
                    lived = inside(lya.mind)
                with Lya(folder, model, lambda: now[0], core=then) as lya:
                    self.assertEqual(lived, inside(lya.mind))

    def test_an_unknown_setting_is_refused(self):
        with tempfile.TemporaryDirectory() as folder, self.assertRaises(ValueError):
            Lya(folder, Script(), core="boss")

    def test_watching_a_record(self):
        with tempfile.TemporaryDirectory() as folder:
            model = Script()
            with Lya(folder, model, lambda: 1e9) as lya:
                for what in (NICE, INSULT, reading("withdraw")):
                    model.next.append(what)
                    lya.hear("a", "hi")
                seen = list(watch(lya.events()))
        self.assertEqual([s["looks"] for s in seen], ["warm", "harsh", "stop"])
        self.assertEqual(seen[-1]["would"], "space")
        self.assertEqual(set(seen[0]["means"]), set(PHASES))

    def test_watching_shows_only_your_own_words(self):
        with tempfile.TemporaryDirectory() as folder:
            model = Script()
            with Lya(folder, model, lambda: 1e9) as lya:
                for person, text in (("a", "mine"), ("b", "secret")):
                    model.next.append(NICE)
                    lya.hear(person, text)
                out = io.StringIO()
                with contextlib.redirect_stdout(out):
                    show_watch(lya, "a")
                    show_watch(lya, "nobody")
        self.assertIn("mine", out.getvalue())
        self.assertNotIn("secret", out.getvalue())
        self.assertIn("還沒有可以旁觀的對話", out.getvalue())


if __name__ == "__main__":
    unittest.main()
