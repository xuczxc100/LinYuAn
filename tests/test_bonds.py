"""The world where order matters, and whether what runs in LYA is the same as what was trained."""
import unittest

import torch

from lab.alone import days_alone
from lab.bonds import HELD_OUT, MUST, PHASES, REPLIES, SAID, SEEN, Bonds, meet, said
from lab.export import plain
from lab.heart import Person, Self, Worth, live
from lya import heart as plainly


def fresh(seed=0):
    torch.manual_seed(seed)
    return Person().requires_grad_(False), Worth().requires_grad_(False)


class World(unittest.TestCase):
    def test_kinds_kept_for_testing_are_never_met_in_training(self):
        self.assertFalse(HELD_OUT[meet(1000, 1)["kind"]].any())
        self.assertTrue(HELD_OUT[meet(1000, 1, test=True)["kind"]].all())

    def test_the_same_seed_gives_the_same_life(self):
        a, b = meet(50, 3), meet(50, 3)
        self.assertTrue(all(torch.equal(a[k], b[k]) for k in a))

    def test_people_mind_being_refused_for_nothing_but_not_when_they_pushed(self):
        def strained(words, minds):
            world = Bonds(6000, 5, minds=minds)
            world.say()
            world.seen = torch.full((6000,), SAID.index(words) * 3 + 1)
            world.answer(torch.full((6000,), REPLIES.index("refuse")))
            return (world.phase == PHASES.index("strained")).float().mean().item()
        self.assertGreater(strained("plain", True), strained("plain", False) + .2)
        self.assertAlmostEqual(strained("demand", True), strained("demand", False), delta=.03)


class Core(unittest.TestCase):
    def test_limits_hold_even_before_anything_is_learnt(self):
        for seed in range(3):
            person, worth = fresh(seed)
            run = live(person, worth, Bonds(60, seed), 60, 25, None)
            self.assertTrue(bool(MUST[said(run["seen"])].gather(2, run["reply"][..., None]).all()))

    def test_what_runs_in_lya_is_what_was_trained(self):
        person, worth = fresh()
        world, me = Bonds(1, 5), Self(person, worth, 1)
        her = plainly.Heart(plainly.Weights(plain(person.state_dict(), worth.state_dict())))
        for i in range(25):
            seen = world.say()
            me.hear(seen)
            out = her.hear("a", seen.item(), i * 600.0)
            self.assertAlmostEqual((me.v - me.d).item(), out["outlook"], places=3)
            values = me.imagine()[0][0]
            values[REPLIES.index("ask")] -= me.news[0]        # the worth of news did not pass, so it is not used
            for a, b in zip(values.tolist(), her.imagine("a").values()):
                self.assertAlmostEqual(a, b, places=3)
            self.assertEqual(REPLIES[me.choose().item()], her.choose("a"))
            reply = me.choose()
            world.answer(reply)
            nothing = torch.zeros_like(reply)
            me.act(reply, nothing, nothing)
            her.did("a", REPLIES[reply.item()])

    def test_both_speak_of_the_same_things(self):
        self.assertEqual((tuple(SAID), tuple(REPLIES), tuple(PHASES), SEEN),
                         (plainly.SAID, plainly.REPLIES, plainly.PHASES, plainly.SEEN))

    def test_a_month_alone_never_runs_away(self):
        for how in ("none", "surprise", "any"):
            needs = days_alone(*fresh(), how, 7, people=40)["needs"]
            self.assertEqual(len(needs), 30)
            self.assertTrue(bool(((needs >= 0) & (needs <= 1)).all()))


if __name__ == "__main__":
    unittest.main()
