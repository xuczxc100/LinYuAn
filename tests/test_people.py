import unittest

import torch

from lab.people import (CUES, FEELS, HELD_OUT, KINDS, LOOKS, MEANING, MEANINGS, MOVE, REPLIES, SEES, START, STATES, TEMPERS,
                        Best, best, meet, parts)
from lab.person_minds import MINDS, borrowed, notice, size


class PeopleTest(unittest.TestCase):
    def test_everything_is_a_chance(self):
        for table in (MEANING, SEES, MOVE):
            self.assertTrue(bool((table >= -1e-7).all()))
            self.assertTrue(torch.allclose(table.sum(-1), torch.ones_like(table.sum(-1)), atol=1e-5))

    def test_tempers_kept_for_testing_are_never_met_in_training(self):
        self.assertFalse(HELD_OUT[meet(2000, 1)["kind"]].any())
        self.assertTrue(HELD_OUT[meet(2000, 1, test=True)["kind"]].all())
        for trait in range(3):
            self.assertEqual(len(TEMPERS[~HELD_OUT][:, trait].unique()), 3)

    def test_what_is_said_follows_the_hidden_meaning(self):
        life = meet(4000, 2)
        for m in range(len(MEANINGS)):
            said = life["seen"][life["meaning"] == m]
            seen = torch.bincount(said, minlength=SEES.shape[1]) / len(said)
            self.assertLess((seen - SEES[m]).abs().max().item(), .03)

    def test_only_asking_gets_the_meaning_told_and_it_is_true(self):
        life = meet(1000, 3)
        told = life["told"] > 0
        self.assertTrue((life["reply"][told] == REPLIES.index("ask")).all())
        self.assertTrue((life["told"][told] - 1 == life["meaning"][told]).all())
        self.assertAlmostEqual(told[life["reply"] == REPLIES.index("ask")].float().mean().item(), .8, delta=.02)

    def test_inference_matches_counting_every_possibility(self):
        life = meet(1, 4, steps=2)
        o, a, told, gap = (life[k][0, 0].item() for k in ("seen", "reply", "told", "gap"))
        life["gap"][0, 0] = gap = 0
        answer = torch.zeros(SEES.shape[1])
        for k in range(KINDS):
            for s in range(STATES):
                for m in range(len(MEANINGS)):
                    if told and told - 1 != m:
                        continue
                    p = START[s] * MEANING[k, s, m] * SEES[m, o]
                    for s2 in range(STATES):
                        answer += p * MOVE[k, m, a, s, s2] * (MEANING[k, s2] @ SEES)
        self.assertTrue(torch.allclose(best(life)[0][0, 0], answer / answer.sum(), atol=1e-5))

    def test_inference_never_sees_what_is_hidden(self):
        life = meet(50, 5, steps=10)
        blind = {**life, "kind": life["kind"] * 0, "state": life["state"] * 0, "meaning": life["meaning"] * 0}
        self.assertTrue(torch.equal(best(life)[0], best(blind)[0]))

    def test_the_best_guess_is_calibrated(self):
        # Where it says 30%, it should happen 30% of the time. Needs people drawn as it believes.
        both = [meet(3000, 6), meet(1500, 7, test=True)]
        life = {k: torch.cat([b[k] for b in both]) for k in both[0]}
        chance = best(life)[0][:, :-1].flatten(0, 1)
        happened = torch.nn.functional.one_hot(life["seen"][:, 1:].flatten(), SEES.shape[1]).float()
        for low in (.05, .15, .25):
            sure = (chance > low) & (chance < low + .05)
            self.assertAlmostEqual(happened[sure].mean().item(), chance[sure].mean().item(), delta=.01)

    def test_parts_take_a_message_apart(self):
        look, cue, feel = parts(torch.arange(len(LOOKS) * CUES * len(FEELS)))
        self.assertEqual(len(set(zip(look.tolist(), cue.tolist(), feel.tolist()))), 24)
        self.assertEqual((look.max().item(), cue.max().item(), feel.max().item()), (3, 1, 2))


class MindsTest(unittest.TestCase):
    def test_no_mind_sees_the_future(self):
        life = meet(20, 8, steps=12)
        x = notice(life)
        later = x.clone()
        later[:, 7:] = 0
        for name, make in MINDS.items():
            mind = make()
            self.assertTrue(torch.allclose(mind(x)[:, :7], mind(later)[:, :7], atol=1e-6), name)

    def test_what_minds_are_given_holds_nothing_hidden(self):
        life = meet(20, 9)
        blind = {**life, "kind": life["kind"] * 0, "state": life["state"] * 0, "meaning": life["meaning"] * 0}
        self.assertTrue(torch.equal(notice(life), notice(blind)))

    def test_minds_are_of_like_size(self):
        sizes = [size(make()) for make in MINDS.values()]
        self.assertLess(max(sizes) / min(sizes), 1.1)

    def test_a_borrowed_past_ends_where_the_persons_own_begins(self):
        life = meet(30, 10)
        other = borrowed(life)
        self.assertTrue(torch.equal(other["seen"][:, 20:], life["seen"][:, 20:]))
        self.assertTrue(torch.equal(other["seen"][1, :20], life["seen"][0, :20]))


if __name__ == "__main__":
    unittest.main()
