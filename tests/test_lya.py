import unittest

import torch

from lya.minds import MINDS, Core
from lya.reference import Bayes, live, score_references
from lya.train import live as live_mind
from lya.world import GROWTH, RELIEF, STEPS, TYPES, World, held_out


class WorldTest(unittest.TestCase):
    def test_needs_rise_and_are_relieved(self):
        world = World(500, 3)
        before = world.need.clone()
        got, pain = world.step(torch.zeros(500, dtype=torch.long))
        expected = (torch.where(got > 0, before * RELIEF, before) + GROWTH).clamp_max(1)
        self.assertTrue(torch.allclose(world.need, expected))
        self.assertTrue(torch.allclose(pain, -(world.taste * expected).sum(1)))

    def test_yield_rates_match_hidden_map(self):
        world = World(20_000, 4)
        odds = world.yields()[:, 2]
        got, _ = world.step(torch.full((20_000,), 2))
        for level in TYPES.unique():
            self.assertAlmostEqual(got[odds == level].mean().item(), level.item(), delta=0.02)

    def test_map_returns_after_two_switches(self):
        world = World(50, 5)
        for life in range(50):
            scene = world.scene[:, life]
            self.assertEqual(scene[0].item(), 0)
            self.assertTrue((scene == 1).any() and (scene[int((scene == 1).nonzero()[0]):] == 0).any())

    def test_train_and_test_tastes_are_disjoint(self):
        self.assertFalse(held_out(World(1000, 6).taste).any())
        self.assertTrue(held_out(World(1000, 6, test=True).taste).all())


class ReferenceTest(unittest.TestCase):
    def test_bayes_matches_hand_calculation(self):
        world = World(1, 7)
        mind = Bayes(world, mood="none")
        mind.learn(torch.tensor([1]), torch.tensor([[1.0, 0.0, 0.0]]))
        like = torch.tensor([.1 * .9 * .9, .9 * .9 * .9, .1 * .1 * .9, .1 * .9 * .1])
        self.assertTrue(torch.allclose(mind.belief[0, 0, 1], like / like.sum()))
        self.assertTrue(torch.allclose(mind.belief[0, 0, 0], torch.full((4,), .25)))

    def test_inference_never_reads_hidden_scene(self):
        def run(tamper):
            world = World(300, 8)
            mind = Bayes(world)
            if tamper:
                real = world.scene
                def act(w):
                    w.scene = 1 - real
                    place = mind.act(w)
                    w.scene = real
                    return place
            else:
                act = mind.act
            return live(world, act, mind.learn)
        self.assertTrue(torch.equal(run(False), run(True)))

    def test_ordering(self):
        score = score_references(1000, 9)
        self.assertLess(score["bayes_one_memory_0.1"], score["bayes"])
        self.assertLess(score["bayes"], score["bayes_told_scene"])
        self.assertLess(score["bayes_told_scene"], 1)


class MindTest(unittest.TestCase):
    def test_every_mind_learns_from_experience_only(self):
        """竄改沒去過的地點的運氣，不得影響任何選擇。"""
        for name, make in MINDS.items():
            torch.manual_seed(0)
            mind = make()
            with torch.no_grad():
                _, _, choices = live_mind(mind, World(40, 10))
                world = World(40, 10)
                visited = torch.zeros(STEPS, 40, 4, dtype=torch.bool)
                visited.scatter_(2, choices[..., None], True)
                world.luck = torch.where(visited[..., None], world.luck, 1 - world.luck)
                _, _, again = live_mind(mind, world)
            self.assertTrue(torch.equal(choices, again), name)

    def test_core_state_stays_bounded_and_gradients_flow(self):
        for moods in (1, 2):
            mind = Core(moods)
            _, loss, _ = live_mind(mind, World(16, 11), explore=True)
            loss.backward()
            for name, p in mind.named_parameters():
                unused = moods == 1 and (name.startswith("surprise") or name == "drift")
                if not unused:
                    self.assertTrue(p.grad is not None and torch.isfinite(p.grad).all()
                                    and p.grad.abs().sum() > 0, name)

    def test_core_treats_places_alike(self):
        mind, world = Core(), World(30, 12)
        state = mind.begin(world)
        order = torch.tensor([2, 0, 3, 1])
        inverse = order.argsort()
        with torch.no_grad():
            a = mind.learn(state, torch.full((30,), 2), torch.ones(30, 3), world.taste, world.need)
            b = mind.learn(state, inverse[torch.full((30,), 2)], torch.ones(30, 3), world.taste, world.need)
            self.assertTrue(torch.allclose(mind.act(a, world.taste, world.need)[:, order],
                                           mind.act(b, world.taste, world.need), atol=1e-6))


if __name__ == "__main__":
    unittest.main()
