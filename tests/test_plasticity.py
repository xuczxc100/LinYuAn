import unittest
from typing import Any

torch: Any
NeuralPlasticAssociator: Any = None
generate_association_episode: Any = None
meta_train: Any = None
run_episode: Any = None
try:
    import torch
except ModuleNotFoundError:
    torch = None

if torch is not None:
    from lyacore.neural.plasticity import (
        NeuralPlasticAssociator,
        generate_association_episode,
        meta_train,
        run_episode,
    )


@unittest.skipIf(torch is None, "PyTorch optional dependency is not installed")
class NeuralPlasticityTests(unittest.TestCase):
    def test_event_update_changes_fast_weights_and_repeated_input_output(self):
        torch.manual_seed(17)
        model = NeuralPlasticAssociator(vocab_size=4, hidden_size=6)
        fast, hidden = model.begin_episode()
        before = model.query(1, fast).detach()
        updated, hidden, stats = model.observe(1, 3, fast, hidden)
        after = model.query(1, updated).detach()
        self.assertGreater(torch.linalg.vector_norm(updated).item(), 0.0)
        self.assertGreater(torch.linalg.vector_norm(after - before).item(), 1e-5)
        self.assertGreater(float(stats["learning_rate"].detach()), 0.0)
        self.assertGreater(float(stats["magnitude"].detach()), 0.0)
        self.assertGreater(torch.linalg.vector_norm(stats["scope"]).item(), 0.0)

    def test_event_and_query_reject_nonfinite_or_misshaped_state(self):
        model = NeuralPlasticAssociator(vocab_size=4, hidden_size=3)
        fast, hidden = model.begin_episode()
        malformed = fast.clone()
        malformed[0, 0] = float("nan")
        with self.assertRaisesRegex(ValueError, "finite"):
            model.observe(0, 1, malformed, hidden)
        with self.assertRaisesRegex(ValueError, "finite"):
            model.query(0, malformed)
        with self.assertRaisesRegex(ValueError, "shape"):
            model.observe(0, 1, fast[:-1], hidden)

    def test_hidden_state_modulates_update_but_not_fixed_weight_readout(self):
        torch.manual_seed(91)
        model = NeuralPlasticAssociator(vocab_size=4, hidden_size=3)
        fast = torch.zeros_like(model.slow_weights)
        first = model.query(0, fast)
        second = model.query(0, fast)
        self.assertTrue(torch.equal(first, second))
        key = 1
        value = 2
        _, _, zero_stats = model.observe(key, value, fast, torch.zeros((1, 3)))
        _, _, nonzero_stats = model.observe(key, value, fast, torch.ones((1, 3)))
        self.assertNotEqual(float(zero_stats["gate"].detach()),
                            float(nonzero_stats["gate"].detach()))
        self.assertNotEqual(float(zero_stats["learning_rate"].detach()),
                            float(nonzero_stats["learning_rate"].detach()))
        self.assertNotEqual(float(zero_stats["magnitude"].detach()),
                            float(nonzero_stats["magnitude"].detach()))
        self.assertFalse(torch.equal(zero_stats["scope"], nonzero_stats["scope"]))
        self.assertTrue(torch.equal(fast, torch.zeros_like(fast)))

    def test_meta_training_updates_slow_plasticity_and_personality_parameters(self):
        torch.manual_seed(29)
        model = NeuralPlasticAssociator(vocab_size=4, hidden_size=5)
        episodes = [generate_association_episode(seed=i, vocab_size=4, num_pairs=2)
                    for i in range(10, 18)]
        before = {name: param.detach().clone() for name, param in model.named_parameters()}
        losses = meta_train(model, episodes, epochs=2, seed=31)
        self.assertTrue(all(torch.isfinite(torch.tensor(losses))))
        for name in ("slow_weights", "plasticity", "personality",
                     "update_controller.2.weight", "state_cell.weight_ih"):
            self.assertFalse(torch.equal(before[name], dict(model.named_parameters())[name]))

    def test_episode_generation_is_reproducible_and_distractors_use_valid_symbols(self):
        first = generate_association_episode(seed=44, vocab_size=5, num_pairs=3,
                                             distractor_count=4)
        second = generate_association_episode(seed=44, vocab_size=5, num_pairs=3,
                                              distractor_count=4)
        self.assertEqual(first, second)
        self.assertTrue(all(0 <= key < 5 and 0 <= value < 5
                            for key, value in first.distractors))

    def test_learning_history_changes_output_with_same_query_and_fixed_rng(self):
        torch.manual_seed(53)
        model = NeuralPlasticAssociator(vocab_size=4, hidden_size=5)
        train = [generate_association_episode(seed=100 + i, vocab_size=4, num_pairs=2)
                 for i in range(12)]
        meta_train(model, train, epochs=2, seed=54)
        target_episode = generate_association_episode(seed=998, vocab_size=4, num_pairs=2)
        same_key_different_label = type(target_episode)(
            pairs=((target_episode.query_key, (target_episode.query_value + 1) % 4),),
            distractors=(), query_key=target_episode.query_key,
            query_value=target_episode.query_value, seed=target_episode.seed,
        )
        with torch.no_grad():
            first, _ = run_episode(model, target_episode)
            second, _ = run_episode(model, same_key_different_label)
        self.assertFalse(torch.equal(first, second))


if __name__ == "__main__":
    unittest.main()
