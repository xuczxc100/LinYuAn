import unittest
from unittest.mock import patch

try:
    import torch
except ModuleNotFoundError:
    torch = None

if torch is not None:
    from lyacore.benchmarks.delayed_association import Episode, generate_episode
    from lyacore.neural.associative_rnn import (
        AssociativeGRU,
        encode_episode,
        evaluate_model,
        run_experiment,
        train_model,
    )


@unittest.skipIf(torch is None, "PyTorch optional dependency is not installed")
class AssociativeGRUTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(123)
        self.vocab_size = 4
        self.episode = generate_episode(
            seed=19, vocab_size=self.vocab_size, num_pairs=2, delay=2, symbol_offset=100
        )

    def test_encoder_emits_typed_sequence_and_target_index(self):
        sequence, target_index = encode_episode(self.episode, self.vocab_size)
        self.assertEqual(sequence.shape[0], len(self.episode.events))
        self.assertEqual(sequence.shape[1], 3 + 2 * self.vocab_size)
        self.assertEqual(sequence.dtype, torch.float32)
        self.assertEqual(target_index, self.episode.target - (self.episode.symbol_offset + self.vocab_size))

    def test_encoder_rejects_episodes_without_a_final_query(self):
        malformed = Episode(
            events=self.episode.events[:-1],
            target=self.episode.target,
            delay=self.episode.delay,
            value_candidates=self.episode.value_candidates,
            symbol_offset=self.episode.symbol_offset,
        )
        with self.assertRaisesRegex(ValueError, "one final query"):
            encode_episode(malformed, self.vocab_size)

    def test_encoder_rejects_target_inconsistent_with_episode_memory(self):
        wrong_target = next(value for value in self.episode.value_candidates if value != self.episode.target)
        malformed = Episode(
            events=self.episode.events,
            target=wrong_target,
            delay=self.episode.delay,
            value_candidates=self.episode.value_candidates,
            symbol_offset=self.episode.symbol_offset,
        )
        with self.assertRaisesRegex(ValueError, "does not match"):
            encode_episode(malformed, self.vocab_size)

    def test_model_returns_one_logit_per_candidate(self):
        sequence, _ = encode_episode(self.episode, self.vocab_size)
        model = AssociativeGRU(input_size=sequence.shape[1], hidden_size=12, num_values=self.vocab_size)
        logits = model(sequence)
        self.assertEqual(tuple(logits.shape), (self.vocab_size,))
        self.assertTrue(bool(torch.isfinite(logits).all()))

    def test_training_updates_parameters_and_reports_finite_loss(self):
        episodes = [
            generate_episode(seed=seed, vocab_size=self.vocab_size, num_pairs=2,
                             delay=seed % 3, symbol_offset=100)
            for seed in range(10, 16)
        ]
        model = AssociativeGRU(input_size=3 + 2 * self.vocab_size,
                               hidden_size=12, num_values=self.vocab_size)
        before = [parameter.detach().clone() for parameter in model.parameters()]
        history = train_model(model, episodes, vocab_size=self.vocab_size, epochs=1)
        self.assertEqual(len(history), 1)
        self.assertTrue(torch.isfinite(torch.tensor(history)).all())
        self.assertTrue(any(not torch.equal(old, new) for old, new in zip(before, model.parameters())))

    def test_evaluation_is_deterministic_and_uses_valid_candidate(self):
        episodes = [
            generate_episode(seed=seed, vocab_size=self.vocab_size, num_pairs=2,
                             delay=seed % 3, symbol_offset=100)
            for seed in range(20, 26)
        ]
        model = AssociativeGRU(input_size=3 + 2 * self.vocab_size,
                               hidden_size=12, num_values=self.vocab_size)
        first = evaluate_model(model, episodes, vocab_size=self.vocab_size)
        second = evaluate_model(model, episodes, vocab_size=self.vocab_size)
        self.assertEqual(first, second)
        self.assertEqual(first.total, len(episodes))
        self.assertTrue(0.0 <= first.accuracy <= 1.0)

    def test_run_experiment_rejects_negative_seed(self):
        with self.assertRaisesRegex(ValueError, "seed must be non-negative"):
            run_experiment(
                train_count=1,
                test_count=1,
                vocab_size=2,
                num_pairs=1,
                max_delay=0,
                hidden_size=2,
                epochs=1,
                seed=-1,
                device_name="cpu",
            )

    def test_run_experiment_produces_split_metrics_and_loss_history(self):
        with patch.dict("os.environ", {"LYACORE_REVISION": "test-sha"}):
            report = run_experiment(
                train_count=4,
                test_count=4,
                vocab_size=3,
                num_pairs=2,
                max_delay=1,
                hidden_size=4,
                epochs=1,
                seed=8,
                device_name="cpu",
            )
        self.assertEqual(report["code_revision"], "test-sha")
        self.assertEqual(report["split"], "non-overlapping episode seed ranges per run; shared symbol vocabulary")
        self.assertEqual(report["train_seed_range"], [64, 67])
        self.assertEqual(report["test_seed_range"], [68, 71])
        next_report = run_experiment(
            train_count=4,
            test_count=4,
            vocab_size=3,
            num_pairs=2,
            max_delay=1,
            hidden_size=4,
            epochs=1,
            seed=9,
            device_name="cpu",
        )
        self.assertEqual(next_report["train_seed_range"], [72, 75])
        self.assertEqual(next_report["test_seed_range"], [76, 79])
        self.assertLess(report["test_seed_range"][1], next_report["train_seed_range"][0])
        self.assertTrue(
            set(range(report["train_seed_range"][0], report["train_seed_range"][1] + 1))
            .isdisjoint(range(next_report["train_seed_range"][0], next_report["train_seed_range"][1] + 1))
        )
        self.assertTrue(
            set(range(report["test_seed_range"][0], report["test_seed_range"][1] + 1))
            .isdisjoint(range(next_report["test_seed_range"][0], next_report["test_seed_range"][1] + 1))
        )
        self.assertEqual(report["device"], "cpu")
        self.assertEqual(report["results"]["trained_gru"]["total"], 4)
        self.assertEqual(len(report["loss_history"]), 1)


if __name__ == "__main__":
    unittest.main()
