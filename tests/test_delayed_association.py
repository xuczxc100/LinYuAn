import unittest

from lyacore.benchmarks.delayed_association import (
    evaluate_policy,
    explicit_memory_policy,
    generate_episode,
    random_policy,
    run_baselines,
)


class DelayedAssociationTests(unittest.TestCase):
    def test_seeded_episode_is_reproducible_and_query_matches_write(self):
        first = generate_episode(seed=11, vocab_size=8, num_pairs=4, delay=3, symbol_offset=100)
        second = generate_episode(seed=11, vocab_size=8, num_pairs=4, delay=3, symbol_offset=100)
        self.assertEqual(first, second)
        query = first.events[-1]
        self.assertEqual(query.kind, "query")
        matching_writes = [event for event in first.events if event.kind == "write" and event.key == query.key]
        self.assertEqual(len(matching_writes), 1)
        self.assertEqual(first.target, matching_writes[0].value)

    def test_generated_delay_contains_competing_non_target_associations(self):
        episode = generate_episode(seed=21, vocab_size=8, num_pairs=4, delay=5)
        query_key = episode.events[-1].key
        distractors = [event for event in episode.events if event.kind == "distractor"]
        self.assertEqual(len(distractors), 5)
        self.assertTrue(all(event.key is not None and event.value is not None for event in distractors))
        self.assertTrue(all(event.key != query_key for event in distractors))

    def test_single_pair_distractors_stay_inside_key_vocabulary(self):
        episode = generate_episode(seed=22, vocab_size=4, num_pairs=1, delay=3)
        key_range = set(range(4))
        query_key = episode.events[-1].key
        distractors = [event for event in episode.events if event.kind == "distractor"]
        self.assertEqual(len(distractors), 3)
        self.assertTrue(all(event.key in key_range for event in distractors))
        self.assertTrue(all(event.key != query_key for event in distractors))

    def test_single_symbol_vocabulary_rejects_impossible_distractor_task(self):
        with self.assertRaisesRegex(ValueError, "distractor"):
            generate_episode(seed=23, vocab_size=1, num_pairs=1, delay=1)

    def test_explicit_memory_solves_shifted_symbol_ranges(self):
        episodes = [
            generate_episode(seed=seed, vocab_size=12, num_pairs=6, delay=seed % 7, symbol_offset=500)
            for seed in range(30)
        ]
        result = evaluate_policy(explicit_memory_policy, episodes)
        self.assertEqual(result.accuracy, 1.0)
        self.assertEqual(result.total, len(episodes))

    def test_random_policy_is_reproducible_and_reports_delay_buckets(self):
        episodes = [
            generate_episode(seed=seed, vocab_size=8, num_pairs=4, delay=seed % 3)
            for seed in range(12)
        ]
        first = evaluate_policy(random_policy, episodes, seed=99)
        second = evaluate_policy(random_policy, episodes, seed=99)
        self.assertEqual(first, second)
        self.assertEqual(first.total, 12)
        self.assertEqual(set(first.by_delay), {0, 1, 2})
        self.assertTrue(0.0 <= first.accuracy <= 1.0)

    def test_baseline_report_labels_offset_without_claiming_a_split(self):
        report = run_baselines(
            episodes=2, vocab_size=4, num_pairs=2, max_delay=1, seed=7, symbol_offset=500
        )
        self.assertEqual(report["symbol_offset"], 500)
        self.assertNotIn("test_symbol_offset", report)
        self.assertIn("no train/test split", report["claim_boundary"])

    def test_generator_rejects_impossible_or_invalid_configuration(self):
        with self.assertRaises(ValueError):
            generate_episode(seed=1, vocab_size=3, num_pairs=4, delay=0)
        with self.assertRaises(ValueError):
            generate_episode(seed=1, vocab_size=3, num_pairs=1, delay=-1)
        with self.assertRaises(ValueError):
            run_baselines(episodes=1, vocab_size=0, num_pairs=1, max_delay=0, seed=1, symbol_offset=0)
        with self.assertRaises(ValueError):
            run_baselines(episodes=1, vocab_size=3, num_pairs=0, max_delay=0, seed=1, symbol_offset=0)
        with self.assertRaises(ValueError):
            run_baselines(episodes=1, vocab_size=3, num_pairs=1, max_delay=0, seed=1, symbol_offset=-1)
        with self.assertRaisesRegex(ValueError, "distractor"):
            run_baselines(episodes=1, vocab_size=1, num_pairs=1, max_delay=3, seed=1, symbol_offset=0)


if __name__ == "__main__":
    unittest.main()
