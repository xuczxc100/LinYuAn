import json
import unittest

from lyacore.neural.profile_transfer import (
    generate_profile_feedback_task,
    profile_weighted_target,
    run_profile_transfer_seed,
    summarize_profile_transfer_runs,
)


TRAIN_PROFILES = (
    (0.8, 0.1, 0.1), (0.1, 0.8, 0.1), (0.1, 0.1, 0.8),
)


class ProfileTransferTests(unittest.TestCase):
    def test_seed_aggregator_rejects_non_protocol_cohort(self):
        with self.assertRaisesRegex(ValueError, "seeds 4900-4919"):
            summarize_profile_transfer_runs(
                [{"seed": seed, "per_profile": [{}, {}, {}]}
                 for seed in range(20)], draws=10)

    def test_seed_aggregator_uses_seed_level_factorial_contrasts(self):
        condition_accuracy = {"full": 0.7}
        factors = ("affect", "motivation", "personality")
        condition_accuracy.update({f"{factor}_off": 0.6 for factor in factors})
        for index, left in enumerate(factors):
            for right in factors[index + 1:]:
                condition_accuracy[f"{left}_and_{right}_off"] = 0.6
        condition_accuracy["affect_and_motivation_and_personality_off"] = 0.6
        runs = []
        for seed in range(4900, 4920):
            profiles = []
            for profile, weights in zip(
                ((0.45, 0.45, 0.10), (0.10, 0.45, 0.45), (0.45, 0.10, 0.45)),
                (([0.2, 0.3, 0.5], [0.3, 0.3, 0.4]),
                 ([0.3, 0.2, 0.5], [0.3, 0.3, 0.4]),
                 ([0.2, 0.4, 0.4], [0.3, 0.3, 0.4])),
            ):
                metrics = {name: {"accuracy": value}
                           for name, value in condition_accuracy.items()}
                metrics["profile_blind"] = {"accuracy": 0.4}
                profiles.append({"profile": list(profile), "conditions": metrics,
                                 "full_module_weights": [weights[0]],
                                 "profile_permuted_module_weights": [weights[1]]})
            runs.append({"seed": seed, "configuration": {"vocab_size": 8},
                         "per_profile": profiles,
                         "paired_profile_effects": [{
                             "module_weight_tv_vs_profile_0": [0.1, 0.15],
                             "probability_tv_vs_profile_0": [0.1, 0.15],
                             "permuted_module_weight_tv_vs_profile_0": [0.02, 0.03],
                             "permuted_probability_tv_vs_profile_0": [0.02, 0.03],
                         }],
                         "profile_intervention": {"rows": [{"profiles": [
                             {"module_weight_tv_vs_permuted": 0.1,
                              "probability_tv_vs_permuted": 0.1,
                              "correct_prediction": 1,
                              "permuted_prediction": 0,
                              "target_scored_after_inference": 1}
                             for _ in range(3)]}]},
                         "history_probe": {"probability_tv": 0.2,
                                           "identical_history_repeat_exact": True}})
        summary = summarize_profile_transfer_runs(runs, draws=100)
        self.assertAlmostEqual(
            summary["pairwise_factorial_interactions"]["affect_x_motivation"]["mean"],
            0.1,
        )
        self.assertTrue(summary["pairwise_factorial_interactions"][
            "affect_x_motivation"]["supported"])
        self.assertTrue(summary["same_query_different_history"]["passed"])
        self.assertTrue(summary["dynamic_personality"]["passed"])
        self.assertTrue(summary["dynamic_personality"][
            "accuracy_correct_minus_permuted_profile"]["supported"])

    def test_seed_run_trains_and_evaluates_disjoint_paired_profiles(self):
        result = run_profile_transfer_seed(
            seed=7, train_task_count=6, demonstration_count=1,
            train_query_count=1, evaluation_count=2, epochs=1,
            vocab_size=4, num_pairs=2, hidden_size=3,
        )
        json.dumps(result, sort_keys=True, allow_nan=False)
        from scripts.run_m3_confirmatory_v3 import replay_run
        config = {
            "train_task_count": 6, "demonstration_count": 1,
            "train_query_count": 1, "evaluation_count": 2,
            "epochs": 1, "learning_rate": 0.01,
            "vocab_size": 4, "num_pairs": 2, "hidden_size": 3,
        }
        replay_run("B", 7, result, config=config)
        self.assertNotEqual(result["initial_state_dict_sha256"],
                            result["trained_state_dict_sha256"])
        self.assertEqual(len(result["per_profile"]), 3)
        self.assertEqual(len(result["paired_profile_effects"]), 2)
        self.assertFalse(set(result["training_episode_seeds"]) &
                         set(result["heldout_episode_seeds"]))
        self.assertEqual(len(result["meta_training_loss_components_by_epoch"]), 1)
        self.assertIn("majority_profile_target_baseline", result)
        self.assertIn("fixed_event_weights", result["per_profile"][0]["conditions"])
        self.assertIn("profile_permuted", result["per_profile"][0]["conditions"])
        self.assertIn("profile_permuted_probabilities", result["per_profile"][0])
        self.assertIn("permuted_module_weight_tv_vs_profile_0",
                      result["paired_profile_effects"][0])
        support_updates = result["per_profile"][0]["support_fast_weight_updates"]
        self.assertEqual(len(support_updates), 1)
        self.assertEqual(len(support_updates[0]), 4)
        self.assertIn("history_a_support_fast_weight_updates", result["history_probe"])
        intervention = result["profile_intervention"]
        self.assertEqual(len(intervention["support_seeds"]), 1)
        self.assertEqual(len(intervention["rows"]), 2)
        for row in intervention["rows"]:
            self.assertEqual(len({tuple(profile["observable_stream"])
                                  for profile in row["profiles"]}), 1)
            self.assertEqual(len({tuple(profile["support_feedback_targets"])
                                  for profile in row["profiles"]}), 1)
            self.assertEqual(len(row["profiles"]), 3)
            self.assertIn("module_weight_tv_vs_permuted", row["profiles"][0])

    def test_profile_weighting_selects_expert_outputs_without_rule_branch(self):
        stream = (((0, 1),), ((0, 3), (0, 2)), 0)
        self.assertEqual(profile_weighted_target(*stream, TRAIN_PROFILES[0]), 1)
        self.assertEqual(profile_weighted_target(*stream, TRAIN_PROFILES[1]), 2)
        self.assertEqual(profile_weighted_target(*stream, TRAIN_PROFILES[2]), 3)

    def test_profile_tasks_pair_the_same_stream_but_change_only_target_context(self):
        used = set()
        tasks = [
            generate_profile_feedback_task(
                seed_start=49000, profile=profile, validation_profiles=TRAIN_PROFILES,
                vocab_size=8, num_pairs=4, demonstration_count=2,
                evaluation_count=3, used_signatures=used,
            )
            for profile in TRAIN_PROFILES
        ]
        for episode_index in range(5):
            episodes = [task.demonstrations + task.evaluation for task in tasks]
            paired = [episodes[profile_index][episode_index]
                      for profile_index in range(len(TRAIN_PROFILES))]
            self.assertTrue(all((item.pairs, item.distractors, item.query_key)
                                == (paired[0].pairs, paired[0].distractors,
                                    paired[0].query_key)
                                for item in paired[1:]))
        targets = [task.evaluation[0].query_value for task in tasks]
        self.assertEqual(len(set(targets)), 3)


if __name__ == "__main__":
    unittest.main()
