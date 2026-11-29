import unittest
import json
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

generate_rule_feedback_task: Any = None
generate_disjoint_rule_feedback_task: Any = None
parameter_group_evolution: Any = None
run_feedback_transfer_experiment: Any = None
summarize_feedback_transfer_runs: Any = None
run_feedback_task: Any = None
NeuralPlasticAssociator: Any = None
torch: Any

try:
    import torch
except ModuleNotFoundError:
    torch = None

if torch is not None:
    from lyacore.neural.feedback_transfer import (
        generate_rule_feedback_task,
        generate_disjoint_rule_feedback_task,
        parameter_group_evolution,
        run_feedback_transfer_experiment,
        summarize_feedback_transfer_runs,
    )
    from lyacore.neural.plasticity import NeuralPlasticAssociator, run_feedback_task


@unittest.skipIf(torch is None, "PyTorch optional dependency is not installed")
class FeedbackTransferTests(unittest.TestCase):
    def test_parameter_group_delta_uses_tensor_distance_not_norm_difference(self):
        model = NeuralPlasticAssociator(vocab_size=6, hidden_size=5)
        before = {name: parameter.detach().clone()
                  for name, parameter in model.named_parameters()}
        parameter = dict(model.named_parameters())["feedback_cell.weight_ih"]
        with torch.no_grad():
            parameter.view(-1)[0].add_(0.1)
        result = parameter_group_evolution(model, before)
        feedback = result["task_feedback_network"]
        self.assertAlmostEqual(feedback["parameter_delta_l2"], 0.1, places=5)
        self.assertNotAlmostEqual(feedback["norm_change_l2"], 0.1, places=5)

    def test_confirmation_journal_rejects_source_mismatch(self):
        from lyacore.neural.confirmation_journal import (
            load_completed_runs,
            protocol_digest,
        )

        protocol = {"seeds": [3600], "settings": {"epochs": 1}}
        expected_sources = {"model.py": "source-A"}
        old_digest = protocol_digest(protocol, expected_sources)
        with TemporaryDirectory() as directory:
            journal = Path(directory) / "run.jsonl"
            journal.write_text(json.dumps({
                "seed": 3600,
                "protocol_sha256": old_digest,
                "source_sha256": {"model.py": "source-B"},
                "run": {"score": 1},
            }) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "source hash mismatch"):
                load_completed_runs(journal, [3600], old_digest, expected_sources)

    def test_confirmation_protocol_digest_binds_source_hashes(self):
        from lyacore.neural.confirmation_journal import protocol_digest

        protocol = {"seeds": [3600], "settings": {"epochs": 1}}
        self.assertNotEqual(
            protocol_digest(protocol, {"model.py": "source-A"}),
            protocol_digest(protocol, {"model.py": "source-B"}),
        )

    def test_disjoint_generator_skips_cross_rule_observable_collision(self):
        first = generate_rule_feedback_task(
            seed=7, rule="first_write", vocab_size=8, num_pairs=4,
            demonstration_count=1, evaluation_count=1,
        )
        occupied = set()
        episode = first.demonstrations[0]
        signature = (episode.pairs, episode.distractors, episode.query_key)
        occupied.add(signature)
        transferred = generate_disjoint_rule_feedback_task(
            seed_start=episode.seed, rule="latest_write", vocab_size=8,
            num_pairs=4, demonstration_count=1, evaluation_count=1,
            used_signatures=occupied,
        )
        generated = transferred.demonstrations[0]
        self.assertNotEqual(generated.seed, episode.seed)
        self.assertNotIn((generated.pairs, generated.distractors,
                          generated.query_key), {signature})

    def test_task_rules_are_deterministic_and_targets_are_observable(self):
        for rule in ("first_write", "max_value", "latest_write"):
            first = generate_rule_feedback_task(
                seed=7, rule=rule, vocab_size=8, num_pairs=4,
                demonstration_count=3, evaluation_count=4,
            )
            second = generate_rule_feedback_task(
                seed=7, rule=rule, vocab_size=8, num_pairs=4,
                demonstration_count=3, evaluation_count=4,
            )
            self.assertEqual(first, second)
            for episode in (*first.demonstrations, *first.evaluation):
                writes = [value for key, value in episode.pairs
                          if key == episode.query_key]
                writes += [value for key, value in episode.distractors
                           if key == episode.query_key]
                if rule == "first_write":
                    self.assertEqual(episode.query_value, episode.pairs[
                        next(i for i, pair in enumerate(episode.pairs)
                             if pair[0] == episode.query_key)][1])
                elif rule == "max_value":
                    self.assertEqual(episode.query_value, max(writes))
                else:
                    self.assertEqual(episode.query_value, writes[-1])

    def test_heldout_latest_write_experiment_is_paired_and_reproducible(self):
        config = dict(seed=13, train_task_count=4, demonstration_count=3,
                      train_query_count=3, evaluation_count=5, epochs=2,
                      vocab_size=6, num_pairs=3, hidden_size=5)
        first = run_feedback_transfer_experiment(**config)
        second = run_feedback_transfer_experiment(**config)
        self.assertEqual(first, second)
        self.assertEqual(first["heldout_task_family"], "latest_write")
        self.assertEqual(first["conditions"]["full"]["total"], 5)
        self.assertEqual(first["conditions"]["feedback_off"]["total"], 5)
        self.assertIn("majority_label_baseline", first)
        self.assertEqual(first["majority_label_baseline"]["total"], 5)
        self.assertLess(first["train_seed_range"][1],
                        first["evaluation_seed_range"][0])
        self.assertEqual(first["evaluation_episode_seeds"],
                         sorted(set(first["evaluation_episode_seeds"])))
        self.assertEqual(len(first["trained_state_dict_sha256"]), 64)
        self.assertEqual(len(first["initial_state_dict_sha256"]), 64)
        self.assertTrue(first["initial_state_dict"])
        self.assertTrue(first["trained_state_dict"])
        self.assertNotEqual(first["initial_state_dict_sha256"],
                            first["trained_state_dict_sha256"])
        self.assertNotIn("exploratory feasibility pilot only", first["interpretation"])
        self.assertIn("frozen cohort aggregator", first["interpretation"])
        self.assertEqual(
            len(first["meta_training_loss_components_by_epoch"]),
            len(first["meta_training_loss_by_epoch"]),
        )
        self.assertTrue(all("parameter_delta_l2" in group
                            for group in first["parameter_group_weight_evolution"].values()))
        summary = summarize_feedback_transfer_runs([first], draws=100)
        self.assertFalse(summary["overall_gate_passed"])
        self.assertFalse(summary["gates"]["feedback_contribution"]["passed"])
        self.assertEqual(summary["seed_count"], 1)

    def test_evaluation_answers_are_not_used_as_model_inputs(self):
        task = generate_rule_feedback_task(
            seed=51, rule="latest_write", vocab_size=6, num_pairs=3,
            demonstration_count=2, evaluation_count=3,
        )
        altered = replace(task, evaluation=tuple(
            replace(episode, query_value=(episode.query_value + 1) % 6)
            for episode in task.evaluation
        ))
        torch.manual_seed(52)
        model = NeuralPlasticAssociator(vocab_size=6, hidden_size=5)
        predicted, _ = run_feedback_task(model, task)
        altered_predicted, _ = run_feedback_task(model, altered)
        self.assertEqual([value.detach().tolist() for value in predicted],
                         [value.detach().tolist() for value in altered_predicted])


if __name__ == "__main__":
    unittest.main()
