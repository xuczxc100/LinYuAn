import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

torch: Any
NeuralPlasticAssociator: Any = None
generate_association_episode: Any = None
generate_latest_write_episode: Any = None
meta_train: Any = None
run_episode: Any = None
run_experiment: Any = None
run_task_family_experiment: Any = None
summarize_task_family_runs: Any = None
FeedbackTask: Any = None
meta_train_feedback_tasks: Any = None
run_feedback_task: Any = None
save_plasticity_checkpoint: Any = None
load_plasticity_checkpoint: Any = None
try:
    import torch
except ModuleNotFoundError:
    torch = None

if torch is not None:
    from lyacore.neural.plasticity import (
        NeuralPlasticAssociator,
        generate_association_episode,
        generate_latest_write_episode,
        meta_train,
        run_episode,
        run_experiment,
        run_task_family_experiment,
        summarize_task_family_runs,
        FeedbackTask,
        meta_train_feedback_tasks,
        run_feedback_task,
        save_plasticity_checkpoint,
        load_plasticity_checkpoint,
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
        self.assertGreater(float(stats["learning_progress"].detach()), 0.0)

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
                     "affect_cell.weight_ih", "motivation_cell.weight_ih",
                     "motivation_module_gate.weight",
                     "cognitive_module_gate.2.weight",
                     "update_controller.2.weight", "state_cell.weight_ih"):
            self.assertFalse(torch.equal(before[name], dict(model.named_parameters())[name]))

    def test_personality_dynamically_weights_cognitive_modules_and_final_decision(self):
        torch.manual_seed(217)
        model = NeuralPlasticAssociator(vocab_size=4, hidden_size=5)
        fast, hidden = model.begin_episode()
        fast, hidden, stats = model.observe(1, 2, fast, hidden,
                                            reveal_event_type=False)
        with torch.no_grad():
            logits_a, trace_a = model.decide(
                1, fast, hidden, stats["affect_state"], stats["motivation_state"])
            original = model.personality.detach().clone()
            model.personality.copy_(original + torch.tensor([4.0, -4.0, 2.0]))
            logits_b, trace_b = model.decide(
                1, fast, hidden, stats["affect_state"], stats["motivation_state"])
        self.assertEqual(tuple(trace_a["module_weights"].shape), (3,))
        self.assertAlmostEqual(float(trace_a["module_weights"].sum()), 1.0, places=6)
        self.assertFalse(torch.equal(trace_a["module_weights"], trace_b["module_weights"]))
        self.assertFalse(torch.equal(logits_a, logits_b))
        self.assertIn("slow_prior", trace_a["module_logits"])
        self.assertIn("episodic_fast_memory", trace_a["module_logits"])
        self.assertIn("recurrent_cognition", trace_a["module_logits"])

    def test_feedback_event_updates_core_task_state_used_by_decision(self):
        torch.manual_seed(229)
        model = NeuralPlasticAssociator(vocab_size=4, hidden_size=5)
        episode = generate_association_episode(seed=230, vocab_size=4, num_pairs=2,
                                               distractor_count=2)
        logits, _ = run_episode(model, episode, learning=True,
                                reveal_event_type=False)
        task_state = model.begin_task()
        updated_task_state = model.observe_feedback(
            task_state, episode.query_key, logits, episode.query_value)
        self.assertFalse(torch.equal(task_state, updated_task_state))
        fast, hidden = model.begin_episode()
        affect = torch.zeros(2)
        motivation = torch.zeros(3)
        with torch.no_grad():
            ordinary, _ = model.decide(episode.query_key, fast, hidden,
                                       affect, motivation)
            adapted, _ = model.decide(episode.query_key, fast, hidden,
                                      affect, motivation,
                                      task_state=updated_task_state)
        self.assertFalse(torch.equal(ordinary, adapted))
        self.assertTrue(any(name.startswith("feedback_cell.")
                            for name, _ in model.named_parameters()))

    def test_feedback_meta_training_updates_feedback_network_parameters(self):
        torch.manual_seed(231)
        model = NeuralPlasticAssociator(vocab_size=4, hidden_size=5)
        make_episode = lambda seed: generate_association_episode(
            seed=seed, vocab_size=4, num_pairs=2, distractor_count=2)
        tasks = [FeedbackTask(
            demonstrations=tuple(make_episode(seed) for seed in range(base, base + 3)),
            evaluation=tuple(make_episode(seed) for seed in range(base + 3, base + 6)),
        ) for base in (1000, 1010)]
        before = {name: parameter.detach().clone()
                  for name, parameter in model.named_parameters()
                  if name.startswith("feedback_cell.")}
        losses = meta_train_feedback_tasks(model, tasks, epochs=2, seed=232)
        after = dict(model.named_parameters())
        self.assertEqual(len(losses), 2)
        self.assertTrue(all(torch.isfinite(torch.tensor(losses))))
        self.assertTrue(any(not torch.equal(before[name], after[name].detach())
                            for name in before))
        predictions, traces = run_feedback_task(model, tasks[0])
        self.assertEqual(len(predictions), len(tasks[0].evaluation))
        self.assertEqual(tuple(traces[-1]["task_state"].shape), (5,))

    def test_motivation_shapes_core_module_gate_instead_of_bypassing_decision(self):
        torch.manual_seed(223)
        model = NeuralPlasticAssociator(vocab_size=4, hidden_size=5)
        fast, hidden = model.begin_episode()
        affect = torch.zeros(2)
        motivation = torch.tensor([1.0, 0.0, 0.0])
        with torch.no_grad():
            for layer in model.cognitive_module_gate:
                if isinstance(layer, torch.nn.Linear):
                    layer.weight.zero_()
                    layer.bias.zero_()
            model.motivation_module_gate.weight.copy_(torch.tensor([
                [3.0, 0.0, 0.0], [-3.0, 0.0, 0.0], [0.0, 0.0, 0.0],
            ]))
            model.motivation_module_gate.bias.zero_()
            model.slow_weights[1, 0] = 2.0
            logits, trace = model.decide(1, fast, hidden, affect, motivation)
            no_motivation_logits, no_motivation_trace = model.decide(
                1, fast, hidden, affect, motivation, ablate={"motivation"})
        self.assertFalse(torch.equal(trace["module_weights"],
                                     no_motivation_trace["module_weights"]))
        self.assertFalse(torch.equal(logits, no_motivation_logits))
        self.assertEqual(tuple(trace["motivation_module_bias"].shape), (3,))
        cognitive_logits = torch.stack(list(trace["module_logits"].values()))
        expected = (trace["module_weights"].unsqueeze(-1) * cognitive_logits).sum(dim=0)
        self.assertTrue(torch.allclose(logits, torch.log_softmax(expected, dim=-1)))
        self.assertTrue(torch.equal(no_motivation_trace["motivation_module_bias"],
                                    torch.zeros(3)))

    def test_affect_motivation_personality_and_coupling_ablations_are_explicit(self):
        torch.manual_seed(218)
        model = NeuralPlasticAssociator(vocab_size=4, hidden_size=5)
        train = [generate_association_episode(seed=900 + i, vocab_size=4,
                                              num_pairs=2, distractor_count=i % 3)
                 for i in range(12)]
        meta_train(model, train, epochs=2, reveal_event_type=False,
                   gate_loss_weight=0.0, seed=219)
        fast, hidden = model.begin_episode()
        fast, hidden, stats = model.observe(1, 2, fast, hidden,
                                            reveal_event_type=False)
        with torch.no_grad():
            full, _ = model.decide(1, fast, hidden, stats["affect_state"],
                                   stats["motivation_state"])
            no_affect, _ = model.decide(1, fast, hidden, stats["affect_state"],
                                        stats["motivation_state"], ablate={"affect"})
            no_motivation, _ = model.decide(1, fast, hidden, stats["affect_state"],
                                            stats["motivation_state"], ablate={"motivation"})
            no_personality, _ = model.decide(1, fast, hidden, stats["affect_state"],
                                             stats["motivation_state"], ablate={"personality"})
            no_coupling, _ = model.decide(1, fast, hidden, stats["affect_state"],
                                          stats["motivation_state"], ablate={"coupling"})
        self.assertFalse(torch.equal(full, no_affect))
        self.assertFalse(torch.equal(full, no_motivation))
        self.assertFalse(torch.equal(full, no_personality))
        self.assertFalse(torch.equal(full, no_coupling))

    def test_affect_motivation_and_personality_are_bidirectionally_coupled(self):
        torch.manual_seed(220)
        model = NeuralPlasticAssociator(vocab_size=4, hidden_size=5)
        fast, hidden = model.begin_episode()
        affect = torch.zeros(2)
        motivation = torch.zeros(3)
        _, _, baseline = model.observe(1, 2, fast, hidden, reveal_event_type=False,
                                       affect_state=affect,
                                       motivation_state=motivation)
        _, _, changed_motivation = model.observe(
            1, 2, fast, hidden, reveal_event_type=False,
            affect_state=affect, motivation_state=torch.ones(3))
        _, _, changed_affect = model.observe(
            1, 2, fast, hidden, reveal_event_type=False,
            affect_state=torch.ones(2), motivation_state=motivation)
        with torch.no_grad():
            model.personality.copy_(torch.tensor([1.0, -0.5, 0.75]))
        _, _, changed_personality = model.observe(
            1, 2, fast, hidden, reveal_event_type=False,
            affect_state=affect, motivation_state=motivation)
        self.assertFalse(torch.equal(baseline["affect_state"],
                                     changed_motivation["affect_state"]))
        self.assertFalse(torch.equal(baseline["motivation_state"],
                                     changed_affect["motivation_state"]))
        self.assertFalse(torch.equal(baseline["affect_state"],
                                     changed_personality["affect_state"]))
        self.assertFalse(torch.equal(baseline["motivation_state"],
                                     changed_personality["motivation_state"]))

    def test_continuous_modulation_state_changes_controller_without_event_labels(self):
        torch.manual_seed(112)
        model = NeuralPlasticAssociator(vocab_size=4, hidden_size=5)
        fast, hidden = model.begin_episode()
        state_a = torch.zeros(2)
        state_b = torch.ones(2)
        _, _, stats_a = model.observe(1, 2, fast, hidden, reveal_event_type=False,
                                      affect_state=state_a)
        _, _, stats_b = model.observe(1, 2, fast, hidden, reveal_event_type=False,
                                      affect_state=state_b)
        self.assertEqual(tuple(stats_a["affect_state"].shape), (2,))
        self.assertFalse(torch.equal(stats_a["affect_state"], stats_b["affect_state"]))
        self.assertNotEqual(float(stats_a["gate"].detach()), float(stats_b["gate"].detach()))

    def test_modulation_ablation_removes_dynamic_state_effect_on_update_gate(self):
        torch.manual_seed(113)
        model = NeuralPlasticAssociator(vocab_size=4, hidden_size=5,
                                        modulation_enabled=False)
        fast, hidden = model.begin_episode()
        _, _, stats_a = model.observe(1, 2, fast, hidden, reveal_event_type=False,
                                      affect_state=torch.zeros(2))
        _, _, stats_b = model.observe(1, 2, fast, hidden, reveal_event_type=False,
                                      affect_state=torch.ones(2))
        self.assertTrue(torch.equal(stats_a["gate"], stats_b["gate"]))
        _, _, hidden_stats_a = model.observe(1, 2, fast, torch.zeros_like(hidden),
                                             reveal_event_type=False,
                                             affect_state=torch.zeros(2))
        _, _, hidden_stats_b = model.observe(1, 2, fast, torch.ones_like(hidden),
                                             reveal_event_type=False,
                                             affect_state=torch.zeros(2))
        self.assertTrue(torch.equal(hidden_stats_a["gate"], hidden_stats_b["gate"]))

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

    def test_unlabeled_run_hides_event_type_and_trains_from_task_outcome(self):
        torch.manual_seed(71)
        model = NeuralPlasticAssociator(vocab_size=4, hidden_size=5)
        train = [generate_association_episode(seed=300 + i, vocab_size=4, num_pairs=2,
                                              distractor_count=i % 3)
                 for i in range(18)]
        before = {name: value.detach().clone() for name, value in model.named_parameters()}
        losses = meta_train(model, train, epochs=3, seed=72,
                            gate_loss_weight=0.0, reveal_event_type=False)
        self.assertTrue(all(torch.isfinite(torch.tensor(losses))))
        self.assertTrue(any(not torch.equal(before[name], value.detach())
                            for name, value in model.named_parameters()))
        with torch.no_grad():
            _, trace = run_episode(model, train[-1], reveal_event_type=False)
        self.assertTrue(all(float(record["gate"]) >= 0.0
                            for record in trace["event_updates"]))

    def test_meta_training_rejects_negative_update_energy_cost(self):
        model = NeuralPlasticAssociator(vocab_size=4, hidden_size=3)
        episode = generate_association_episode(seed=400, vocab_size=4, num_pairs=2)
        with self.assertRaisesRegex(ValueError, "plasticity_cost_weight"):
            meta_train(model, [episode], epochs=1, plasticity_cost_weight=-0.1)
        with self.assertRaisesRegex(ValueError, "intrinsic_reward_weight"):
            meta_train(model, [episode], epochs=1, intrinsic_reward_weight=-0.1)

    def test_learning_progress_reward_has_controller_gradient_and_is_separable_from_cost(self):
        episode = generate_association_episode(seed=610, vocab_size=4, num_pairs=2,
                                               distractor_count=1)
        model = NeuralPlasticAssociator(vocab_size=4, hidden_size=8)
        fast, hidden = model.begin_episode()
        _, _, stats = model.observe(episode.pairs[0][0], episode.pairs[0][1],
                                    fast, hidden, reveal_event_type=False)
        gradients = torch.autograd.grad(
            stats["learning_progress"], tuple(model.update_controller.parameters()),
            allow_unused=True)
        self.assertTrue(any(gradient is not None and bool(torch.count_nonzero(gradient))
                            for gradient in gradients))

        initial = NeuralPlasticAssociator(vocab_size=4, hidden_size=8)
        baseline = NeuralPlasticAssociator(vocab_size=4, hidden_size=8)
        cost_only = NeuralPlasticAssociator(vocab_size=4, hidden_size=8)
        reward_only = NeuralPlasticAssociator(vocab_size=4, hidden_size=8)
        baseline.load_state_dict(initial.state_dict())
        cost_only.load_state_dict(initial.state_dict())
        reward_only.load_state_dict(initial.state_dict())
        common = {"episodes": [episode], "epochs": 1, "seed": 7,
                  "gate_loss_weight": 0, "reveal_event_type": False}
        meta_train(baseline, **common)
        meta_train(cost_only, **common, plasticity_cost_weight=0.5)
        meta_train(reward_only, **common, intrinsic_reward_weight=0.1)
        baseline_vector = torch.nn.utils.parameters_to_vector(baseline.parameters())
        cost_vector = torch.nn.utils.parameters_to_vector(cost_only.parameters())
        reward_vector = torch.nn.utils.parameters_to_vector(reward_only.parameters())
        self.assertFalse(torch.equal(baseline_vector, cost_vector))
        self.assertFalse(torch.equal(baseline_vector, reward_vector))
        self.assertFalse(torch.equal(cost_vector, reward_vector))

    def test_checkpoint_survives_fresh_python_process_and_detects_tampering(self):
        torch.manual_seed(221)
        model = NeuralPlasticAssociator(vocab_size=4, hidden_size=5)
        episodes = [generate_association_episode(seed=1200 + i, vocab_size=4,
                                                  num_pairs=2, distractor_count=i % 2)
                    for i in range(8)]
        meta_train(model, episodes, epochs=1, reveal_event_type=False,
                   gate_loss_weight=0.0, seed=222)
        fast, hidden = model.begin_episode()
        expected, _ = model.decide(1, fast, hidden, torch.zeros(2), torch.zeros(3))
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "model.json"
            digest = save_plasticity_checkpoint(
                checkpoint, model, metadata={"purpose": "restart-regression"})
            loaded, metadata = load_plasticity_checkpoint(checkpoint)
            self.assertEqual(metadata["purpose"], "restart-regression")
            self.assertEqual(digest, json.loads(checkpoint.read_text())["sha256"])
            fresh = loaded.decide(1, *loaded.begin_episode(), torch.zeros(2), torch.zeros(3))[0]
            self.assertTrue(torch.equal(expected, fresh))
            env = dict(os.environ)
            env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
            probe = (
                "import json, torch; from pathlib import Path; "
                "from lyacore.neural.plasticity import load_plasticity_checkpoint; "
                f"m,_=load_plasticity_checkpoint(Path({str(checkpoint)!r})); "
                "f,h=m.begin_episode(); y,_=m.decide(1,f,h,torch.zeros(2),torch.zeros(3)); "
                "print(json.dumps(y.tolist()))"
            )
            result = subprocess.run([sys.executable, "-c", probe], check=True,
                                    capture_output=True, text=True, env=env)
            self.assertEqual(json.loads(result.stdout), expected.tolist())
            envelope = json.loads(checkpoint.read_text())
            envelope["payload"]["metadata"]["purpose"] = "tampered"
            checkpoint.write_text(json.dumps(envelope))
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                load_plasticity_checkpoint(checkpoint)

    def test_task_policy_shift_has_unmarked_conflicting_target_example(self):
        ignore = generate_association_episode(
            seed=3220, vocab_size=4, num_pairs=2, distractor_count=1)
        latest = generate_latest_write_episode(
            seed=0, vocab_size=4, num_pairs=2, distractor_count=1)
        self.assertEqual(ignore.pairs, latest.pairs)
        self.assertEqual(ignore.distractors, latest.distractors)
        self.assertEqual(ignore.query_key, latest.query_key)
        self.assertNotEqual(ignore.query_value, latest.query_value)

    def test_task_family_generator_uses_a_novel_latest_write_rule(self):
        episode = generate_latest_write_episode(seed=20261129, vocab_size=7,
                                               num_pairs=3, distractor_count=4)
        history = list(episode.pairs) + list(episode.distractors)
        latest = [value for key, value in history if key == episode.query_key]
        self.assertGreaterEqual(len(latest), 2)
        self.assertEqual(episode.query_value, latest[-1])
        self.assertNotEqual(episode.query_value, latest[0])

    def test_task_family_summary_aggregates_nll_and_causal_ablation_effects(self):
        names = ("full", "affect_off", "motivation_off", "personality_off",
                 "coupling_off", "episodic_memory_off", "fixed_weights")
        runs = []
        for seed, full_accuracy, motivation_accuracy, full_nll, motivation_nll in (
                (2060, 0.5, 0.25, 1.0, 1.5),
                (2061, 0.75, 0.5, 0.8, 1.2)):
            results = {name: {"accuracy": full_accuracy,
                              "negative_log_likelihood": full_nll}
                       for name in names}
            results["motivation_off"] = {
                "accuracy": motivation_accuracy,
                "negative_log_likelihood": motivation_nll}
            contrasts = {name: {"mean_probability_l1": 0.2,
                                "mean_kl_full_to_ablation": 0.05,
                                "argmax_changed_count": 2}
                         for name in names[1:-1]}
            runs.append({"seed": seed, "heldout_results": results,
                         "in_family_results": results,
                         "in_family_ablation_contrasts": contrasts,
                         "ablation_contrasts": contrasts,
                         "claim_boundary": "synthetic diagnostic"})
        report = summarize_task_family_runs(
            runs, seeds=(2060, 2061), train_count=4, test_count=4,
            vocab_size=4, num_pairs=2, hidden_size=3, epochs=1)
        self.assertAlmostEqual(report["summary"]["full"]["mean_negative_log_likelihood"], 0.9)
        effect = report["summary"]["paired_module_effects"]["motivation_off"]
        self.assertAlmostEqual(effect["mean_probability_l1"], 0.2)
        self.assertAlmostEqual(effect["mean_nll_delta_condition_minus_full"], 0.45)
        self.assertEqual(effect["mean_argmax_changed_count"], 2)

    def test_task_family_experiment_is_reproducible_and_reports_ablation(self):
        kwargs = {"seed": 82, "train_count": 16, "test_count": 8,
                  "vocab_size": 5, "num_pairs": 2,
                  "hidden_size": 4, "epochs": 2}
        first = run_task_family_experiment(**kwargs)
        second = run_task_family_experiment(**kwargs)
        self.assertEqual(first, second)
        self.assertEqual(first["heldout_task_family"], "latest_write_policy")
        ranges = [first["train_seed_range"], first["in_family_test_seed_range"],
                  first["heldout_seed_range"]]
        self.assertLess(ranges[0][1], ranges[1][0])
        self.assertLess(ranges[1][1], ranges[2][0])
        self.assertIn("motivation_off", first["in_family_results"])
        self.assertIn("motivation_off", first["in_family_ablation_contrasts"])
        self.assertEqual(first["in_family_results"]["full"]["total"], 8)
        for condition in ("full", "affect_off", "motivation_off",
                          "personality_off", "coupling_off"):
            self.assertIn(condition, first["heldout_results"])

    def test_experiment_reports_disjoint_heldout_context_and_label_free_ablation(self):
        report = run_experiment(seed=5, train_count=8, test_count=6, vocab_size=4,
                                num_pairs=2, max_delay=1, hidden_size=3, epochs=1)
        label_free = report["label_free_modulation"]
        self.assertFalse(label_free["event_type_visible_during_meta_training_or_evaluation"])
        self.assertEqual(label_free["gate_label_loss_weight"], 0.0)
        self.assertIn("negative_log_likelihood",
                      label_free["held_out_delay_context_online"])
        self.assertEqual(label_free["update_cost_regularized"]["plasticity_cost_weight"], 0.5)
        self.assertEqual(label_free["update_cost_regularized"]["intrinsic_reward_weight"], 0.1)
        self.assertIn("reduction in normalized target surprisal",
                      label_free["update_cost_regularized"]["intrinsic_reward_definition"])
        self.assertIn("modulation_state_ablation",
                      label_free["update_cost_regularized"])
        self.assertEqual(label_free["held_out_delay_range"], [2, 3])
        train_start, train_end = report["train_seed_range"]
        test_start, test_end = report["test_seed_range"]
        heldout_start, heldout_end = label_free["held_out_seed_range"]
        self.assertLess(train_end, test_start)
        self.assertLess(test_end, heldout_start)
        self.assertEqual(heldout_end - heldout_start + 1, 6)
        self.assertEqual(report["episode_seed_stride"], 20)
        self.assertEqual(train_start, 5 * report["episode_seed_stride"])
        self.assertEqual(heldout_end + 1, 6 * report["episode_seed_stride"])


if __name__ == "__main__":
    unittest.main()
