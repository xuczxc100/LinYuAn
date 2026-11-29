import unittest

import torch

from lyacore.neural.plasticity import (
    AssociationEpisode,
    FeedbackTask,
    NeuralPlasticAssociator,
    meta_train_feedback_tasks,
    run_episode,
    run_feedback_task,
)


class PersonalityConditioningTest(unittest.TestCase):
    def test_profile_context_changes_learned_core_module_weights_and_decision(self):
        torch.manual_seed(4901)
        model = NeuralPlasticAssociator(vocab_size=4, hidden_size=5)
        fast, hidden = model.begin_episode()
        _, _, stats = model.observe(1, 2, fast, hidden, reveal_event_type=False)
        profile_a = torch.tensor([0.8, 0.1, 0.1])
        profile_b = torch.tensor([0.1, 0.8, 0.1])
        with torch.no_grad():
            logits_a, trace_a = model.decide(
                1, fast, hidden, stats["affect_state"], stats["motivation_state"],
                personality_profile=profile_a,
            )
            logits_b, trace_b = model.decide(
                1, fast, hidden, stats["affect_state"], stats["motivation_state"],
                personality_profile=profile_b,
            )
        self.assertFalse(torch.equal(trace_a["module_weights"], trace_b["module_weights"]))
        self.assertFalse(torch.equal(logits_a, logits_b))

    def test_feedback_task_passes_profile_context_through_core(self):
        torch.manual_seed(4902)
        first = AssociationEpisode(((1, 2),), (), 1, 2, 10)
        second = AssociationEpisode(((1, 3),), (), 1, 3, 11)
        task = FeedbackTask(
            demonstrations=(first,),
            evaluation=(second,),
            personality_profile=(0.1, 0.8, 0.1),
        )
        model = NeuralPlasticAssociator(vocab_size=4, hidden_size=5)
        predictions, traces = run_feedback_task(model, task)
        self.assertEqual(len(predictions), 1)
        self.assertEqual(tuple(traces[0]["module_weights"].shape), (3,))
        self.assertEqual(len(traces[0]["support_event_updates"]), 1)
        self.assertTrue(any(
            float(event["update_delta"].detach().norm()) > 0
            for event in traces[0]["support_event_updates"][0]
        ))
        self.assertTrue(torch.isfinite(predictions[0]).all())

    def test_feedback_meta_training_records_separate_proxy_loss_curves(self):
        torch.manual_seed(4903)
        task = FeedbackTask(
            demonstrations=(AssociationEpisode(((1, 2),), (), 1, 2, 20),),
            evaluation=(AssociationEpisode(((1, 3),), (), 1, 3, 21),),
            personality_profile=(0.1, 0.1, 0.8),
        )
        model = NeuralPlasticAssociator(vocab_size=4, hidden_size=5)
        curves = []
        meta_train_feedback_tasks(
            model, [task], epochs=1, seed=4904, loss_history=curves,
        )
        self.assertEqual(len(curves), 1)
        self.assertEqual(
            set(curves[0]),
            {"epoch", "query_nll", "affect_proxy", "motivation_proxy", "total"},
        )
        self.assertTrue(all(torch.isfinite(torch.tensor(value))
                            for value in curves[0].values()))

    def test_trace_exposes_each_event_fast_weight_delta(self):
        torch.manual_seed(4905)
        model = NeuralPlasticAssociator(vocab_size=4, hidden_size=5)
        episode = AssociationEpisode(((1, 2),), (), 1, 2, 30)
        _, trace = run_episode(model, episode, reveal_event_type=False)
        event = trace["event_updates"][0]
        self.assertEqual(trace["support_event_updates"], [])
        self.assertIn("update_delta", event)
        self.assertTrue(torch.allclose(event["update_delta"], trace["fast_weights"]))
        self.assertAlmostEqual(float(event["update_delta"].detach().norm()),
                               float(event["update_norm"].detach()), places=6)

    def test_profile_context_requires_finite_nonnegative_simplex(self):
        first = AssociationEpisode(((1, 2),), (), 1, 2, 10)
        second = AssociationEpisode(((1, 3),), (), 1, 3, 11)
        with self.assertRaises(ValueError):
            FeedbackTask(
                demonstrations=(first,), evaluation=(second,),
                personality_profile=(0.5, 0.5, 0.5),
            )


if __name__ == "__main__":
    unittest.main()
