import unittest
from fractions import Fraction
import json

from lyacore.benchmarks.delayed_feedback_micro import (
    enumerate_worlds, posterior_m1, solve, raw_evidence, replay,
)


class DelayedFeedbackMicroTests(unittest.TestCase):
    def test_world_tree_normalizes_and_pairs(self):
        worlds = enumerate_worlds()
        self.assertEqual(len(worlds), 8)
        self.assertEqual(sum((w.probability for w in worlds), Fraction()), 1)
        for w in worlds:
            self.assertEqual(w.probability, Fraction(1, 2) * w.cue1_probability * w.cue2_probability)

    def test_pairing_changes_only_feedback_visibility(self):
        result = solve()
        reveal, hide = result["worlds"]["reveal"], result["worlds"]["hide"]
        self.assertEqual(len(reveal), 8)
        self.assertEqual(len(hide), 8)
        for r, h in zip(reveal, hide):
            self.assertEqual(r["world_id"], h["world_id"])
            for field in ("mapping", "cue1", "cue2", "cue1_probability", "cue2_probability", "first_payoff", "probability"):
                self.assertEqual(r[field], h[field])
            self.assertEqual(r["feedback_observation"], {"available": True, "value": r["first_payoff"]})
            self.assertEqual(h["feedback_observation"], {"available": False, "value": None})

    def test_posterior_bayes_updates_equal_brute_force(self):
        self.assertEqual(posterior_m1(cue1=1), Fraction(1, 4))
        self.assertEqual(posterior_m1(cue1=0), Fraction(3, 4))
        self.assertEqual(posterior_m1(cue1=1, revealed_payoff=1, first_action="A"), 0)
        self.assertEqual(posterior_m1(cue1=1, revealed_payoff=0, first_action="A"), 1)
        self.assertEqual(posterior_m1(cue1=1, revealed_payoff=None, first_action="A"), Fraction(1, 4))

    def test_exact_bayes_matches_exhaustive_policy_oracle_and_regret(self):
        r = solve()
        self.assertEqual(r["exhaustive"]["policies_checked"]["reveal"], 262144)
        self.assertEqual(r["exhaustive"]["policies_checked"]["hide"], 1024)
        self.assertEqual(r["reference_values"], r["exhaustive_values"])
        self.assertEqual(r["regret"], {"reveal": Fraction(0), "hide": Fraction(0)})
        self.assertGreater(r["reference_values"]["reveal"], r["reference_values"]["hide"])

    def test_posterior_exhaustively_matches_world_enumeration(self):
        worlds = enumerate_worlds()
        for cue1 in (0, 1):
            for action in ("A", "B"):
                for payoff in (0, 1):
                    for cue2 in (0, 1):
                        matching = [w for w in worlds if w.cue1 == cue1 and w.cue2 == cue2 and w.payoff(action) == payoff]
                        mass = sum((w.probability for w in matching), Fraction())
                        if mass:
                            brute = sum((w.probability for w in matching if w.mapping == "M1"), Fraction()) / mass
                            self.assertEqual(posterior_m1(cue1, payoff, action, cue2), brute)
                        marginal = [w for w in worlds if w.cue1 == cue1 and w.cue2 == cue2]
                        marginal_mass = sum((w.probability for w in marginal), Fraction())
                        brute_hidden = sum((w.probability for w in marginal if w.mapping == "M1"), Fraction()) / marginal_mass
                        self.assertEqual(posterior_m1(cue1, None, action, cue2), brute_hidden)

    def test_ties_are_a_before_b(self):
        self.assertEqual(posterior_m1(), Fraction(1, 2))
        r = solve()
        self.assertEqual(r["tie_break"], ["A", "B"])
        self.assertEqual(r["first_policy"]["reveal"], r["first_policy"]["hide"])

    def test_raw_json_schema_unique_ids_and_round_trip(self):
        raw = raw_evidence()
        parsed = json.loads(json.dumps(raw))
        self.assertEqual(parsed["schema_version"], 2)
        self.assertEqual(len(parsed["rows"]), 16)
        self.assertEqual(len({(r["arm"], r["world_id"]) for r in parsed["rows"]}), 16)
        recomputed = replay(parsed)
        self.assertEqual(recomputed, parsed["summary"])
        # Replay must derive outcomes from rows rather than echoing summary.
        altered_summary = json.loads(json.dumps(parsed))
        altered_summary["summary"]["second_choice_accuracy"]["hide"] = "999/1"
        with self.assertRaises(ValueError):
            replay(altered_summary)

    def test_replay_rejects_boolean_integer_aliases(self):
        import copy
        raw = raw_evidence()
        bad_version = copy.deepcopy(raw)
        bad_version["schema_version"] = 2.0
        with self.assertRaises(ValueError):
            replay(bad_version)
        bad_feedback_value = copy.deepcopy(raw)
        bad_feedback_value["rows"][0]["feedback_observation"]["value"] = True
        with self.assertRaises(ValueError):
            replay(bad_feedback_value)
        bad_feedback_flag = copy.deepcopy(raw)
        bad_feedback_flag["rows"][8]["feedback_observation"]["available"] = 0
        with self.assertRaises(ValueError):
            replay(bad_feedback_flag)
        bad_summary_flag = copy.deepcopy(raw)
        bad_summary_flag["summary"]["exhaustive_policy_space_optimized_exactly"] = 1
        with self.assertRaises(ValueError):
            replay(bad_summary_flag)

    def test_replay_rejects_tampered_payoff_probability_and_feedback(self):
        import copy
        raw = raw_evidence()
        cases = []
        bad_payoff = copy.deepcopy(raw)
        bad_payoff["rows"][0]["second_payoff"] ^= 1
        cases.append(bad_payoff)
        bad_probability = copy.deepcopy(raw)
        bad_probability["rows"][0]["probability"] = "1/2"
        cases.append(bad_probability)
        bad_feedback = copy.deepcopy(raw)
        bad_feedback["rows"][0]["feedback_observation"]["value"] = 0
        cases.append(bad_feedback)
        for tampered in cases:
            with self.subTest(rows=tampered["rows"][0]):
                with self.assertRaises(ValueError):
                    replay(tampered)

    def test_replay_recomputes_regret_from_reference_and_policy_value(self):
        raw = raw_evidence()
        checked = replay(raw)
        for arm in ("reveal", "hide"):
            self.assertEqual(checked["regret"][arm], "0/1")
            self.assertEqual(checked["policy_values"][arm], checked["reference_values"][arm])
        self.assertEqual(checked["policy_counts"], {"hide": 1024, "reveal": 262144})


if __name__ == "__main__":
    unittest.main()
