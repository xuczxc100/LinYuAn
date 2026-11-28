import math
import unittest

from lyacore.core import CognitiveCore, CoreConfig


class CognitiveCoreTests(unittest.TestCase):
    def test_seeded_instances_replay_same_sequence(self):
        config = CoreConfig(input_size=3, state_size=5)
        left = CognitiveCore(config, seed=41)
        right = CognitiveCore(config, seed=41)
        observations = ([1.0, 0.0, -1.0], [0.5, 0.25, 0.0], [0.0, 1.0, 1.0])
        self.assertEqual(
            [left.step(x) for x in observations],
            [right.step(x) for x in observations],
        )

    def test_step_updates_bounded_state_and_fast_trace(self):
        core = CognitiveCore(CoreConfig(input_size=2, state_size=4), seed=3)
        core.step([1.0, -0.5])
        state = core.step([-0.25, 0.75])
        self.assertEqual(len(state), 4)
        self.assertTrue(all(math.isfinite(value) and abs(value) <= 1.0 for value in state))
        self.assertTrue(any(value != 0.0 for row in core.trace for value in row))

    def test_snapshot_restore_preserves_next_transition(self):
        core = CognitiveCore(CoreConfig(input_size=2, state_size=4), seed=7)
        core.step([0.2, -0.3])
        restored = CognitiveCore.from_snapshot(core.snapshot())
        self.assertEqual(core.step([0.4, 0.8]), restored.step([0.4, 0.8]))

    def test_rejects_wrong_shape_and_non_finite_input(self):
        core = CognitiveCore(CoreConfig(input_size=2, state_size=3))
        with self.assertRaises(ValueError):
            core.step([1.0])
        with self.assertRaises(ValueError):
            core.step([float("nan"), 0.0])

    def test_episode_reset_clears_fast_trace(self):
        core = CognitiveCore(CoreConfig(input_size=1, state_size=2), seed=5)
        core.step([1.0])
        core.step([-0.5])
        core.reset_episode()
        self.assertEqual(core.state, [0.0, 0.0])
        self.assertTrue(all(value == 0.0 for row in core.trace for value in row))

    def test_snapshot_rejects_non_finite_state(self):
        core = CognitiveCore(CoreConfig(input_size=1, state_size=2), seed=5)
        snapshot = core.snapshot()
        snapshot["state"][0] = float("inf")
        with self.assertRaisesRegex(ValueError, "finite"):
            CognitiveCore.from_snapshot(snapshot)

    def test_config_rejects_non_finite_plasticity(self):
        with self.assertRaisesRegex(ValueError, "finite"):
            CoreConfig(input_size=1, state_size=2, plasticity_rate=float("nan"))


if __name__ == "__main__":
    unittest.main()
