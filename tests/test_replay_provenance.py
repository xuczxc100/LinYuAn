import unittest

from lyacore.neural.replay_provenance import (
    compare_checkpoint_hashes,
    validate_shared_source_hashes,
)


class ReplayProvenanceTests(unittest.TestCase):
    def test_source_hash_mismatch_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "feedback_transfer.py"):
            validate_shared_source_hashes(
                original={"feedback_transfer.py": "old", "plasticity.py": "same"},
                replay={"feedback_transfer.py": "new", "plasticity.py": "same"},
                required=("feedback_transfer.py", "plasticity.py"),
            )

    def test_missing_required_source_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "plasticity.py"):
            validate_shared_source_hashes(
                original={"feedback_transfer.py": "same"},
                replay={"feedback_transfer.py": "same"},
                required=("feedback_transfer.py", "plasticity.py"),
            )

    def test_available_checkpoint_hashes_must_match(self):
        with self.assertRaisesRegex(ValueError, "trained_state_dict_sha256"):
            compare_checkpoint_hashes(
                reference={"trained_state_dict_sha256": "original"},
                replay={"trained_state_dict_sha256": "replayed"},
            )

    def test_checkpoint_status_is_explicit_when_original_has_no_hashes(self):
        self.assertEqual(
            compare_checkpoint_hashes(
                reference={"seed": 3600},
                replay={"initial_state_dict_sha256": "initial", "trained_state_dict_sha256": "trained"},
            ),
            {
                "status": "unverifiable_original_missing_checkpoint_hashes",
                "matched_hashes": [],
            },
        )

    def test_checkpoint_hashes_match_when_both_artifacts_record_them(self):
        self.assertEqual(
            compare_checkpoint_hashes(
                reference={"initial_state_dict_sha256": "a", "trained_state_dict_sha256": "b"},
                replay={"initial_state_dict_sha256": "a", "trained_state_dict_sha256": "b"},
            ),
            {"status": "matched", "matched_hashes": ["initial_state_dict_sha256", "trained_state_dict_sha256"]},
        )


if __name__ == "__main__":
    unittest.main()
