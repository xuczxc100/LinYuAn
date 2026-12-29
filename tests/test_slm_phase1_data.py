import pathlib
import re
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "sandbox"))
import slm_data  # noqa: E402


class Phase1DataTests(unittest.TestCase):
    def test_labels_match_independent_oracle_and_splits_are_unique(self):
        for seed in slm_data.SEEDS:
            rows = slm_data.episodes(seed)
            texts = [slm_data.text(r) for r in rows]
            self.assertEqual(len(set(texts)), slm_data.TRAIN + slm_data.TEST)
            for line, (_, _, target) in zip(texts, rows):
                key = line[-2]
                self.assertEqual(int(re.findall(f"{key}=(\\d);", line)[-1]), target)

    def test_shuffle_keeps_query_and_writes(self):
        row = slm_data.episodes(5100)[0]
        mixed = slm_data.shuffled_text(row, 1)
        self.assertTrue(mixed.endswith(row[1]))
        self.assertEqual(sorted(mixed[:-2].split(";")), sorted(slm_data.text(row)[:-2].split(";")))

    def test_heuristics_on_hand_example(self):
        row = (("A=1;", "B=2;", "A=3;", "B=3;"), "A?", 3)
        self.assertEqual(slm_data.heuristics([row]),
                         {"last_value": 1.0, "most_frequent": 1.0, "first_write_of_key": 0.0})


if __name__ == "__main__":
    unittest.main()
