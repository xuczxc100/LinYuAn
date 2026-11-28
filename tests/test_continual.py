import tempfile
import unittest
from pathlib import Path
import os
import subprocess
import sys
from unittest.mock import patch

try:
    import torch
except ModuleNotFoundError:
    torch = None

from lyacore.neural.continual import EventJournal, LearningEvent, ReplayBuffer

if torch is not None:
    from lyacore.neural.continual import (
        ContinualMLP,
        load_checkpoint,
        run_continual_experiment,
        save_checkpoint,
    )


class ReplayAndJournalTests(unittest.TestCase):
    def test_event_utilities_import_without_optional_torch_dependency(self):
        script = """
import builtins
original = builtins.__import__
def import_without_torch(name, *args, **kwargs):
    if name == 'torch' or name.startswith('torch.'):
        error = ModuleNotFoundError(\"No module named 'torch'\")
        error.name = 'torch'
        raise error
    return original(name, *args, **kwargs)
builtins.__import__ = import_without_torch
from lyacore.neural.continual import EventJournal, LearningEvent, ReplayBuffer
assert EventJournal and LearningEvent and ReplayBuffer
"""
        env = {**os.environ, "PYTHONPATH": "src"}
        subprocess.run([sys.executable, "-c", script], check=True, env=env)

    def test_raw_event_journal_requires_opt_in_and_supports_export_delete(self):
        event = LearningEvent("evt-1", 0, (0.1, -0.2), 1)
        with tempfile.TemporaryDirectory() as directory:
            journal = EventJournal(Path(directory) / "events.jsonl")
            with self.assertRaises(PermissionError):
                journal.append(event)
            journal = EventJournal(Path(directory) / "events.jsonl", retain_raw=True)
            self.assertEqual(journal.path.stat().st_mode & 0o777, 0o600)
            journal.append(event)
            self.assertEqual(journal.read_all(), [event])
            export = Path(directory) / "export.jsonl"
            with patch.object(journal, "read_all", side_effect=AssertionError("must stream")):
                self.assertEqual(journal.export(export), 1)
            self.assertEqual(export.stat().st_mode & 0o777, 0o600)
            self.assertIn('"event_id": "evt-1"', export.read_text())
            journal.delete()
            self.assertFalse(journal.path.exists())

    @unittest.skipIf(torch is None, "PyTorch optional dependency is not installed")
    def test_continual_experiment_records_full_generated_event_dataset_when_opted_in(self):
        with tempfile.TemporaryDirectory() as directory:
            journal = EventJournal(Path(directory) / "events.jsonl", retain_raw=True)
            run_continual_experiment(seed=17, train_count=8, test_count=4,
                                     hidden_size=4, epochs=1, replay_capacity=4,
                                     journal=journal)
            events = journal.read_all()
            self.assertEqual(len(events), 24)
            self.assertEqual({event.task_id for event in events}, {0, 1})
            self.assertEqual(len({event.event_id for event in events}), 24)

    def test_reservoir_buffer_is_bounded_and_roundtrips_rng_and_events(self):
        buffer = ReplayBuffer(3, seed=9)
        for i in range(10):
            buffer.add(LearningEvent(f"e{i}", i % 2, (float(i), 0.0), i % 2))
        self.assertEqual(len(buffer.items), 3)
        self.assertEqual(buffer.seen, 10)
        restored = ReplayBuffer.from_state_dict(buffer.state_dict())
        self.assertEqual(restored.items, buffer.items)
        self.assertEqual(restored.sample(3), buffer.sample(3))


@unittest.skipIf(torch is None, "PyTorch optional dependency is not installed")
class ContinualLearningTests(unittest.TestCase):
    def test_model_dimensions_are_bounded_before_parameter_allocation(self):
        with self.assertRaisesRegex(ValueError, "supported limits"):
            ContinualMLP(input_size=4097, hidden_size=4)

    def test_checkpoint_rejects_oversized_file_before_json_parse(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "too-large.json"
            with path.open("wb") as stream:
                stream.truncate(64 * 1024 * 1024 + 1)
            with self.assertRaisesRegex(ValueError, "size limit"):
                load_checkpoint(path)

    def test_checkpoint_save_rejects_file_over_load_limit(self):
        model = ContinualMLP(hidden_size=4)
        replay = ReplayBuffer(2, seed=0)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "too-large.json"
            with patch("lyacore.neural.continual.MAX_CHECKPOINT_BYTES", 1):
                with self.assertRaisesRegex(ValueError, "size limit"):
                    save_checkpoint(path, model, replay=replay, metadata={})
            self.assertFalse(path.exists())

    def test_json_checkpoint_restores_weights_replay_and_metadata(self):
        torch.manual_seed(7)
        model = ContinualMLP(hidden_size=5)
        buffer = ReplayBuffer(4, seed=2)
        buffer.add(LearningEvent("sample", 0, (0.3, -0.7, 0.0), 1))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "snapshot.json"
            digest = save_checkpoint(path, model, replay=buffer, metadata={"revision": "test"})
            self.assertEqual(path.stat().st_mode & 0o777, 0o600)
            restored, replay, metadata = load_checkpoint(path)
            self.assertEqual(len(digest), 64)
            self.assertEqual(replay.items, buffer.items)
            self.assertEqual(metadata, {"revision": "test"})
            for key, value in model.state_dict().items():
                self.assertTrue(torch.equal(value, restored.state_dict()[key]))
            source = Path(__file__).resolve().parents[1] / "src"
            environment = os.environ.copy()
            environment["PYTHONPATH"] = str(source)
            code = (
                "import json,sys; from lyacore.neural.continual import load_checkpoint; "
                "m,_,meta=load_checkpoint(sys.argv[1]); "
                "print(json.dumps({'weight':float(m.state_dict()['net.0.weight'][0,0]),'meta':meta}))"
            )
            restarted = subprocess.run([sys.executable, "-c", code, str(path)],
                                       check=True, capture_output=True, text=True,
                                       env=environment)
            self.assertIn('"meta": {"revision": "test"}', restarted.stdout)
            path.write_text(path.read_text().replace('"revision":"test"', '"revision":"tamper"'))
            with self.assertRaisesRegex(ValueError, "digest"):
                load_checkpoint(path)

    def test_continual_experiment_reports_retention_and_task_performance(self):
        report = run_continual_experiment(seed=12, train_count=128, test_count=64,
                                          hidden_size=8, epochs=4, replay_capacity=32,
                                          ewc_lambda=5.0)
        self.assertEqual(set(report["methods"]), {"naive", "replay", "ewc", "replay_ewc"})
        for metrics in report["methods"].values():
            self.assertTrue(0.0 <= metrics["task_a_after"] <= 1.0)
            self.assertTrue(0.0 <= metrics["task_b_after"] <= 1.0)
            self.assertEqual(metrics["replay_events"] in (0, 32), True)


if __name__ == "__main__":
    unittest.main()
