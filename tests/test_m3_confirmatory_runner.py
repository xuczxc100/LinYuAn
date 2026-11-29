import hashlib
import json
import subprocess
import unittest
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from lyacore.neural.feedback_transfer import run_feedback_transfer_experiment
from lyacore.neural.profile_transfer import run_profile_transfer_seed
from scripts.run_m3_confirmatory_v3 import (
    COHORTS,
    assert_frozen_status,
    combine_m3_acceptance,
    git_blob_sha256,
    preflight_cohort,
    protocol_digest,
    replay_run,
    runtime_config,
    sha256,
    verify_cohort_artifacts,
    serialized_state_dict_sha256,
    validate_run,
    validate_run_preflight_binding,
)


def checkpoint(value):
    return {"w": {"shape": [1], "dtype": "torch.float32", "values": [value]}}


def base_result(seed):
    initial, trained = checkpoint(0.0), checkpoint(1.0)
    return {
        "seed": seed,
        "initial_state_dict": initial,
        "initial_state_dict_sha256": serialized_state_dict_sha256(initial),
        "trained_state_dict": trained,
        "trained_state_dict_sha256": serialized_state_dict_sha256(trained),
        "dataset_manifest": {"training": [{}] * 320,
                             "heldout_support": [{}] * 4,
                             "heldout_evaluation": [{}] * 128,
                             "heldout": [{}] * 396},
        "meta_training_loss_by_epoch": [1.0] * 10,
        "meta_training_loss_components_by_epoch": [{}] * 10,
        "parameter_group_weight_evolution": {},
        "evaluation_count": 128,
        "demonstration_count": 4,
    }


class M3ConfirmatoryPreflightTests(unittest.TestCase):
    def test_replay_run_rejects_fabricated_recorded_outcomes(self):
        recorded = {"seed": 4800, "predictions": [1, 2], "trained": "checkpoint"}
        with patch("scripts.run_m3_confirmatory_v3.run_feedback_transfer_experiment",
                   return_value={"seed": 4800, "predictions": [1, 2],
                                 "trained": "checkpoint"}):
            replay_run("A", 4800, recorded)
        with patch("scripts.run_m3_confirmatory_v3.run_feedback_transfer_experiment",
                   return_value={"seed": 4800, "predictions": [1, 1],
                                 "trained": "checkpoint"}):
            with self.assertRaisesRegex(RuntimeError, "deterministic replay mismatch"):
                replay_run("A", 4800, recorded)

    def test_git_blob_hash_comes_from_recorded_revision_and_dirty_tree_is_rejected(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            subprocess.run(["git", "init", "-b", "main"], cwd=root, check=True,
                           capture_output=True, text=True)
            subprocess.run(["git", "config", "user.name", "Test"], cwd=root, check=True)
            subprocess.run(["git", "config", "user.email", "test@example.invalid"],
                           cwd=root, check=True)
            source = root / "source.py"
            source.write_text("committed source\\n", encoding="utf-8")
            subprocess.run(["git", "add", "source.py"], cwd=root, check=True)
            subprocess.run(["git", "commit", "-m", "fixture"], cwd=root,
                           check=True, capture_output=True, text=True)
            revision = subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
            expected = hashlib.sha256(b"committed source\\n").hexdigest()
            source.write_text("uncommitted replacement\\n", encoding="utf-8")
            self.assertEqual(git_blob_sha256(root, revision, "source.py"), expected)
            result = verify_cohort_artifacts(root, ())
            self.assertFalse(result["verified"])
            self.assertIn("checkout is not frozen", result["errors"][0])

    def test_artifact_verifier_rejects_non_main_branch(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            subprocess.run(["git", "init", "-b", "main"], cwd=root, check=True,
                           capture_output=True, text=True)
            subprocess.run(["git", "config", "user.name", "Test"], cwd=root, check=True)
            subprocess.run(["git", "config", "user.email", "test@example.invalid"],
                           cwd=root, check=True)
            (root / "README").write_text("fixture\\n", encoding="utf-8")
            subprocess.run(["git", "add", "README"], cwd=root, check=True)
            subprocess.run(["git", "commit", "-m", "fixture"], cwd=root,
                           check=True, capture_output=True, text=True)
            subprocess.run(["git", "branch", "-m", "review-branch"], cwd=root,
                           check=True, capture_output=True, text=True)
            result = verify_cohort_artifacts(root, ())
            self.assertFalse(result["verified"])
            self.assertIn("frozen main checkout", result["errors"][0])

    # Mocked passing gates and verifier stages below test artifact plumbing only;
    # they are not model-capability evidence or M3 acceptance evidence.
    def test_persisted_artifact_digest_plumbing_with_stubbed_run_validation(self):
        repo_root = Path(__file__).resolve().parents[1]
        with TemporaryDirectory() as directory:
            root = Path(directory) / "repo"
            root.mkdir()
            required_sources = {
                path for cohort in COHORTS.values() for path in cohort["sources"]
            }
            required_sources.add("docs/protocols/m3_confirmatory_v3.md")
            for relative in required_sources:
                source = repo_root / relative
                destination = root / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(source.read_bytes())
            subprocess.run(["git", "init", "-b", "main"], cwd=root, check=True,
                           capture_output=True, text=True)
            subprocess.run(["git", "config", "user.name", "Test"], cwd=root, check=True)
            subprocess.run(["git", "config", "user.email", "test@example.invalid"],
                           cwd=root, check=True)
            subprocess.run(["git", "add", "."], cwd=root, check=True)
            subprocess.run(["git", "commit", "-m", "frozen verifier fixture"], cwd=root,
                           check=True, capture_output=True, text=True)
            revision = subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
            runtime = runtime_config()
            artifact_dir = Path(directory) / "artifacts"
            artifact_dir.mkdir()
            artifacts = []
            summaries = {}
            preflights = {}
            for cohort_id, cohort in COHORTS.items():
                seeds = list(cohort["seeds"])
                source_hashes = {path: sha256(root / path) for path in cohort["sources"]}
                doc_hash = git_blob_sha256(
                    root, revision, "docs/protocols/m3_confirmatory_v3.md")
                protocol = {
                    "version": "m3-confirmatory-v3",
                    "cohort": cohort_id,
                    "name": cohort["name"],
                    "seeds": seeds,
                    "config": cohort["config"],
                    "bootstrap_seed": cohort["bootstrap_seed"],
                    "bootstrap_draws": cohort["bootstrap_draws"],
                    "protocol_document_sha256": doc_hash,
                    "source_sha256": source_hashes,
                }
                protocol_hash = protocol_digest(protocol, source_hashes)
                preflight = {
                    "cohort": cohort_id, "seeds": seeds, "seed_count": len(seeds),
                    "total_unique_episode_seeds": 10, "total_unique_observable_signatures": 10,
                    "seed_records": [{"seed": seed} for seed in seeds],
                }
                preflights[cohort_id] = preflight
                preflight_doc = {
                    "schema_version": 1, "cohort": cohort_id, "revision": revision,
                    "protocol_sha256": protocol_hash, "source_sha256": source_hashes,
                    "runtime": runtime, "preflight": preflight,
                }
                preflight_path = artifact_dir / f"cohort_{cohort_id}_preflight.json"
                preflight_bytes = json.dumps(
                    preflight_doc, sort_keys=True, separators=(",", ":"),
                    allow_nan=False).encode() + b"\n"
                preflight_path.write_bytes(preflight_bytes)
                preflight_hash = hashlib.sha256(preflight_bytes).hexdigest()
                journal_path = artifact_dir / f"cohort_{cohort_id}_runs.jsonl"
                records = [{
                    "seed": seed, "cohort": cohort_id, "preflight_sha256": preflight_hash,
                    "protocol_sha256": protocol_hash, "source_sha256": source_hashes,
                    "revision": revision, "runtime": runtime,
                    "run": {"seed": seed, "cohort": cohort_id},
                } for seed in seeds]
                journal_path.write_text("".join(
                    json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n"
                    for record in records), encoding="utf-8")
                summary = (
                    {"seeds": seeds, "gates": {
                        "above_uniform_chance": {"passed": True},
                        "feedback_contribution": {"passed": True},
                        "online_plasticity": {"passed": True},
                        "module_benefit": {
                            "affect_off": {"passed": True},
                            "motivation_off": {"passed": True},
                            "personality_off": {"passed": True},
                        },
                    }, "overall_gate_passed": True}
                    if cohort_id == "A" else
                    {"seeds": seeds, "gates": {
                        "full_accuracy_above_chance": True,
                        "profile_blind_benefit": True,
                        "dynamic_personality_weighting": True,
                        "factorial_interactions": True,
                        "same_query_different_history": True,
                    }, "overall_pass": True}
                )
                summaries[cohort_id] = summary
                artifact = {
                    "schema_version": 1, "study": cohort["name"],
                    "status": "cohort complete; this is not full M3 acceptance",
                    "acceptance_scope": "cohort-local only",
                    "cohort_pass": True, "cohort": cohort_id, "revision": revision,
                    "protocol": protocol, "protocol_sha256": protocol_hash,
                    "source_sha256": source_hashes, "runtime": runtime,
                    "preflight": {"path": str(preflight_path),
                                  "sha256": preflight_hash, "seed_count": len(seeds),
                                  "unique_episode_seeds": 10,
                                  "unique_observable_signatures": 10},
                    "journal": {"path": str(journal_path),
                                "sha256": sha256(journal_path),
                                "completed_seed_count": len(seeds), "seeds": seeds},
                    "summary": summary,
                }
                summary_path = artifact_dir / f"cohort_{cohort_id}_summary.json"
                summary_path.write_text(json.dumps(artifact, indent=2, sort_keys=True) + "\n",
                                        encoding="utf-8")
                artifacts.append({**artifact, "artifact_path": str(summary_path),
                                  "artifact_sha256": sha256(summary_path)})

            with ExitStack() as stack:
                stack.enter_context(patch(
                    "scripts.run_m3_confirmatory_v3.preflight_cohort",
                    side_effect=lambda cohort_id: preflights[cohort_id]))
                stack.enter_context(patch("scripts.run_m3_confirmatory_v3.validate_run"))
                stack.enter_context(patch(
                    "scripts.run_m3_confirmatory_v3.validate_run_preflight_binding"))
                stack.enter_context(patch("scripts.run_m3_confirmatory_v3.replay_run"))
                stack.enter_context(patch(
                    "scripts.run_m3_confirmatory_v3.summarize_feedback_transfer_runs",
                    return_value=summaries["A"]))
                stack.enter_context(patch(
                    "scripts.run_m3_confirmatory_v3.summarize_profile_transfer_runs",
                    return_value=summaries["B"]))
                verification = verify_cohort_artifacts(root, tuple(artifacts))
                acceptance = combine_m3_acceptance(*artifacts, root=root)
                self.assertTrue(verification["verified"], verification["errors"])
                self.assertEqual(len(verification["deterministic_replay"]["A"]["seeds"]), 20)
                self.assertEqual(len(verification["deterministic_replay"]["B"]["seeds"]), 20)
                self.assertTrue(acceptance["accepted"], acceptance["gates"])

                tampered = artifacts[0]
                preflight_path = Path(tampered["preflight"]["path"])
                preflight_doc = json.loads(preflight_path.read_text(encoding="utf-8"))
                seed_records = preflight_doc["preflight"]["seed_records"]
                seed_records.append(dict(seed_records[0]))
                preflight_path.write_text(
                    json.dumps(preflight_doc, sort_keys=True, separators=(",", ":")) + "\n",
                    encoding="utf-8",
                )
                preflight_hash = sha256(preflight_path)
                tampered["preflight"]["sha256"] = preflight_hash

                journal_path = Path(tampered["journal"]["path"])
                journal_records = [json.loads(line) for line in
                                   journal_path.read_text(encoding="utf-8").splitlines()]
                for record in journal_records:
                    record["preflight_sha256"] = preflight_hash
                journal_path.write_text("".join(
                    json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n"
                    for record in journal_records), encoding="utf-8")
                tampered["journal"]["sha256"] = sha256(journal_path)

                summary_path = Path(tampered["artifact_path"])
                persisted = {key: value for key, value in tampered.items()
                             if key not in {"artifact_sha256", "artifact_path"}}
                summary_path.write_text(
                    json.dumps(persisted, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8",
                )
                tampered["artifact_sha256"] = sha256(summary_path)
                duplicate_record_verification = verify_cohort_artifacts(
                    root, tuple(artifacts))
                self.assertFalse(duplicate_record_verification["verified"])
                self.assertTrue(any(
                    "preflight does not match frozen generator" in error
                    for error in duplicate_record_verification["errors"]
                ), duplicate_record_verification["errors"])


    def test_acceptance_does_not_accept_caller_constructed_verification_receipt(self):
        with self.assertRaisesRegex(TypeError, "evidence_validation"):
            combine_m3_acceptance(
                {}, {}, root=Path("."),
                evidence_validation={"verified": True},
            )

    def test_m3_acceptance_requires_complete_cohorts_and_every_gate(self):
        cohort_a = {
            "cohort": "A", "revision": "revision",
            "artifact_sha256": "a" * 64,
            "source_sha256": {"plasticity.py": "shared"},
            "protocol": {"protocol_document_sha256": "protocol"},
            "journal": {"completed_seed_count": 20,
                        "seeds": list(range(4800, 4820))},
            "summary": {
                "seeds": list(range(4800, 4820)),
                "gates": {
                    "above_uniform_chance": {"passed": True},
                    "feedback_contribution": {"passed": True},
                    "online_plasticity": {"passed": True},
                    "module_benefit": {
                        "affect_off": {"passed": True},
                        "motivation_off": {"passed": True},
                        "personality_off": {"passed": True},
                    },
                },
                "overall_gate_passed": True,
            },
        }
        cohort_b = {
            "cohort": "B", "revision": "revision",
            "artifact_sha256": "b" * 64,
            "source_sha256": {"plasticity.py": "shared"},
            "protocol": {"protocol_document_sha256": "protocol"},
            "journal": {"completed_seed_count": 20,
                        "seeds": list(range(4900, 4920))},
            "summary": {
                "seeds": list(range(4900, 4920)),
                "gates": {
                    "full_accuracy_above_chance": True,
                    "profile_blind_benefit": True,
                    "dynamic_personality_weighting": True,
                    "factorial_interactions": True,
                    "same_query_different_history": True,
                },
                "overall_pass": True,
            },
        }
        unverified = combine_m3_acceptance(cohort_a, cohort_b, root=Path("."))
        self.assertFalse(unverified["accepted"])
        self.assertFalse(unverified["gates"]["artifact_evidence_chain_verified"])
        receipt = {
            "verified": True, "errors": [],
            "deterministic_replay": {
                "A": {"verified_seed_count": 20, "seeds": list(range(4800, 4820))},
                "B": {"verified_seed_count": 20, "seeds": list(range(4900, 4920))},
            },
            "verified_artifact_sha256": {
                "A": "a" * 64, "B": "b" * 64,
            },
        }
        with patch("scripts.run_m3_confirmatory_v3.verify_cohort_artifacts",
                   return_value=receipt) as verifier:
            accepted = combine_m3_acceptance(cohort_a, cohort_b, root=Path("."))
        verifier.assert_called_once_with(Path("."), (cohort_a, cohort_b))
        self.assertTrue(accepted["accepted"])

        def verify_then_change_digest(root, artifacts):
            cohort_b["artifact_sha256"] = "c" * 64
            return receipt

        with patch("scripts.run_m3_confirmatory_v3.verify_cohort_artifacts",
                   side_effect=verify_then_change_digest):
            changed_digest = combine_m3_acceptance(
                cohort_a, cohort_b, root=Path("."))
        self.assertFalse(changed_digest["accepted"])
        self.assertFalse(changed_digest["gates"][
            "verifier_bound_to_exact_cohort_artifacts"])

        cohort_b["artifact_sha256"] = "b" * 64
        cohort_b["summary"]["gates"]["factorial_interactions"] = False
        with patch("scripts.run_m3_confirmatory_v3.verify_cohort_artifacts",
                   return_value=receipt):
            rejected = combine_m3_acceptance(cohort_a, cohort_b, root=Path("."))
        self.assertFalse(rejected["accepted"])
        self.assertFalse(rejected["gates"]["B.factorial_interactions"])

    def test_cohort_a_confirmation_requires_complete_event_and_target_evidence(self):
        result = base_result(4800)
        names = {
            "full", "feedback_off", "affect_off", "motivation_off",
            "personality_off", "fixed_weights", "coupling_off",
            "episodic_memory_off",
        }
        score = {field: [0] * 128 for field in (
            "predictions", "targets", "per_episode_correct", "per_episode_nll")}
        result["conditions"] = {name: score for name in names}
        result["observable_episode_signature_sha256"] = "digest"
        result["event_fast_weight_updates"] = {}
        with self.assertRaisesRegex(RuntimeError, "event-level update evidence"):
            validate_run("A", 4800, result)

    def test_cohort_b_confirmation_requires_same_query_history_probe(self):
        result = base_result(4900)
        result["per_profile"] = [{}, {}, {}]
        result["event_fast_weight_updates_by_profile"] = [[], [], []]
        result["paired_profile_effects"] = [{} for _ in range(128)]
        result["observable_signature_sha256"] = "digest"
        result["heldout_profiles"] = [[0.45, 0.45, 0.1], [0.1, 0.45, 0.45],
                                      [0.45, 0.1, 0.45]]
        result["heldout_episode_seeds"] = list(range(100, 232))
        result["dataset_manifest"]["heldout"] = [{} for _ in range(3 * 132)]
        result["history_probe"] = {}
        result["profile_intervention"] = {
            "checkpoint_sha256": result["trained_state_dict_sha256"],
            "support_profile": result["heldout_profiles"][0],
            "support_seeds": [1, 2, 3, 4],
            "support_feedback_targets": [0, 1, 2, 3],
            "target_boundary": "Targets are read only for scoring after each query inference.",
            "rows": [{"query_seed": seed, "profiles": [
                {"observable_stream": "same", "support_feedback_targets": [0, 1, 2, 3],
                 "profile": profile, "permuted_profile": [profile[1], profile[2], profile[0]],
                 "module_weight_tv_vs_permuted": 0.1,
                 "probability_tv_vs_permuted": 0.1,
                 "correct_probability": [0.2] * 5,
                 "permuted_probability": [0.2] * 5,
                 "correct_module_weights": [0.2] * 5,
                 "permuted_module_weights": [0.2] * 5,
                 "correct_prediction": 0, "permuted_prediction": 1,
                 "target_scored_after_inference": True}
                for profile in result["heldout_profiles"]]}
                for seed in result["heldout_episode_seeds"][4:]]}
        with self.assertRaisesRegex(RuntimeError, "same-query/different-history"):
            validate_run("B", 4900, result)

    def test_cohort_b_confirmation_requires_causal_profile_intervention(self):
        result = base_result(4900)
        result["per_profile"] = [{}, {}, {}]
        result["event_fast_weight_updates_by_profile"] = [[], [], []]
        result["paired_profile_effects"] = [{} for _ in range(128)]
        result["observable_signature_sha256"] = "digest"
        result["heldout_profiles"] = [[0.45, 0.45, 0.1], [0.1, 0.45, 0.45],
                                      [0.45, 0.1, 0.45]]
        result["heldout_episode_seeds"] = list(range(100, 232))
        result["dataset_manifest"]["heldout"] = [{} for _ in range(3 * 132)]
        history_a = [{"seed": seed, "pairs": [[0, seed % 8]],
                      "distractors": [[0, (seed + 1) % 8]],
                      "query_key": 0, "target": seed % 8}
                     for seed in range(1, 5)]
        history_b = [{"seed": seed, "pairs": [[0, seed % 8]],
                      "distractors": [[0, (seed + 1) % 8]],
                      "query_key": 0, "target": seed % 8}
                     for seed in range(5, 9)]
        result["history_probe"] = {
            "query_seed": 104, "target": 1,
            "history_a_support_records": history_a,
            "history_b_support_records": history_b,
            "identical_history_repeat_exact": True,
            "logits_a": [0.0] * 8, "logits_b": [0.0] * 8,
            "history_a_task_state": [0.0], "history_b_task_state": [0.0],
            "history_a_support_fast_weight_updates": [[], [], [], []],
            "history_b_support_fast_weight_updates": [[], [], [], []],
        }
        result["dataset_manifest"]["history_probe"] = {
            "query": {"seed": 104, "target": 1},
            "history_a_support": history_a,
            "history_b_support": history_b,
        }
        result["profile_intervention"] = {}
        with self.assertRaisesRegex(RuntimeError, "causal profile intervention"):
            validate_run("B", 4900, result)

    def test_preflight_binding_rejects_episode_seed_and_manifest_drift(self):
        cases = [
            (
                "A",
                {
                    "seed": 4800,
                    "training_episode_seeds": [101],
                    "evaluation_episode_seeds": [201],
                    "observable_episode_signature_sha256": "run-digest",
                    "dataset_manifest": {
                        "training": [{"seed": 101, "initial_writes": [[0, 1]],
                                      "distractor_writes": [[2, 3]], "query_key": 0}],
                        "heldout_support": [{"seed": 201, "initial_writes": [[4, 5]],
                                             "distractor_writes": [[6, 7]], "query_key": 4}],
                        "heldout_evaluation": [],
                    },
                },
                [101], [201],
            ),
            (
                "B",
                {
                    "seed": 4900,
                    "training_episode_seeds": [301],
                    "heldout_episode_seeds": [401],
                    "observable_signature_sha256": "run-digest",
                    "dataset_manifest": {
                        "training": [{"seed": 301, "profile": [0.5, 0.3, 0.2],
                                      "pairs": [[0, 1]], "distractors": [[2, 3]],
                                      "query_key": 0}],
                        "heldout": [{"seed": 401, "profile": [0.45, 0.45, 0.1],
                                     "pairs": [[4, 5]], "distractors": [[6, 7]],
                                     "query_key": 4}],
                    },
                },
                [301], [401],
            ),
        ]
        for cohort_id, result, train_seeds, heldout_seeds in cases:
            signatures = set()
            manifest = result["dataset_manifest"]
            groups = ([*manifest["training"], *manifest["heldout_support"],
                       *manifest["heldout_evaluation"]] if cohort_id == "A"
                      else [*manifest["training"], *manifest["heldout"]])
            for row in groups:
                if cohort_id == "A":
                    signatures.add((tuple(tuple(pair) for pair in row["initial_writes"]),
                                    tuple(tuple(pair) for pair in row["distractor_writes"]),
                                    row["query_key"]))
                else:
                    signatures.add((tuple(tuple(pair) for pair in row["pairs"]),
                                    tuple(tuple(pair) for pair in row["distractors"]),
                                    row["query_key"], tuple(row["profile"])))
            preflight = {
                "seed": 4800 if cohort_id == "A" else 4900,
                "train_episode_seeds": train_seeds,
                "heldout_episode_seeds": heldout_seeds,
                "episode_count": len(groups),
                "observable_signature_count": len(signatures),
                "signature_sha256": hashlib.sha256(json.dumps(
                    sorted(map(repr, signatures)), separators=(",", ":")
                ).encode()).hexdigest(),
            }
            validate_run_preflight_binding(cohort_id, preflight["seed"], result, preflight)
            tampered = json.loads(json.dumps(result))
            tampered["training_episode_seeds"][0] += 1
            with self.assertRaisesRegex(RuntimeError, "preflight episode-seed mismatch"):
                validate_run_preflight_binding(cohort_id, preflight["seed"], tampered, preflight)
            tampered = json.loads(json.dumps(result))
            if cohort_id == "A":
                tampered["dataset_manifest"]["training"][0]["initial_writes"][0][1] += 1
            else:
                tampered["dataset_manifest"]["training"][0]["pairs"][0][1] += 1
            with self.assertRaisesRegex(RuntimeError, "preflight observable-signature mismatch"):
                validate_run_preflight_binding(cohort_id, preflight["seed"], tampered, preflight)

    def test_frozen_status_rejects_untracked_implementation_but_preserves_worktrees(self):
        assert_frozen_status("?? .worktrees/t_existing/file.py\n")
        with self.assertRaisesRegex(ValueError, "untracked implementation"):
            assert_frozen_status("?? src/lyacore/neural/profile_transfer.py\n")
        with self.assertRaisesRegex(ValueError, "modified tracked files"):
            assert_frozen_status(" M scripts/run_m3_confirmatory_v3.py\n")

    def test_small_real_run_manifests_match_generated_preflight(self):
        config = {
            "train_task_count": 6, "demonstration_count": 1,
            "train_query_count": 1, "evaluation_count": 2,
            "epochs": 1, "learning_rate": 0.01, "vocab_size": 8,
            "num_pairs": 4, "hidden_size": 8,
        }
        for cohort_id, seed, run_fn in (
            ("A", 4700, run_feedback_transfer_experiment),
            ("B", 4701, run_profile_transfer_seed),
        ):
            preflight = preflight_cohort(cohort_id, seeds=(seed,), config=config)
            preflight_record = preflight["seed_records"][0]
            result = run_fn(seed=seed, **config)
            validate_run_preflight_binding(cohort_id, seed, result, preflight_record)

    def test_profile_preflight_pairs_profiles_and_disjoins_seed_blocks(self):
        report = preflight_cohort(
            "B", seeds=(4900, 4901),
            config={"train_task_count": 6, "demonstration_count": 1,
                    "train_query_count": 1, "evaluation_count": 4,
                    "epochs": 1, "learning_rate": 0.01, "vocab_size": 8,
                    "num_pairs": 4, "hidden_size": 8},
        )
        self.assertEqual(report["seed_count"], 2)
        self.assertTrue(report["all_episode_seed_sets_disjoint"])
        self.assertTrue(report["all_observable_stream_sets_disjoint"])
        self.assertTrue(all(item["profile_streams_paired"]
                            for item in report["seed_records"]))

    def test_preflight_rejects_duplicate_model_seed(self):
        with self.assertRaisesRegex(ValueError, "unique model seeds"):
            preflight_cohort("A", seeds=(4800, 4800), config={})


if __name__ == "__main__":
    unittest.main()
