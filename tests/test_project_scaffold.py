import pathlib
import unittest

import lyacore


ROOT = pathlib.Path(__file__).resolve().parents[1]


class ProjectScaffoldTests(unittest.TestCase):
    def test_import_reports_pre_alpha_version(self):
        self.assertEqual(lyacore.__version__, "0.1.0")

    def test_requirements_and_architecture_exist(self):
        self.assertTrue((ROOT / "docs/PRD.md").is_file())
        self.assertTrue((ROOT / "docs/architecture/neural-core-v0.1.md").is_file())

    def test_docs_do_not_claim_consciousness_as_fact(self):
        readme = (ROOT / "README.md").read_text(encoding="utf-8").lower()
        self.assertIn("not a claim of consciousness", readme)


if __name__ == "__main__":
    unittest.main()
