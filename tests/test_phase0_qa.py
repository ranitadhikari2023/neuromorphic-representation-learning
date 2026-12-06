"""Phase 0 repository structure, documentation, and bibliography sanity tests."""

from __future__ import annotations

import pathlib
import re
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]


class TestPhase0RepositoryQA(unittest.TestCase):
    """Validate Phase 0 repository layout, config files, and research docs."""

    def test_required_directories_exist(self) -> None:
        required_dirs = [
            "docs/phase-0",
            "docs/hardware",
            "research/literature-review",
            "research/gap-analysis",
            "research/hypotheses",
            "configs",
            "notebooks",
            "src/neuromorphic_learning",
            "tests",
            "experiments",
            "results",
            "references",
            "scripts",
        ]
        for rel in required_dirs:
            path = REPO_ROOT / rel
            self.assertTrue(path.is_dir(), f"Missing directory: {rel}")

    def test_required_files_exist(self) -> None:
        required_files = [
            "README.md",
            "pyproject.toml",
            "requirements.txt",
            "requirements-dev.txt",
            ".gitignore",
            ".env.example",
            "configs/base.yaml",
            "docs/reproducibility.md",
            "docs/phase-0/initial-environment-audit.md",
            "docs/hardware/loihi2-access-requirements.md",
            "docs/hardware/spinnaker2-access-requirements.md",
            "docs/hardware/hardware-access-checklist.md",
            "research/problem-statement.md",
            "research/gap-analysis/research-gap-matrix.md",
            "research/hypotheses/testable-hypotheses.md",
            "research/literature-review/README.md",
            "research/literature-review/spiking-neuron-models.md",
            "research/literature-review/stream-1-spatiotemporal-embeddings.md",
            "research/literature-review/stream-2-sequence-modelling.md",
            "research/literature-review/learning-methods.md",
            "research/literature-review/stream-3-neuromorphic-hardware.md",
            "research/literature-review/benchmarking-and-evaluation.md",
            "research/literature-review/master-bibliography.bib",
            "src/neuromorphic_learning/__init__.py",
            "scripts/check_environment.py",
        ]
        for rel in required_files:
            path = REPO_ROOT / rel
            self.assertTrue(path.is_file(), f"Missing file: {rel}")
            self.assertGreater(path.stat().st_size, 0, f"Empty file: {rel}")

    def test_gitignore_protects_sensitive_and_generated_paths(self) -> None:
        gitignore_text = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8")
        for pattern in [".venv/", "__pycache__/", ".env", "*.key", "*.pem", "mlruns/", "data/"]:
            self.assertIn(pattern, gitignore_text, f"Missing .gitignore rule: {pattern}")

    def test_bibliography_entries_have_verified_identifiers(self) -> None:
        bib_text = (REPO_ROOT / "research/literature-review/master-bibliography.bib").read_text(
            encoding="utf-8"
        )
        entries = re.findall(r"@\w+\{([^,]+),", bib_text)
        self.assertGreaterEqual(len(entries), 35)
        self.assertEqual(len(entries), len(set(entries)), "Duplicate BibTeX citation keys found")

        # Verify balanced braces across the bibliography file
        self.assertEqual(bib_text.count("{"), bib_text.count("}"), "Unbalanced braces in .bib")

        # Every entry should include at least a doi, url, or note field
        blocks = re.split(r"\n(?=@\w+\{)", bib_text)
        for block in blocks:
            if not block.lstrip().startswith("@"):
                continue
            has_identifier = any(field in block.lower() for field in ("doi", "url", "note"))
            self.assertTrue(has_identifier, f"Entry missing doi/url/note: {block[:80]}")

    def test_markdown_local_file_links_resolve(self) -> None:
        link_pattern = re.compile(r"\[[^\]]+\]\(file:///d:/neuromorphic-representation-learning/([^)#]+)")
        md_files = list(REPO_ROOT.rglob("*.md"))
        self.assertGreater(len(md_files), 0)
        for md_file in md_files:
            if ".venv" in md_file.parts:
                continue
            text = md_file.read_text(encoding="utf-8")
            for rel_target in link_pattern.findall(text):
                target = REPO_ROOT / rel_target
                parts = pathlib.Path(rel_target).parts
                # Gitignored Phase 1-4 generated outputs under results/phase-[1-4]/ only exist
                # when experiments were executed locally; skip only if that output tree is absent.
                if (
                    len(parts) >= 2
                    and parts[0] == "results"
                    and parts[1] in {"phase-1", "phase-2", "phase-3", "phase-4"}
                    and not (REPO_ROOT / "results" / parts[1]).exists()
                ):
                    continue
                self.assertTrue(
                    target.exists(),
                    f"Broken link in {md_file.relative_to(REPO_ROOT)} -> {rel_target}",
                )


if __name__ == "__main__":
    unittest.main()
