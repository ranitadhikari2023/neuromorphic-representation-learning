"""Consistency checks between README.md and PROJECT_PHASE_STATUS.md for Phases 0-4."""

from __future__ import annotations

import re
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def _normalize_cell(text: str) -> str:
    """Strip inline markdown formatting and normalize whitespace for semantic comparison."""
    cleaned = re.sub(r"[*`]", "", text)
    cleaned = re.sub(r"\s+", " ", cleaned).strip().lower()
    return cleaned


def _extract_markdown_table_after_heading(
    markdown_text: str,
    heading_substring: str,
) -> list[dict[str, str]]:
    """Parse the first Markdown pipe table following a heading matching ``heading_substring``."""
    lines = markdown_text.splitlines()
    start_idx: int | None = None
    for idx, line in enumerate(lines):
        if heading_substring.lower() in line.lower() and line.lstrip().startswith("#"):
            start_idx = idx + 1
            break
    if start_idx is None:
        raise AssertionError(f"Could not find heading containing {heading_substring!r}")

    table_lines: list[str] = []
    in_table = False
    for line in lines[start_idx:]:
        stripped = line.strip()
        if stripped.startswith("|") and stripped.endswith("|"):
            in_table = True
            table_lines.append(stripped)
        elif in_table:
            break

    if len(table_lines) < 3:
        raise AssertionError(f"Expected Markdown table after heading {heading_substring!r}")

    headers = [_normalize_cell(cell) for cell in table_lines[0].strip("|").split("|")]
    rows: list[dict[str, str]] = []
    for row_line in table_lines[2:]:
        cells = [cell.strip() for cell in row_line.strip("|").split("|")]
        if len(cells) != len(headers):
            raise AssertionError(
                f"Malformed table row under {heading_substring!r}: expected {len(headers)} cells, got {len(cells)}"
            )
        rows.append(dict(zip(headers, cells, strict=True)))
    return rows


def _index_phase_summary(rows: list[dict[str, str]], source_name: str) -> dict[str, str]:
    """Map canonical phase names (Phase 0 .. Phase 4) to their normalized status strings."""
    indexed: dict[str, str] = {}
    for row in rows:
        phase_raw = _normalize_cell(row.get("phase", ""))
        match = re.match(r"^(phase\s+[0-4])\b", phase_raw)
        if match is None:
            continue
        canonical_phase = f"Phase {match.group(1).split()[-1]}"
        status_raw = row.get("actual status") or row.get("status") or ""
        if not status_raw:
            raise AssertionError(f"{canonical_phase} missing status cell in {source_name}")
        indexed[canonical_phase] = _normalize_cell(status_raw)
    return indexed


class TestProjectPhaseStatusConsistency(unittest.TestCase):
    """Verify README.md and PROJECT_PHASE_STATUS.md agree on Phases 0-4 statuses."""

    def test_phase_status_consistency_between_readme_and_status_matrix(self) -> None:
        readme_text = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
        status_text = (REPO_ROOT / "PROJECT_PHASE_STATUS.md").read_text(encoding="utf-8")

        readme_rows = _extract_markdown_table_after_heading(readme_text, "Research Progress by Phase")
        summary_rows = _extract_markdown_table_after_heading(status_text, "Phase-Level Status Summary")
        detail_rows = _extract_markdown_table_after_heading(status_text, "Detailed Work-Package Breakdown")

        readme_statuses = _index_phase_summary(readme_rows, "README.md")
        matrix_statuses = _index_phase_summary(summary_rows, "PROJECT_PHASE_STATUS.md")

        expected_phases = ("Phase 0", "Phase 1", "Phase 2", "Phase 3", "Phase 4")
        for phase in expected_phases:
            self.assertIn(phase, readme_statuses, f"{phase} missing from README.md Section 6 table")
            self.assertIn(phase, matrix_statuses, f"{phase} missing from PROJECT_PHASE_STATUS.md summary table")
            self.assertEqual(
                matrix_statuses[phase],
                readme_statuses[phase],
                f"{phase} status mismatch between README.md ({readme_statuses[phase]!r}) "
                f"and PROJECT_PHASE_STATUS.md ({matrix_statuses[phase]!r})",
            )

        # Verify key phase-specific epistemic distinctions remain intact in both documents.
        phase_invariants: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
            "Phase 0": (("completed",), ("silicon verified",)),
            "Phase 1": (("completed", "shd", "smnist pilot", "untrained"), ("all datasets validated",)),
            "Phase 2": (
                ("completed on shd", "3-seed", "wp3.1", "brf", "rejected", "1-seed"),
                ("cross-modal completed",),
            ),
            "Phase 3": (
                ("completed on shd", "g1", "g2 pass", "g3 fallback", "g4 blocked"),
                ("gate g4 pass",),
            ),
            "Phase 4": (
                ("verified in software", "host baselines", "blocked", "external sdk", "physical silicon"),
                ("silicon validated",),
            ),
        }
        for phase, (required_terms, forbidden_terms) in phase_invariants.items():
            for doc_name, status_val in (("README.md", readme_statuses[phase]), ("PROJECT_PHASE_STATUS.md", matrix_statuses[phase])):
                for term in required_terms:
                    self.assertIn(
                        term,
                        status_val,
                        f"{phase} in {doc_name} missing required status distinction {term!r}: {status_val!r}",
                    )
                for bad in forbidden_terms:
                    self.assertNotIn(
                        bad,
                        status_val,
                        f"{phase} in {doc_name} contains contradictory claim {bad!r}: {status_val!r}",
                    )

        # Verify detailed work-package rows in PROJECT_PHASE_STATUS.md do not contradict summary statuses.
        detail_by_wp = {
            _normalize_cell(row["phase / work package"]): _normalize_cell(row["status"])
            for row in detail_rows
        }
        self.assertTrue(
            any("gate g3 fallback" in st for wp, st in detail_by_wp.items() if "phase 3 wp4" in wp),
            "Phase 3 WP4 detailed row in PROJECT_PHASE_STATUS.md must preserve Gate G3 Fallback status",
        )
        self.assertTrue(
            any("blocked (gate g4)" in st for wp, st in detail_by_wp.items() if "phase 3 wp5" in wp),
            "Phase 3 WP5 detailed row in PROJECT_PHASE_STATUS.md must preserve Blocked (Gate G4) status",
        )
        self.assertTrue(
            any("blocked" in st and "software" in st for wp, st in detail_by_wp.items() if "phase 4 synthesis" in wp),
            "Phase 4 Synthesis detailed row in PROJECT_PHASE_STATUS.md must preserve software-verified / silicon-blocked distinction",
        )


if __name__ == "__main__":
    unittest.main()
