"""Gate 4 verification tests for auto-generated paper artifacts and reports.

Verifies:
  1. Existence and non-emptiness of `paper/generated/macros.tex`, all 6 tables, and all 6 PDFs.
  2. Strict zero NaN/Inf/None/null leakage in generated `.tex` macros and tables.
  3. Balanced LaTeX braces, unique macro names, and valid booktabs tabular structure.
  4. Strict JSON compliance (no NaN/Infinity constants) and rule-based verdicts in `verdict_report.json`.
  5. Exact Weil height identity present in `macros.tex` and all Gate-4 markdown reports.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
ANALYSIS_DIR = REPO_ROOT / "analysis"
PAPER_GEN_DIR = REPO_ROOT / "paper" / "generated"

EXPECTED_TABLES = [
    "table_h1_collapse.tex",
    "table_h2_wd0_ladder.tex",
    "table_h3_fixed_vs_float.tex",
    "table_h4_llc_coupling.tex",
    "table_h5_mechanism_showdown.tex",
    "table_negative_controls.tex",
]

EXPECTED_FIGURES = [
    "fig1_h1_phase_diagram.pdf",
    "fig2_h5_mechanism_showdown.pdf",
    "fig3_h3_product_formula_trajectories.pdf",
    "fig4_h2_wd0_ladder.pdf",
    "fig5_h4_llc_trajectories_and_scatter.pdf",
    "fig6_negative_controls.pdf",
]

VALID_VERDICTS = {"SUPPORTED", "MIXED / PARTIAL", "FALSIFIED"}
BAD_NUMERIC_RE = re.compile(r"(?<![A-Za-z\\])(?:nan|inf|none|null)(?![A-Za-z])", re.IGNORECASE)


def _check_balanced_braces(text: str, path: Path) -> None:
    depth = 0
    escaped = False
    for ch in text:
        if escaped:
            escaped = False
            continue
        if ch == "\\":
            escaped = True
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            assert depth >= 0, f"Unmatched closing brace in {path}"
    assert depth == 0, f"Unclosed braces (depth={depth}) in {path}"


def test_generated_files_exist_and_nonempty() -> None:
    macros_path = PAPER_GEN_DIR / "macros.tex"
    assert macros_path.exists() and macros_path.stat().st_size > 200

    for fname in EXPECTED_TABLES:
        p = PAPER_GEN_DIR / "tables" / fname
        assert p.exists(), f"Missing generated table: {p}"
        assert p.stat().st_size > 200, f"Generated table appears empty: {p}"

    for fname in EXPECTED_FIGURES:
        p = PAPER_GEN_DIR / "figures" / fname
        assert p.exists(), f"Missing generated figure: {p}"
        assert p.stat().st_size > 5_000, f"Generated PDF suspiciously small: {p}"
        head = p.read_bytes()[:8]
        assert head.startswith(b"%PDF-"), f"Invalid PDF header in {p}: {head!r}"


def test_macros_no_nans_infs_and_unique_names() -> None:
    macros_path = PAPER_GEN_DIR / "macros.tex"
    content = macros_path.read_text(encoding="utf-8")
    _check_balanced_braces(content, macros_path)

    # Strip comment lines before checking for NaN/Inf tokens
    body_lines = [ln for ln in content.splitlines() if not ln.lstrip().startswith("%")]
    body = "\n".join(body_lines)
    matches = BAD_NUMERIC_RE.findall(body)
    assert not matches, f"Forbidden NaN/Inf/None/null token(s) in {macros_path}: {matches}"

    # Verify Weil height identity macro is exact
    assert r"\ln \max(|p|, |q|) = \ln \max(1, |w|_\infty) + \sum_{\ell\text{ prime}} \ln \max(1, |w|_\ell)" in body

    # Check unique macro names
    macro_names = re.findall(r"\\newcommand\{\\([A-Za-z]+)\}", body)
    assert len(macro_names) >= 25, f"Expected >=25 generated macros, got {len(macro_names)}"
    assert len(macro_names) == len(set(macro_names)), "Duplicate macro definitions in macros.tex"


@pytest.mark.parametrize("fname", EXPECTED_TABLES)
def test_tables_no_nans_infs_and_valid_booktabs(fname: str) -> None:
    path = PAPER_GEN_DIR / "tables" / fname
    content = path.read_text(encoding="utf-8")
    _check_balanced_braces(content, path)

    body_lines = [ln for ln in content.splitlines() if not ln.lstrip().startswith("%")]
    body = "\n".join(body_lines)
    matches = BAD_NUMERIC_RE.findall(body)
    assert not matches, f"Forbidden NaN/Inf/None/null token(s) in {path}: {matches}"

    assert r"\begin{tabular}" in body
    assert r"\toprule" in body
    assert r"\midrule" in body
    assert r"\bottomrule" in body
    assert r"\end{tabular}" in body


def test_verdict_report_json_and_markdown_reports() -> None:
    json_path = ANALYSIS_DIR / "verdict_report.json"
    assert json_path.exists()

    def _reject_nonfinite(tok: str) -> None:
        raise ValueError(f"Non-standard JSON constant encountered: {tok}")

    with json_path.open("r", encoding="utf-8") as f:
        vr = json.load(f, parse_constant=_reject_nonfinite)

    assert vr["n_runs"] == 192
    assert vr["H1"]["verdict"] in VALID_VERDICTS
    assert vr["H2"]["verdict"] in VALID_VERDICTS
    assert vr["H3"]["h3a_verdict"] in VALID_VERDICTS
    assert vr["H3"]["h3b_verdict"] in VALID_VERDICTS
    assert vr["H4"]["verdict"] in VALID_VERDICTS
    assert vr["H5"]["verdict"] in VALID_VERDICTS

    exact_id = "h(p/q) = ln max(|p|, |q|) = ln max(1, |w|_∞) + Σ_{ℓ prime} ln max(1, |w|_ℓ)"
    for md_name in ("INTEGRITY_AUDIT.md", "VERDICT.md", "ADVERSARIAL_AUDIT.md"):
        p = ANALYSIS_DIR / md_name
        assert p.exists(), f"Missing Gate-4 report: {p}"
        txt = p.read_text(encoding="utf-8")
        assert exact_id in txt, f"Exact Weil height identity missing from {md_name}"
