"""Record-integrity, ``@sc`` contract, ``Values:`` pin, and failure-injection tests.

Runs in <1 s with PyYAML + stdlib only (no JAX, ducc0, or cluster data).
Includes negative failure-injection tests proving every check fails for its
stated reason when a claim drifts or a contract breaks.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tests.helpers.decisions import (
    decision_ids,
    decision_marker_errors,
    import_violations,
    load_record,
    recipe_errors,
    repository_errors,
    scan_tags,
    tag_errors,
    universe_errors,
    value_errors,
)


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


@pytest.fixture(scope="module")
def repo_state():
    record = load_record(REPO_ROOT / "astra.yaml")
    tags, parse_errors = scan_tags(REPO_ROOT)
    return record, tags, parse_errors


# ---------------------------------------------------------------------------
# Live repository integrity checks
# ---------------------------------------------------------------------------


def test_astra_record_loads_all_subanalyses(repo_state) -> None:
    record, _, _ = repo_state
    ids = decision_ids(record)
    assert len(ids) >= 35
    assert "spin2_convention" in ids
    assert "lightcone_engine.born_integration" in ids
    assert "observe_and_transfer.transfer_emulator_architecture" in ids
    assert "end_to_end_studies.autodiff_verification_gate" in ids


def test_repository_sc_tags_and_bidirectional_citations(repo_state) -> None:
    record, tags, parse_errors = repo_state
    assert parse_errors == []
    assert len(tags) >= 100
    assert tag_errors(tags, record) == []


def test_repository_pinned_values_match_code(repo_state) -> None:
    record, tags, parse_errors = repo_state
    assert parse_errors == []
    assert value_errors(tags, record, REPO_ROOT) == []


def test_repository_pytest_decision_markers_cover_all_decisions(repo_state) -> None:
    record, _, _ = repo_state
    assert decision_marker_errors(REPO_ROOT, record, require_all=True) == []


def test_repository_contracts_import_boundaries() -> None:
    assert import_violations(REPO_ROOT) == []


def test_repository_universes_are_complete_and_valid(repo_state) -> None:
    record, _, _ = repo_state
    assert universe_errors(record) == []


def test_repository_validate_cli_recipes_parse_and_targets_exist(repo_state) -> None:
    record, _, _ = repo_state
    assert recipe_errors(record, REPO_ROOT) == []


def test_full_repository_record_integrity(repo_state) -> None:
    record, tags, parse_errors = repo_state
    assert parse_errors == []
    assert tag_errors(tags, record) == []
    assert value_errors(tags, record, REPO_ROOT) == []
    assert decision_marker_errors(REPO_ROOT, record, require_all=True) == []
    assert import_violations(REPO_ROOT) == []
    assert universe_errors(record) == []
    assert recipe_errors(record, REPO_ROOT) == []
    assert callable(repository_errors)


# ---------------------------------------------------------------------------
# Negative / failure-injection tests (every check must be seen to fail)
# ---------------------------------------------------------------------------


def test_injected_value_drift_fails_value_check(tmp_path: Path) -> None:
    _write(
        tmp_path / "astra.yaml",
        """
spec_version: "0.1.0"
decisions:
  quad:
    label: Born quadrature nodes
    rationale: "Uses 16 nodes. Values: born_weights::n_quad = 16."
    options:
      q16: {label: 16 nodes}
universes:
  committed:
    decisions: {quad: q16}
""",
    )
    _write(
        tmp_path / "src" / "mod.py",
        "# @sc [decision:quad]\ndef born_weights(n_quad=8):\n    return n_quad\n",
    )
    record = load_record(tmp_path / "astra.yaml")
    tags, errs = scan_tags(tmp_path)
    assert errs == []
    v_errs = value_errors(tags, record, tmp_path)
    assert len(v_errs) == 1
    assert "Values mismatch" in v_errs[0]
    assert "born_weights::n_quad" in v_errs[0]


def test_injected_deleted_site_fails_value_and_citation_checks(tmp_path: Path) -> None:
    _write(
        tmp_path / "astra.yaml",
        """
spec_version: "0.1.0"
decisions:
  floor:
    label: Correlation floor
    rationale: "Pins floor. Values: CORRELATION_FLOOR = 0.01."
    options:
      f01: {label: 0.01}
universes:
  committed:
    decisions: {floor: f01}
""",
    )
    _write(tmp_path / "src" / "mod.py", "CORRELATION_FLOOR = 0.01\n")
    record = load_record(tmp_path / "astra.yaml")
    tags, errs = scan_tags(tmp_path)
    assert errs == []
    assert any("has no @sc-tagged code site" in e for e in tag_errors(tags, record))
    assert any("resolved to 0 tagged sites" in e for e in value_errors(tags, record, tmp_path))


def test_injected_unknown_decision_and_duplicate_contract_id_fail(tmp_path: Path) -> None:
    _write(
        tmp_path / "astra.yaml",
        """
spec_version: "0.1.0"
decisions:
  known:
    label: Known
    options: {a: {label: A}}
universes:
  committed:
    decisions: {known: a}
""",
    )
    _write(
        tmp_path / "src" / "mod.py",
        "# @sc [decision:known,label:invariant] same-id\n"
        "# First contract.\n"
        "A = 1\n\n"
        "# @sc [decision:bogus,label:invariant] same-id\n"
        "# Second contract.\n"
        "B = 2\n",
    )
    record = load_record(tmp_path / "astra.yaml")
    tags, parse_errs = scan_tags(tmp_path)
    assert any("duplicate local-contract id same-id" in e for e in parse_errs)
    assert any("unknown decision 'bogus'" in e for e in tag_errors(tags, record))


def test_injected_indented_tag_inside_function_fails(tmp_path: Path) -> None:
    _write(
        tmp_path / "src" / "mod.py",
        "def f():\n    # @sc [decision:known]\n    return 1\n",
    )
    _, parse_errs = scan_tags(tmp_path)
    assert any("indented @sc comment governs nothing" in e for e in parse_errs)


def test_injected_bad_pytest_decision_marker_fails(tmp_path: Path) -> None:
    _write(
        tmp_path / "astra.yaml",
        """
spec_version: "0.1.0"
decisions:
  real_choice:
    label: Real
    options: {a: {label: A}}
universes:
  committed:
    decisions: {real_choice: a}
""",
    )
    _write(
        tmp_path / "tests" / "test_sample.py",
        'import pytest\npytestmark = pytest.mark.decision("nonexistent")\n',
    )
    record = load_record(tmp_path / "astra.yaml")
    m_errs = decision_marker_errors(tmp_path, record, require_all=True)
    assert any("unknown decision 'nonexistent'" in e for e in m_errs)
    assert any("real_choice" in e and "no pytest.mark.decision" in e for e in m_errs)


def test_injected_import_boundary_violation_fails(tmp_path: Path) -> None:
    _write(
        tmp_path / "src" / "narcissus" / "CONTRACTS",
        "@sc [label:boundary] no-ducc-in-cosmology\n"
        "forbid: narcissus.cosmology.* -> ducc0*\n",
    )
    _write(
        tmp_path / "src" / "narcissus" / "cosmology" / "bad.py",
        "import ducc0\n",
    )
    v = import_violations(tmp_path)
    assert len(v) == 1
    assert "no-ducc-in-cosmology" in v[0]
    assert "ducc0" in v[0]


def test_injected_excluded_universe_option_fails(tmp_path: Path) -> None:
    _write(
        tmp_path / "astra.yaml",
        """
spec_version: "0.1.0"
decisions:
  mode:
    label: Mode
    options:
      good: {label: Good}
      bad: {label: Bad, excluded: "Biases convergence."}
universes:
  committed:
    decisions: {mode: bad}
""",
    )
    record = load_record(tmp_path / "astra.yaml")
    u_errs = universe_errors(record)
    assert any("excluded option mode:bad" in e for e in u_errs)


def test_injected_init_import_and_attribute_alias_violations_fail(tmp_path: Path) -> None:
    _write(
        tmp_path / "src" / "narcissus" / "CONTRACTS",
        "@sc [label:boundary] no-ducc-in-cosmology\n"
        "forbid: narcissus.cosmology* -> ducc0*\n\n"
        "@sc [label:boundary] no-handlers-in-recipes\n"
        "forbid: narcissus.recipes* -> numpyro.handlers*\n",
    )
    _write(tmp_path / "src" / "narcissus" / "cosmology" / "__init__.py", "import ducc0\n")
    _write(
        tmp_path / "src" / "narcissus" / "recipes" / "r.py",
        "import numpyro\ndef f():\n    return numpyro.handlers.seed\n",
    )
    v = import_violations(tmp_path)
    assert any("no-ducc-in-cosmology" in item for item in v)
    assert any("no-handlers-in-recipes" in item for item in v)


def test_injected_bytes_vs_str_and_posonly_param_checks(tmp_path: Path) -> None:
    _write(
        tmp_path / "astra.yaml",
        """
spec_version: "0.1.0"
decisions:
  meta:
    label: Meta
    rationale: 'Pin bytes and posonly default. Values: KEY = b"k"; fn::b = 2.'
    options: {a: {label: A}}
universes:
  committed:
    decisions: {meta: a}
""",
    )
    _write(
        tmp_path / "src" / "mod.py",
        '# @sc [decision:meta]\nKEY = "k"\n\n'
        "# @sc [decision:meta]\ndef fn(a=1, /, b=9):\n    return a + b\n",
    )
    record = load_record(tmp_path / "astra.yaml")
    tags, errs = scan_tags(tmp_path)
    assert errs == []
    v_errs = value_errors(tags, record, tmp_path)
    assert len(v_errs) == 2
    assert any("KEY" in e for e in v_errs)
    assert any("fn::b" in e for e in v_errs)


def test_injected_class_method_marker_and_missing_subanalysis_fail(tmp_path: Path) -> None:
    _write(
        tmp_path / "astra.yaml",
        """
spec_version: "0.1.0"
analyses:
  missing_stage: {path: analyses/missing_stage}
decisions:
  d:
    label: D
    options: {a: {label: A}}
universes:
  committed:
    decisions: {d: a}
""",
    )
    with pytest.raises(FileNotFoundError, match="missing_stage"):
        load_record(tmp_path / "astra.yaml")

    _write(
        tmp_path / "tests" / "test_cls.py",
        'import pytest\nclass TestX:\n    @pytest.mark.decision("ghost")\n    def test_a(self):\n        pass\n',
    )
    errs = decision_marker_errors(tmp_path, {"decisions": {"d": {}}}, require_all=False)
    assert any("unknown decision 'ghost'" in e for e in errs)


def test_validate_cli_parsing_stale_artifact_refusal_and_samefile(tmp_path: Path) -> None:
    from narcissus._validate_cli import main as cli_main, parse_args

    args, extra = parse_args(
        ["validate_theory.py", "--artifact", "validation/results/theory_validation.json", "--out", "/tmp/o.json", "--", "--flag", "1"]
    )
    assert args.target == "validate_theory.py"
    assert args.out == "/tmp/o.json"
    assert args.artifact == "validation/results/theory_validation.json"
    assert extra == ["--flag", "1"]

    # Stale artifact refusal: script exits 0 without touching existing artifact.
    _write(tmp_path / "pyproject.toml", "[project]\nname='x'\n")
    _write(tmp_path / "validation" / "noop.py", "print('noop')\n")
    stale = _write(tmp_path / "validation" / "results" / "out.json", '{"old": true}\n')
    with pytest.raises(RuntimeError, match="refusing to copy stale artifact"):
        cli_main(
            [
                "noop.py",
                "--repo-root",
                str(tmp_path),
                "--artifact",
                "validation/results/out.json",
                "--out",
                str(tmp_path / "copied.json"),
            ]
        )

    # Fresh write + same-file destination succeeds without SameFileError.
    _write(
        tmp_path / "validation" / "writer.py",
        "from pathlib import Path\nPath('validation/results/out.json').write_text('{\"new\": 1}\\n')\n",
    )
    rc = cli_main(
        [
            "writer.py",
            "--repo-root",
            str(tmp_path),
            "--artifact",
            "validation/results/out.json",
            "--out",
            str(stale),
        ]
    )
    assert rc == 0
    assert '"new": 1' in stale.read_text()
