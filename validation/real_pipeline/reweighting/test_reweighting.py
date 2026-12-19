"""Unit and integration tests for real-population reweighting analysis."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest

from .analyze import (
    _cell_centers_log,
    compute_omega,
    reweight_m_with_jk,
)
from .stats import G_IN, mean_form_m


def _make_synthetic_cell_sums(
    nt: int = 20, nc: int = 12, m_true: float = -0.02, seed: int = 42
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build synthetic per-tile x per-cell sums with known true m per cell."""
    rng = np.random.default_rng(seed)
    n_ns = rng.uniform(50.0, 200.0, size=(nt, 4, nc))
    w_mean = rng.uniform(5.0, 15.0, size=(1, 1, 1, nc))
    w_br = np.broadcast_to(n_ns[:, :, None, :] * w_mean, (nt, 4, 5, nc)).copy()
    # Constant response R_sh = 0.8, R_sel = 0 (same E/W on sheared branches)
    r_sh = 0.8
    rg = w_br[:, :, 0, None, :] * r_sh * np.ones((1, 1, 2, 1))
    # Per-cell m_c varies around m_true
    m_c = m_true + np.linspace(-0.03, 0.03, nc)
    g_in_arm = np.array(
        [[G_IN, 0.0], [-G_IN, 0.0], [0.0, G_IN], [0.0, -G_IN]], dtype=np.float64
    )
    # e_mean[a, j, c] = r_sh * (1 + m_c) * g_in_arm[a, j] + small tile noise
    noise = rng.normal(0.0, 1e-4, size=(nt, 4, 2, nc))
    e_mean = (
        r_sh * (1.0 + m_c[None, None, None, :]) * g_in_arm[None, :, :, None] + noise
    )
    e_br = w_br[:, :, :, None, :] * e_mean[:, :, None, :, :]
    return w_br, e_br, rg, n_ns


def test_mean_form_m_scale_invariance() -> None:
    w_br, e_br, rg, _ = _make_synthetic_cell_sums(nt=10, nc=8, seed=7)
    omega = np.linspace(0.5, 2.5, 8)
    r1 = mean_form_m(w_br.sum(0), e_br.sum(0), rg.sum(0), omega=omega)
    r2 = mean_form_m(w_br.sum(0), e_br.sum(0), rg.sum(0), omega=omega * 17.3)
    assert np.isclose(r1["m"], r2["m"], atol=1e-12)
    assert np.isclose(r1["R_total"], r2["R_total"], atol=1e-12)


def test_vectorized_jk_matches_explicit_loop() -> None:
    w_br, e_br, rg, n_ns = _make_synthetic_cell_sums(nt=15, nc=6, seed=11)
    target = np.array([10.0, 20.0, 30.0, 15.0, 25.0, 5.0])
    res = reweight_m_with_jk(
        w_br,
        e_br,
        rg,
        n_ns,
        target,
        ratio_mode="weight",
        sparse_policy="drop_0",
        compute_dynamic_jk=True,
    )
    # Explicit leave-one-tile-out loop for fixed omega
    omega = res["omega"]
    jk_ref = []
    for i in range(15):
        mask = np.arange(15) != i
        jk_ref.append(
            mean_form_m(w_br[mask].sum(0), e_br[mask].sum(0), rg[mask].sum(0), omega=omega)["m"]
        )
    jk_ref_arr = np.array(jk_ref)
    err_ref = float(np.sqrt(14.0 / 15.0 * np.sum((jk_ref_arr - jk_ref_arr.mean()) ** 2)))
    assert np.allclose(res["m_jk"], jk_ref_arr, atol=1e-12)
    assert np.isclose(res["m_err"], err_ref, atol=1e-12)

    # Explicit leave-one-tile-out loop for dynamic omega
    jk_dyn_ref = []
    for i in range(15):
        mask = np.arange(15) != i
        w_sim = w_br[mask, :, 0, :].sum(0).mean(0)
        n_sim = n_ns[mask].sum(0).mean(0)
        om_i, _ = compute_omega(target, w_sim, n_sim, sparse_policy="drop_0")
        jk_dyn_ref.append(
            mean_form_m(w_br[mask].sum(0), e_br[mask].sum(0), rg[mask].sum(0), omega=om_i)["m"]
        )
    jk_dyn_arr = np.array(jk_dyn_ref)
    err_dyn_ref = float(np.sqrt(14.0 / 15.0 * np.sum((jk_dyn_arr - jk_dyn_arr.mean()) ** 2)))
    assert np.allclose(res["m_jk_dyn"], jk_dyn_arr, atol=1e-12)
    assert np.isclose(res["m_err_dyn"], err_dyn_ref, atol=1e-12)


def test_sparse_policies_drop_cap_merge() -> None:
    target = np.array([10.0, 10.0, 50.0, 30.0])
    sim_den = np.array([100.0, 100.0, 100.0, 5.0])
    n_sim = np.array([500.0, 500.0, 500.0, 10.0])
    coords = _cell_centers_log(np.array([20.0]), np.array([1.2]))

    om_drop, d_drop = compute_omega(target, sim_den, n_sim, sparse_policy="drop_20")
    assert om_drop[3] == 0.0
    assert d_drop["n_cells_dropped"] == 1
    assert np.isclose(d_drop["real_frac_le_20"], 0.30)

    om_merge, d_merge = compute_omega(
        target, sim_den, n_sim, sparse_policy="merge_20", cell_coords=coords
    )
    assert om_merge[3] == 0.0
    assert d_merge["real_frac_dropped"] == 0.0
    # Cell 3 (high snr, high size) merges into a populated neighbor, increasing total weight there
    assert np.isclose((om_merge * sim_den).sum(), sim_den.sum())

    om_cap, _ = compute_omega(target, sim_den, n_sim, sparse_policy="cap_5")
    assert om_cap[3] > 0.0
    # Uncapped ratio for cell 3 is (30/100)/(5/305)=18.3, cell 0 is (10/100)/(100/305)=0.305.
    # Capping cell 3 at 5.0 gives ratio om_cap[3] / om_cap[0] == 5.0 / 0.305.
    assert np.isclose(om_cap[3] / om_cap[0], 5.0 / ((10.0 / 100.0) / (100.0 / 305.0)))


def test_extract_real_occupancy_strictly_blind() -> None:
    """AST guard: real-catalogue extractor never reads shear columns or blind file."""
    src_path = Path(__file__).with_name("extract_real_occupancy.py")
    tree = ast.parse(src_path.read_text())
    forbidden = {"e1", "e2", "g1", "g2", "R_DIAG", "unions.blind.json"}
    found_literals = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            found_literals.add(node.value)
    assert not (found_literals & forbidden), f"Forbidden literals: {found_literals & forbidden}"


def test_audit_json_route_a_and_gap_closure_if_present() -> None:
    audit_path = Path(__file__).with_name("results") / "reweighting_audit.json"
    if not audit_path.exists():
        pytest.skip("reweighting_audit.json not yet generated")
    import json

    audit = json.loads(audit_path.read_text())
    # Exact Route A reproduction within 0.01 x 10^-3
    for b in ("bin1", "bin2", "bin3", "bin4"):
        row = audit["route_a_reproduction"][b]
        assert abs(row["diff_m"]) < 1e-5, f"Route A mismatch in {b}: {row['diff_m']}"
        # Algebraic sum of telescoping gap steps equals total Route A - Route B
        tot = audit["gap_decomposition_route_b_to_a"]["deltas"][
            "total_route_a_minus_route_b"
        ][b]
        assert np.isclose(tot["dm"], tot["sum_of_steps"], atol=1e-12)
