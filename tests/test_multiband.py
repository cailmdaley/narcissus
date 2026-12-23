"""Tests for 6-band UNIONS sampling."""

from __future__ import annotations

import inspect

import numpy as np

from narcissus.images.multiband_sampling import (
    UNIONS_BANDS,
    UNIONS_EXTINCTION_RATIOS,
    UNIONS_ZEROPOINTS,
    compute_galaxy_chromatic_moments,
    make_multiband_paired_arms,
    native_object_id,
    sample_multiband_tile,
)


def test_interface_contract_constants():
    """Verify contract v1 band order, zero points, extinction ratios, and OBJECT_ID."""
    assert UNIONS_BANDS == ("u", "g", "r", "i", "z", "z2")
    assert UNIONS_ZEROPOINTS == {"u": 30.0, "g": 27.0, "r": 30.0, "i": 30.0, "z": 27.0, "z2": 30.0}
    assert UNIONS_EXTINCTION_RATIOS == {
        "u": 4.239,
        "g": 3.303,
        "r": 2.285,
        "i": 1.698,
        "z": 1.263,
        "z2": 1.263,
    }
    # OBJECT_ID = 10**12 + TILE_ID * 10**6 + NUMBER
    assert native_object_id("187.257", 42) == 10**12 + 187257 * 10**6 + 42
    assert native_object_id("005.012", 1) == 10**12 + 5012 * 10**6 + 1


def test_multiband_sampler_population_and_paired_arms():
    """Verify 6-band UNIONS sampler invariants, clean Poisson default, chromatic moments, clustering, and paired arms."""
    assert inspect.signature(sample_multiband_tile).parameters["cluster_pair_fraction"].default == 0.0
    cat = sample_multiband_tile(
        tile_id="187.257",
        nx=1024,
        ny=1024,
        seed=17,
        cluster_pair_fraction=0.12,
        include_faint_bg=True,
        bulge_disc=True,
    )
    assert cat.truth.metadata.bands == UNIONS_BANDS
    assert len(cat) > 100
    is_star = cat.truth["object_type"] == 1
    is_prim_gal = (cat.truth["object_type"] == 0) & (~cat.is_faint_bg)
    assert np.any(is_star) and np.any(is_prim_gal) and np.any(cat.is_faint_bg)

    # Bulge + disc fluxes conserve total 6-band flux exactly
    f_tot = cat.fluxes_nmgy(dereddened=False)
    np.testing.assert_allclose(
        cat.bulge_flux_nmgy[is_prim_gal] + cat.disc_flux_nmgy[is_prim_gal],
        f_tot[is_prim_gal],
        rtol=1e-5,
    )
    # Chromatic moments sit in physical MegaCam r.MP9602 bounds
    assert np.all(np.isfinite(cat.b_ln_true)) and np.all(np.isfinite(cat.v_dcr_true))
    assert np.all(np.abs(cat.b_ln_true) < 0.08)
    assert np.all((cat.v_dcr_true > 1e-4) & (cat.v_dcr_true < 1e-2))

    # Redder template (0) vs bluer template (4) at z=0.2 must have lower b_ln (redder lam_eff > lam_ref)
    w_red = np.array([[1.0, 0.0, 0.0, 0.0, 0.0]])
    w_blue = np.array([[0.0, 0.0, 0.0, 0.0, 1.0]])
    b_red, _ = compute_galaxy_chromatic_moments(np.array([0.2]), w_red)
    b_blue, _ = compute_galaxy_chromatic_moments(np.array([0.2]), w_blue)
    assert float(b_blue[0]) > float(b_red[0]) + 0.005

    # Paired arms lock stars and flip e_int on rot90
    arms = make_multiband_paired_arms(cat, dg=0.02, include_rot90=True)
    assert set(arms.keys()) == {"noshear", "1p", "1m", "noshear_rot90", "1p_rot90", "1m_rot90"}
    np.testing.assert_allclose(arms["1p"].truth["gamma1"][is_prim_gal], 0.02)
    np.testing.assert_allclose(arms["1m"].truth["gamma1"][is_prim_gal], -0.02)
    np.testing.assert_allclose(arms["1p"].truth["gamma1"][is_star], 0.0)
    np.testing.assert_allclose(arms["1p"].x_px[is_star], cat.x_px[is_star])
    np.testing.assert_allclose(arms["noshear_rot90"].truth["e1_int"][is_prim_gal], -cat.truth["e1_int"][is_prim_gal])
