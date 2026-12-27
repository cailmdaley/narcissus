"""Unit tests for cat_pcl.CatalogAccumulator."""
import healpy as hp
import numpy as np
import pymaster as nmt

from cat_pcl import CatalogAccumulator, make_linear_bins


def test_chunked_matches_monolithic():
    rng = np.random.default_rng(123)
    n = 40_000
    ra = rng.uniform(0.0, 60.0, n)
    dec = rng.uniform(-40.0, -5.0, n)
    w = rng.uniform(0.5, 2.0, n)
    g1 = rng.normal(0.0, 0.25, n)
    g2 = rng.normal(0.0, 0.25, n)

    lmax = 256
    bn = make_linear_bins(lmax=lmax, ell_min=2, dell=32)

    f_ref = nmt.NmtFieldCatalog((ra, dec), w, (-g1, g2), lmax=lmax, lonlat=True, spin=2)
    wsp_ref = nmt.NmtWorkspace.from_fields(f_ref, f_ref, bn)
    cl_ref = wsp_ref.decouple_cell(nmt.compute_coupled_cell(f_ref, f_ref))

    acc = CatalogAccumulator(lmax=lmax)
    acc.add_chunk(ra, dec, w, g1, g2, sub_chunk=13_000)
    wsp = acc.build_workspace(bn)
    cl = acc.decouple(wsp)

    rel_ee = np.max(np.abs(cl[0] - cl_ref[0])) / np.max(np.abs(cl_ref[0]))
    rel_bb = np.max(np.abs(cl[3] - cl_ref[3])) / np.max(np.abs(cl_ref[3]))
    assert rel_ee < 1e-5, f"EE mismatch {rel_ee}"
    assert rel_bb < 1e-5, f"BB mismatch {rel_bb}"


def test_leave_one_out_subtraction():
    rng = np.random.default_rng(456)
    n = 30_000
    ra = rng.uniform(0.0, 60.0, n)
    dec = rng.uniform(-40.0, -5.0, n)
    w = rng.uniform(0.5, 2.0, n)
    g1 = rng.normal(0.0, 0.25, n)
    g2 = rng.normal(0.0, 0.25, n)
    reg = (ra > 40.0)

    lmax = 128
    bn = make_linear_bins(lmax=lmax, ell_min=2, dell=32)

    acc_all = CatalogAccumulator(lmax=lmax)
    acc_all.add_chunk(ra, dec, w, g1, g2)
    acc_reg = CatalogAccumulator(lmax=lmax)
    acc_reg.add_chunk(ra[reg], dec[reg], w[reg], g1[reg], g2[reg])

    acc_loo = CatalogAccumulator(lmax=lmax)
    acc_loo.add_accumulator(acc_all, sign=1.0)
    acc_loo.add_accumulator(acc_reg, sign=-1.0)
    cl_loo = acc_loo.decouple(acc_loo.build_workspace(bn))

    acc_dir = CatalogAccumulator(lmax=lmax)
    acc_dir.add_chunk(ra[~reg], dec[~reg], w[~reg], g1[~reg], g2[~reg])
    cl_dir = acc_dir.decouple(acc_dir.build_workspace(bn))

    rel_bb = np.max(np.abs(cl_loo[3] - cl_dir[3])) / np.max(np.abs(cl_dir[3]))
    assert rel_bb < 1e-5, f"LOO BB mismatch {rel_bb}"


def test_pure_e_sign_convention():
    """Verify (-g1, +g2) recovers pure-E input power in EE with BB << EE."""
    lmax = 128
    nside = 128
    cl_in = np.zeros(lmax + 1)
    ells = np.arange(2, lmax + 1)
    cl_in[2:] = 1e-6 * (ells / 50.0) ** (-1.0)
    np.random.seed(7)
    alm_e = hp.synalm(cl_in, lmax=lmax, new=True)
    # healpy alm2map_spin returns (Q, U); DES convention has g1 = -Q, g2 = +U
    q_map, u_map = hp.alm2map_spin([alm_e, np.zeros_like(alm_e)], nside, 2, lmax)

    rng = np.random.default_rng(7)
    n = 150_000
    ra = rng.uniform(0.0, 360.0, n)
    dec = np.degrees(np.arcsin(rng.uniform(-1.0, 1.0, n)))
    pix = hp.ang2pix(nside, ra, dec, lonlat=True)
    g1 = -q_map[pix]
    g2 = u_map[pix]
    w = np.ones(n)

    bn = make_linear_bins(lmax=lmax, ell_min=2, dell=16)
    acc = CatalogAccumulator(lmax=lmax)
    acc.add_chunk(ra, dec, w, g1, g2)
    cl = acc.decouple(acc.build_workspace(bn))
    ee_mean = np.mean(cl[0][2:6])
    bb_mean = np.mean(np.abs(cl[3][2:6]))
    assert ee_mean > 0.5e-6, f"Expected positive EE, got {ee_mean}"
    assert bb_mean < 0.05 * ee_mean, f"Excess E->B leakage: BB={bb_mean}, EE={ee_mean}"


if __name__ == "__main__":
    test_chunked_matches_monolithic()
    test_leave_one_out_subtraction()
    test_pure_e_sign_convention()
    print("ALL TESTS PASSED")
