"""Parity, analytic-limit, SPHEREx/LSx photo-z, and JAX autodiff tests for `narcissus.fullshape.window`."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.special import erf, j1

from narcissus.fullshape import window as fsw

pytestmark = pytest.mark.decision("fullshape_clustering.fullshape_window_and_cov")

jax.config.update("jax_enable_x64", True)


# ---------------------------------------------------------------------------
# 1. Wigner 3j & Gaunt Legendre couplings (Wilson et al. 2017 / pypower)
# ---------------------------------------------------------------------------


def test_gaunt_couplings_match_wilson2017():
    # Wilson et al. (2017) eqs. (17)-(19) / pypower convention
    assert math.isclose(fsw._gaunt_legendre_coupling(0, 0, 0), 1.0, rel_tol=1e-14)
    assert math.isclose(fsw._gaunt_legendre_coupling(0, 2, 2), 1.0 / 5.0, rel_tol=1e-14)
    assert math.isclose(fsw._gaunt_legendre_coupling(0, 4, 4), 1.0 / 9.0, rel_tol=1e-14)
    assert math.isclose(fsw._gaunt_legendre_coupling(2, 0, 2), 1.0, rel_tol=1e-14)
    assert math.isclose(fsw._gaunt_legendre_coupling(2, 2, 0), 1.0, rel_tol=1e-14)
    assert math.isclose(fsw._gaunt_legendre_coupling(2, 2, 2), 2.0 / 7.0, rel_tol=1e-14)
    assert math.isclose(fsw._gaunt_legendre_coupling(2, 2, 4), 2.0 / 7.0, rel_tol=1e-14)
    assert math.isclose(fsw._gaunt_legendre_coupling(2, 4, 2), 2.0 / 7.0, rel_tol=1e-14)
    assert math.isclose(fsw._gaunt_legendre_coupling(2, 4, 4), 100.0 / 693.0, rel_tol=1e-14)
    assert math.isclose(fsw._gaunt_legendre_coupling(2, 4, 6), 25.0 / 143.0, rel_tol=1e-14)
    # Triangle / parity selection rules
    assert fsw._gaunt_legendre_coupling(0, 2, 0) == 0.0
    assert fsw._gaunt_legendre_coupling(0, 2, 1) == 0.0
    assert math.isclose(fsw._gaunt_legendre_coupling(2, 1, 1), 2.0 / 3.0, rel_tol=1e-14)


# ---------------------------------------------------------------------------
# 2. Pure-JAX FFTLog Spherical Hankel Transform
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("ell", [0, 1, 2, 3, 4, 5])
def test_fftlog_spherical_hankel_gaussian_analytic(ell):
    """Exact analytic test: int_0^inf dr r^{2+ell} exp(-r^2/(2 R^2)) j_ell(k r)
    = sqrt(pi/2) * R^{2 ell + 3} * k^ell * exp(-k^2 R^2 / 2)."""
    R = 15.0
    r = jnp.asarray(np.geomspace(1e-5, 1e3, 512))
    f = (r**ell) * jnp.exp(-0.5 * (r / R) ** 2)
    k, F = fsw.fftlog_spherical_hankel(r, f, ell=ell)
    exact = math.sqrt(math.pi / 2.0) * (R ** (2 * ell + 3)) * (k**ell) * jnp.exp(-0.5 * (k * R) ** 2)

    # Check over the well-supported k range where signal is > 1e-4 of peak.
    peak = jnp.max(jnp.abs(exact))
    mask = jnp.abs(exact) > 1e-4 * peak
    rel_err = jnp.max(jnp.abs(F[mask] - exact[mask]) / peak)
    assert float(rel_err) < 1e-6


def test_pk_xi_roundtrip_even_and_odd():
    k = jnp.asarray(np.geomspace(1e-4, 2.0, 512))
    ells = (0, 1, 2, 3, 4)
    R = 25.0
    # Smooth well-behaved test spectra for each ell
    pk = jnp.stack(
        [((k * R) ** ell) * jnp.exp(-0.5 * (k * R) ** 2) * 1e4 for ell in ells],
        axis=0,
    )
    s = jnp.asarray(np.geomspace(1e-2, 1e3, 1024))  # xi vanishes long before, down to the transform's 1e-7 of xi(0)
    xi = fsw.pk_to_xi_multipoles(k, pk, s, ells=ells, n_fftlog=1024)
    _, pk_rt = fsw.xi_to_pk_multipoles(s, xi, ells=ells, k_out=k, n_fft=1024)

    for i, ell in enumerate(ells):
        peak = float(jnp.max(jnp.abs(pk[i])))
        mask = (k >= 0.005) & (k <= 0.5)
        err = float(jnp.max(jnp.abs(pk_rt[i, mask] - pk[i, mask]))) / peak
        assert err < 1e-3, f"Round-trip failed for ell={ell}: rel err={err}"


# ---------------------------------------------------------------------------
# 3. 3D Survey Window Matrix & Integral Constraints (GIC / RIC)
# ---------------------------------------------------------------------------


def test_window_matrix_analytic_gaussian_isotropic():
    """Compare W_{00}(k, k') against exact closed-form Gaussian window convolution."""
    R = 80.0  # Mpc/h survey scale
    k_in = jnp.asarray(np.geomspace(1e-3, 1.0, 180))
    k_out = jnp.asarray(np.linspace(0.02, 0.30, 25))
    s_win = jnp.asarray(np.geomspace(1e-2, 2e3, 400))
    q_win = jnp.stack(
        [jnp.exp(-0.5 * (s_win / R) ** 2), jnp.zeros_like(s_win), jnp.zeros_like(s_win)],
        axis=0,
    )

    # Smooth input monopole P0(k) = A * k^2 * exp(-k^2 r0^2 / 2)
    r0 = 12.0
    pk0_in = 1e5 * (k_in**2) * jnp.exp(-0.5 * (k_in * r0) ** 2)
    pk_in = jnp.stack([pk0_in, jnp.zeros_like(k_in), jnp.zeros_like(k_in)], axis=0)

    W = fsw.build_window_matrix(k_out, k_in, s_win, q_win, n_fft=512)
    pk_mat = W.apply(pk_in)
    pk_dir = fsw.convolve_pk_multipoles(k_in, pk_in, s_win, q_win, k_out, n_fft=512)

    # Matrix and direct FFTLog must agree to machine precision.
    assert np.allclose(np.asarray(pk_mat), np.asarray(pk_dir), rtol=1e-11, atol=1e-10)

    # Exact closed-form Gaussian window convolution on dense k' grid:
    # W_{00}(k, k') = (R / sqrt(2 pi)) * (k' / k) * [exp(-R^2 (k - k')^2 / 2) - exp(-R^2 (k + k')^2 / 2)]
    kp_dense = np.linspace(1e-4, 1.2, 4000)
    pk0_dense = 1e5 * (kp_dense**2) * np.exp(-0.5 * (kp_dense * r0) ** 2)
    k_out_np = np.asarray(k_out)
    kernel = (
        (R / math.sqrt(2.0 * math.pi))
        * (kp_dense[None, :] / k_out_np[:, None])
        * (
            np.exp(-0.5 * (R * (k_out_np[:, None] - kp_dense[None, :])) ** 2)
            - np.exp(-0.5 * (R * (k_out_np[:, None] + kp_dense[None, :])) ** 2)
        )
    )
    pk0_exact = np.trapezoid(kernel * pk0_dense[None, :], kp_dense, axis=-1)

    rel_err = np.max(np.abs(np.asarray(pk_mat[0]) - pk0_exact)) / np.max(np.abs(pk0_exact))
    assert rel_err < 2e-3
    # Quadrupole & hexadecapole must vanish for isotropic window + monopole input.
    assert np.max(np.abs(np.asarray(pk_mat[1]))) < 1e-12
    assert np.max(np.abs(np.asarray(pk_mat[2]))) < 1e-12


def test_window_matrix_anisotropic_multipole_mixing():
    """Verify anisotropic window (Q0, Q2, Q4) mixes ell'=0 into ell=2,4 matching direct xi(s)."""
    R = 60.0
    k_in = jnp.asarray(np.geomspace(1e-3, 1.0, 160))
    k_out = jnp.asarray(np.linspace(0.03, 0.25, 20))
    s_win = jnp.asarray(np.geomspace(1e-2, 2e3, 400))

    q0 = jnp.exp(-0.5 * (s_win / R) ** 2)
    q2 = 0.25 * (s_win / R) ** 2 * jnp.exp(-0.5 * (s_win / R) ** 2)
    q4 = -0.10 * (s_win / R) ** 2 * jnp.exp(-0.5 * (s_win / R) ** 2)
    q_win = jnp.stack([q0, q2, q4], axis=0)

    r0 = 15.0
    p0 = 1e4 * jnp.exp(-0.5 * (k_in * r0) ** 2)
    p2 = 0.5 * 1e4 * (k_in * r0) ** 2 * jnp.exp(-0.5 * (k_in * r0) ** 2)
    p4 = 0.1 * 1e4 * (k_in * r0) ** 4 * jnp.exp(-0.5 * (k_in * r0) ** 2)
    pk_in = jnp.stack([p0, p2, p4], axis=0)

    W = fsw.build_window_matrix(k_out, k_in, s_win, q_win, n_fft=512)
    pk_w = W.apply(pk_in)
    pk_dir = fsw.convolve_pk_multipoles(k_in, pk_in, s_win, q_win, k_out, n_fft=512)
    assert np.allclose(np.asarray(pk_w), np.asarray(pk_dir), rtol=1e-11, atol=1e-10)

    # Independent check: transform pk_in -> xi_in, multiply by Wilson et al. (2017) couplings,
    # transform back to k_out.
    s_ref = jnp.asarray(np.geomspace(1e-2, 1e4, 512))
    xi_in = fsw.pk_to_xi_multipoles(k_in, pk_in, s_ref)
    q_on_s = jax.vmap(
        lambda row: jnp.interp(jnp.log(s_ref), jnp.log(s_win), row, left=row[0], right=0.0)
    )(q_win)
    xi0_t = q_on_s[0] * xi_in[0] + (1.0 / 5.0) * q_on_s[1] * xi_in[1] + (1.0 / 9.0) * q_on_s[2] * xi_in[2]
    xi2_t = (
        q_on_s[1] * xi_in[0]
        + (q_on_s[0] + (2.0 / 7.0) * q_on_s[1] + (2.0 / 7.0) * q_on_s[2]) * xi_in[1]
        + ((2.0 / 7.0) * q_on_s[1] + (100.0 / 693.0) * q_on_s[2]) * xi_in[2]
    )
    _, pk_ref = fsw.xi_to_pk_multipoles(
        s_ref, jnp.stack([xi0_t, xi2_t], axis=0), ells=(0, 2), k_out=k_out, n_fft=512
    )
    for i in (0, 1):
        peak = float(np.max(np.abs(np.asarray(pk_ref[i]))))
        err = float(np.max(np.abs(np.asarray(pk_w[i]) - np.asarray(pk_ref[i])))) / peak
        assert err < 1e-3, f"Anisotropic window mismatch for ell_idx={i}: rel err={err}"


def test_global_and_radial_integral_constraints():
    R = 80.0
    k_in = jnp.asarray(np.geomspace(1e-3, 0.8, 128))
    k_out = jnp.asarray(np.concatenate([[1e-3], np.linspace(0.01, 0.25, 20)]))
    s_win = jnp.asarray(np.geomspace(1e-2, 2e3, 400))
    q_win = jnp.stack(
        [jnp.exp(-0.5 * (s_win / R) ** 2), jnp.zeros_like(s_win), jnp.zeros_like(s_win)],
        axis=0,
    )

    # Analytic window power spectrum: P_{W,0}(k) / P_{W,0}(0) = exp(-k^2 R^2 / 2)
    pw_k, pw_0 = fsw._window_power_multipoles(s_win, q_win, k_out, n_fft=512)
    exact_pw0 = (2.0 * math.pi) ** 1.5 * (R**3)
    assert math.isclose(float(pw_0), exact_pw0, rel_tol=1e-3)
    exact_ratio = np.exp(-0.5 * (np.asarray(k_out) * R) ** 2)
    assert np.allclose(np.asarray(pw_k[0] / pw_0), exact_ratio, rtol=2e-3, atol=1e-4)

    W = fsw.build_window_matrix(k_out, k_in, s_win, q_win, n_fft=512)
    W_gic = fsw.global_integral_constraint_window(W, s_win, q_win, n_fft=512)

    # Check P_0^{GIC}(k -> 0) is strongly suppressed (at k=1e-3, 1 - exp(-k^2 R^2/2) = 0.0032).
    pk_in = jnp.stack(
        [1e4 * jnp.exp(-0.5 * (k_in * 15.0) ** 2), jnp.zeros_like(k_in), jnp.zeros_like(k_in)],
        axis=0,
    )
    pk_raw = W.apply(pk_in)
    pk_gic = W_gic.apply(pk_in)
    assert abs(float(pk_gic[0, 0])) < 1e-2 * abs(float(pk_raw[0, 0]))
    # Exact k = 0 zero-mode row of W_gic must vanish identically.
    assert np.allclose(np.asarray(W_gic.w_k0), 0.0, atol=1e-14)
    # High-k modes must be virtually untouched by GIC.
    assert np.allclose(np.asarray(pk_gic[0, -5:]), np.asarray(pk_raw[0, -5:]), rtol=1e-3, atol=1e-2)

    # 1-shell RIC with weight 1 must match GIC identically!
    W_ric1 = fsw.radial_integral_constraint_window(
        W, [W], [s_win], [q_win], jnp.asarray([1.0]), n_fft=512
    )
    assert np.allclose(np.asarray(W_ric1.matrix), np.asarray(W_gic.matrix), rtol=1e-12, atol=1e-12)


# ---------------------------------------------------------------------------
# 4. Yamamoto Wide-Angle Expansion ((ks)^-1, (ks)^-2) & LOS Evolution
# ---------------------------------------------------------------------------


def test_wide_angle_geometric_couplings_exact():
    G1 = np.asarray(fsw.wide_angle_xi_coupling((1, 3, 5), (0, 2, 4), order=1))
    assert math.isclose(G1[0, 1], -3.0 / 5.0, abs_tol=1e-13)
    assert math.isclose(G1[1, 1], +3.0 / 5.0, abs_tol=1e-13)
    assert math.isclose(G1[1, 2], -10.0 / 9.0, abs_tol=1e-13)
    assert math.isclose(G1[2, 2], +10.0 / 9.0, abs_tol=1e-13)

    G2 = np.asarray(fsw.wide_angle_xi_coupling((0, 2, 4, 6), (0, 2, 4), order=2))
    assert math.isclose(G2[0, 1], 1.0 / 20.0, abs_tol=1e-13)
    assert math.isclose(G2[1, 1], -11.0 / 28.0, abs_tol=1e-13)
    assert math.isclose(G2[2, 1], 12.0 / 35.0, abs_tol=1e-13)
    assert math.isclose(G2[1, 2], 5.0 / 14.0, abs_tol=1e-13)
    assert math.isclose(G2[2, 2], -195.0 / 154.0, abs_tol=1e-13)
    assert math.isclose(G2[3, 2], 10.0 / 11.0, abs_tol=1e-13)

    # Midpoint LOS has zero geometric wide-angle coupling at order 1 and 2.
    G1_mid = np.asarray(fsw.wide_angle_xi_coupling((1, 3), (0, 2, 4), order=1, los="midpoint"))
    assert np.all(G1_mid == 0.0)


def test_wide_angle_matrix_parity_against_config_space():
    """Verify M^{(1)} and M^{(2)} in k-space match exact s^n * G^{(n)} xi^{(0)}(s) via FFTLog!"""
    k = jnp.asarray(np.geomspace(1e-3, 1.5, 256))
    R = 20.0
    p0 = 1e4 * jnp.exp(-0.5 * (k * R) ** 2)
    p2 = 0.6 * 1e4 * (k * R) ** 2 * jnp.exp(-0.5 * (k * R) ** 2)
    p4 = 0.15 * 1e4 * (k * R) ** 4 * jnp.exp(-0.5 * (k * R) ** 2)
    pk_in = jnp.stack([p0, p2, p4], axis=0)

    # Apply wide-angle matrix for orders 0, 1, 2 in Fourier space.
    pk_wa, projs = fsw.wide_angle_pk_multipoles(k, pk_in, orders=(0, 1, 2))
    assert projs == ((0, 0), (2, 0), (4, 0), (1, 1), (3, 1), (0, 2), (2, 2), (4, 2))

    # Ground truth in configuration space: xi^{(0)}(s) -> s^n * G^{(n)} xi^{(0)}(s)
    s_ref = jnp.asarray(np.geomspace(1.0, 1e3, 256))
    xi0_poles = fsw.pk_to_xi_multipoles(k, pk_in, s_ref)
    mask = (s_ref >= 5.0) & (s_ref <= 120.0)

    # Check order 1: (1, 1) and (3, 1)
    G1 = fsw.wide_angle_xi_coupling((1, 3), (0, 2, 4), order=1)
    s_xi1_exact = s_ref[None, :] * (G1 @ xi0_poles)
    for idx_wa, ell in [(3, 1), (4, 3)]:
        f_k = pk_wa[idx_wa] / k
        s_xi1_from_M = fsw.pk_to_xi_multipoles(k, f_k[None, :], s_ref, ells=(ell,))
        ref = s_xi1_exact[0 if ell == 1 else 1]
        rel = float(jnp.max(jnp.abs(s_xi1_from_M[0, mask] - ref[mask])) / jnp.max(jnp.abs(ref[mask])))
        assert rel < 5e-3, f"Order-1 wide-angle mismatch for ell={ell}: {rel}"

    # Check order 2: (0, 2), (2, 2), (4, 2)
    G2 = fsw.wide_angle_xi_coupling((0, 2, 4), (0, 2, 4), order=2)
    s2_xi2_exact = (s_ref[None, :] ** 2) * (G2 @ xi0_poles)
    for j, (idx_wa, ell) in enumerate([(5, 0), (6, 2), (7, 4)]):
        f_k = pk_wa[idx_wa] / (k**2)
        s2_xi2_from_M = fsw.pk_to_xi_multipoles(k, f_k[None, :], s_ref, ells=(ell,))
        ref = s2_xi2_exact[j]
        rel = float(jnp.max(jnp.abs(s2_xi2_from_M[0, mask] - ref[mask])) / jnp.max(jnp.abs(ref[mask])))
        assert rel < 1e-2, f"Order-2 wide-angle mismatch for ell={ell}: {rel}"


def test_effective_redshift_and_los_evolution():
    z = jnp.linspace(0.2, 1.0, 401)
    # Uniform pair weight on [0.2, 1.0] -> z_eff = 0.6, sigma_z^2 = (0.8)^2 / 12
    nz = jnp.ones_like(z)
    w_fkp = jnp.ones_like(z)
    dv_dz = jnp.ones_like(z)
    z_eff, sig2, pw = fsw.effective_redshift(z, nz, w_fkp, dv_dz)
    assert math.isclose(float(z_eff), 0.6, rel_tol=1e-6)
    assert math.isclose(float(sig2), (0.8**2) / 12.0, rel_tol=1e-4)

    # Linear function of z averages exactly to value at z_eff
    pk_z = (1.0 + 2.0 * z)[:, None] * jnp.asarray([[100.0, 200.0]])
    pk_eff = fsw.los_evolution_average(z, pk_z, pw)
    assert np.allclose(np.asarray(pk_eff), np.array([220.0, 440.0]), rtol=1e-6)

    # Radial selection slope alpha(chi) = d ln(chi^2 * chi^-3) / d ln(chi) = -1
    chi = jnp.asarray(np.geomspace(200.0, 3000.0, 64))
    alpha = fsw.radial_selection_alpha(chi, chi**-3)
    assert np.allclose(np.asarray(alpha), -1.0, atol=1e-5)


# ---------------------------------------------------------------------------
# 5. Fiber Assignment / PIP / Angular Upweighting Hooks
# ---------------------------------------------------------------------------


def test_theta_cut_window_multipoles_and_application():
    s = jnp.asarray(np.geomspace(0.5, 200.0, 80))
    chi_eff = 1500.0  # Mpc/h
    theta_cut = math.radians(0.05)  # DESI 0.05 deg -> s_perp_cut ~ 1.31 Mpc/h

    q_cut = fsw.theta_cut_window_multipoles(s, theta_cut, chi_eff, q_ells=(0, 2, 4))

    # Compare against brute-force Gauss-Legendre integration of L_p(mu) on [-mu_cut, mu_cut].
    mu_q, w_q = np.polynomial.legendre.leggauss(64)
    s_np = np.asarray(s)
    mu_cut_np = np.sqrt(np.maximum(0.0, 1.0 - (chi_eff * theta_cut / s_np) ** 2))
    for ip, p in enumerate((0, 2, 4)):
        c = np.zeros(p + 1)
        c[p] = 1.0
        # Integral over [-mu_cut, mu_cut]
        mu_scaled = mu_cut_np[:, None] * mu_q[None, :]
        exact = (2 * p + 1) / 2.0 * mu_cut_np * np.sum(w_q[None, :] * np.polynomial.legendre.legval(mu_scaled, c), axis=-1)
        assert np.allclose(np.asarray(q_cut[ip]), exact, atol=1e-13)

    # Zero theta_cut leaves any window Q(s) unchanged.
    q_win = jnp.stack([jnp.exp(-s / 100.0), 0.1 * jnp.exp(-s / 100.0), jnp.zeros_like(s)], axis=0)
    q_unchanged = fsw.apply_theta_cut_to_window(s, q_win, 0.0, chi_eff, q_ells=(0, 2, 4))
    assert np.allclose(np.asarray(q_unchanged), np.asarray(q_win), atol=1e-13)

    # Nonzero theta_cut zeroes out pairs below s_perp_cut.
    q_masked = fsw.apply_theta_cut_to_window(s, q_win, theta_cut, chi_eff, q_ells=(0, 2, 4))
    below = s_np < chi_eff * theta_cut
    assert np.allclose(np.asarray(q_masked)[:, below], 0.0, atol=1e-14)


def test_pip_and_fiber_collision_tophat():
    dd_p = jnp.asarray([100.0, 50.0, 10.0])
    dd_f = jnp.asarray([50.0, 25.0, 0.0])
    w_dd, w_dr = fsw.pip_angular_upweights(dd_p, dd_f)
    assert w_dr is None
    assert np.allclose(np.asarray(w_dd), [2.0, 2.0, 1.0])

    # Hahn et al. (2017, eq. 21) top-hat fiber-collision delta P_ell against scipy.special.j1
    k = jnp.asarray([0.01, 0.05, 0.15, 0.30])
    d_fc = 1.5
    f_s = 0.25
    dpk = fsw.fiber_collision_tophat_delta_pk(k, d_fc, f_s, ells=(0, 2, 4))

    # Exact multipole ratios: P_2 / P_0 = -5/2, P_4 / P_0 = +27/8 at all k
    assert np.allclose(np.asarray(dpk[1] / dpk[0]), -2.5, rtol=1e-13)
    assert np.allclose(np.asarray(dpk[2] / dpk[0]), 27.0 / 8.0, rtol=1e-13)

    # Direct scipy.special.j1 reference for Hahn et al. (2017) eq. (21)
    k_np = np.asarray(k)
    x = k_np * d_fc
    w2d = 2.0 * j1(x) / x
    p0_ref = -f_s * (math.pi**2) * (d_fc**2) * w2d / k_np
    assert np.allclose(np.asarray(dpk[0]), p0_ref, rtol=1e-13, atol=1e-13)
    assert np.allclose(np.asarray(dpk[1]), -2.5 * p0_ref, rtol=1e-13, atol=1e-13)
    assert np.allclose(np.asarray(dpk[2]), (27.0 / 8.0) * p0_ref, rtol=1e-13, atol=1e-13)


# ---------------------------------------------------------------------------
# 6. Photo-z Radial Smearing (SPHEREx / LSx & Higher-z sigma_NMAD ~ 0.01)
# ---------------------------------------------------------------------------


def test_photoz_gaussian_exact_erf_and_strong_damping_asymptotics():
    """Verify exact erf formula & strong k_par damping up to k*sigma_r = 50 (sigma_NMAD ~ 0.01)."""
    # Higher-z precise photo-z sample: z = 1.0, sigma_NMAD = 0.01, H(z=1)/h ≈ 178 km/s/(Mpc/h)
    z = 1.0
    H_z_h = 178.0  # km/s / (Mpc/h) -> sigma_r in Mpc/h
    sigma_r = fsw.sigma_r_from_sigma_nmad(0.01, z, H_z_h)
    assert 30.0 < float(sigma_r) < 38.0  # ~33.7 Mpc/h

    k = jnp.asarray(np.geomspace(1e-3, 1.5, 60))  # k * sigma_r up to ~50!
    S = fsw.photoz_multipole_matrix(k, sigma_r, ells_out=(0, 2, 4), ells_in=(0, 2, 4), n_mu=128)

    # Exact monopole-to-monopole formula: S_00(k) = sqrt(pi) / (2 k sigma_r) * erf(k sigma_r)
    x = np.asarray(k * sigma_r)
    s00_exact = math.sqrt(math.pi) / (2.0 * x) * erf(x)
    assert np.allclose(np.asarray(S[0, 0]), s00_exact, rtol=1e-12, atol=1e-13)

    # Strong damping limit (k * sigma_r >> 1): P_2/P_0 -> -5/2, P_4/P_0 -> +27/8
    assert math.isclose(float(S[1, 0, -1] / S[0, 0, -1]), -2.5, rel_tol=1e-2)
    assert math.isclose(float(S[2, 0, -1] / S[0, 0, -1]), 27.0 / 8.0, rel_tol=2e-2)


@pytest.mark.parametrize(
    "model,kwargs",
    [
        ("gaussian", {}),
        ("lorentzian", {}),
        ("double_gaussian", {"f_tail": 0.15, "sigma_r_tail": 80.0}),
        ("cauchy", {}),
    ],
)
def test_photoz_multipole_vs_2d_kaiser_and_outliers(model, kwargs):
    """Exact agreement between 1D multipole coupling S(k) and 2D P(k, mu) projection."""
    k = jnp.asarray(np.linspace(0.02, 0.40, 30))
    sigma_r = 34.0  # sigma_NMAD ~ 0.01 regime
    f_cat = 0.02

    # Linear Kaiser P(k, mu) = (b + f mu^2)^2 P_m(k)
    b, f = 1.6, 0.85
    p_m = 1e4 * (k / 0.05) ** (-1.5) * jnp.exp(-0.5 * (k * 5.0) ** 2)
    p0 = (b**2 + (2.0 / 3.0) * b * f + (1.0 / 5.0) * f**2) * p_m
    p2 = ((4.0 / 3.0) * b * f + (4.0 / 7.0) * f**2) * p_m
    p4 = ((8.0 / 35.0) * f**2) * p_m
    pk_poles = jnp.stack([p0, p2, p4], axis=0)

    # Use half-interval [0, 1] Gauss-Legendre so even cusp-at-0 kernels (Cauchy) are spectral.
    mu_np, w_np = np.polynomial.legendre.leggauss(128)
    mu = jnp.asarray(0.5 * (mu_np + 1.0))
    w_mu = jnp.asarray(0.5 * w_np)
    pk_kmu = ((b + f * (mu[None, :] ** 2)) ** 2) * p_m[:, None]

    # Auto-spectrum
    p_1d = fsw.apply_photoz_smearing(k, pk_poles, sigma_r, model=model, f_cat=f_cat, **kwargs)
    p_2d = fsw.apply_photoz_smearing_2d(
        k, mu, pk_kmu, sigma_r, mu_weights=w_mu, model=model, f_cat=f_cat, **kwargs
    )
    assert np.allclose(np.asarray(p_1d), np.asarray(p_2d), rtol=1e-11, atol=1e-10)

    # Catastrophic outlier dilution check: auto scales as (1 - f_cat)^2
    p_clean = fsw.apply_photoz_smearing(k, pk_poles, sigma_r, model=model, f_cat=0.0, **kwargs)
    assert np.allclose(np.asarray(p_1d), ((1.0 - f_cat) ** 2) * np.asarray(p_clean), rtol=1e-13)

    # Cross-spectrum with spec-z tracer (sigma_r_b = 0, f_cat_b = 0):
    # Must apply G_A(k_par) * 1.0 (NOT inherit tracer A's tail damping!) and scale as (1 - f_cat).
    p_cross = fsw.apply_photoz_smearing(
        k, pk_poles, sigma_r, model=model, f_cat=f_cat, sigma_r_b=0.0, f_cat_b=0.0, **kwargs
    )
    p_cross_clean = fsw.apply_photoz_smearing(
        k, pk_poles, sigma_r, model=model, f_cat=0.0, sigma_r_b=0.0, f_cat_b=0.0, **kwargs
    )
    assert np.allclose(np.asarray(p_cross), (1.0 - f_cat) * np.asarray(p_cross_clean), rtol=1e-13)
    k_par_test = jnp.asarray([0.05, 0.2])
    d_cross = fsw.photoz_damping_kernel(
        k_par_test, sigma_r, model=model, f_cat=f_cat, sigma_r_b=0.0, f_cat_b=0.0, **kwargs
    )
    g_a_only = fsw.photoz_characteristic_fn(k_par_test, sigma_r, model=model, f_cat=f_cat, **kwargs)
    assert np.allclose(np.asarray(d_cross), np.asarray(g_a_only), rtol=1e-14)


def test_lsx_and_highz_sigma_nmad_end_to_end_pipeline():
    """End-to-end LSx (low-z) + higher-z sigma_NMAD=0.01 through photo-z -> wide-angle -> window+GIC."""
    k_in = jnp.asarray(np.geomspace(2e-3, 0.8, 120))
    k_out = jnp.asarray(np.linspace(0.02, 0.30, 20))
    s_win = jnp.asarray(np.geomspace(1e-2, 2e3, 300))

    # Realistic anisotropic survey window with n=0, 1, 2 (wide-angle) multipoles
    R = 120.0
    d_eff = 1500.0
    q_0 = jnp.stack(
        [
            jnp.exp(-0.5 * (s_win / R) ** 2),
            0.15 * (s_win / R) ** 2 * jnp.exp(-0.5 * (s_win / R) ** 2),
            jnp.zeros_like(s_win),
        ],
        axis=0,
    )
    q_1 = q_0 / d_eff
    q_2 = q_0 / (d_eff**2)
    q_win = {0: q_0, 1: q_1, 2: q_2}

    M_wa, projs = fsw.build_wide_angle_matrix(k_in, ells_in=(0, 2, 4), orders=(0, 1, 2))
    ells_wa = tuple(e for e, _ in projs)
    orders_wa = tuple(n for _, n in projs)
    W = fsw.build_window_matrix(
        k_out, k_in, s_win, q_win, ells_out=(0, 2, 4), ells_in=ells_wa, wa_orders_in=orders_wa, n_fft=512
    )
    W_gic = fsw.global_integral_constraint_window(W, s_win, q_win, n_fft=512)

    # Higher-z sigma_NMAD = 0.01 bin (z in [0.8, 1.2]) with evolving sigma_r(z)
    z_bin = jnp.linspace(0.8, 1.2, 21)
    H_z_h = 100.0 * jnp.sqrt(0.315 * (1.0 + z_bin) ** 3 + 0.685)
    sr_z = fsw.sigma_r_from_sigma_nmad(0.01, z_bin, H_z_h)
    pw = jnp.ones_like(z_bin)
    S_highz = fsw.los_photoz_multipole_matrix(
        k_in, z_bin, sr_z, pw, model="double_gaussian", f_tail=0.1, sigma_r_tail_z=2.5 * sr_z, f_cat=0.015
    )

    # Input Kaiser spectra
    p_m = 2e4 * jnp.exp(-0.5 * (k_in * 10.0) ** 2)
    pk_in = jnp.stack([2.5 * p_m, 1.2 * p_m, 0.2 * p_m], axis=0)

    pk_obs_specz = fsw.observe_pk_multipoles(pk_in, W_gic, wide_angle_matrix=M_wa)
    pk_obs_highz = fsw.observe_pk_multipoles(
        pk_in, W_gic, wide_angle_matrix=M_wa, photoz_matrix=S_highz
    )

    assert pk_obs_highz.shape == (3, len(k_out))
    assert jnp.all(jnp.isfinite(pk_obs_highz))
    # Strong radial damping reduces high-k monopole significantly relative to spec-z
    assert float(pk_obs_highz[0, -1]) < 0.35 * float(pk_obs_specz[0, -1])
    # And drives quadrupole negative at high k (characteristic photo-z FoG signature)
    assert float(pk_obs_highz[1, -1]) < 0.0


# ---------------------------------------------------------------------------
# 7. Exact JAX Autodiff & JIT Checks
# ---------------------------------------------------------------------------


def test_autodiff_and_jit_full_pipeline():
    """Verify exact JAX gradients wrt theory, window Q_p(s), photo-z (sigma_NMAD, f_cat), and fiber params."""
    k_in = jnp.asarray(np.geomspace(5e-3, 0.5, 64))
    k_out = jnp.asarray(np.linspace(0.03, 0.25, 12))
    s_win = jnp.asarray(np.geomspace(1e-1, 1e3, 128))
    R = 80.0
    q_base = jnp.stack(
        [jnp.exp(-0.5 * (s_win / R) ** 2), 0.1 * (s_win / R) ** 2 * jnp.exp(-0.5 * (s_win / R) ** 2), jnp.zeros_like(s_win)],
        axis=0,
    )
    M_wa, projs = fsw.build_wide_angle_matrix(k_in, ells_in=(0, 2, 4), orders=(0, 1))
    ells_wa = tuple(e for e, _ in projs)
    orders_wa = tuple(n for _, n in projs)
    p_m = 1e4 * jnp.exp(-0.5 * (k_in * 10.0) ** 2)

    @jax.jit
    def loss_fn(params):
        b1, f, q_scale, sigma_nmad, f_cat, d_fc, f_s, theta_cut = params
        p0 = (b1**2 + (2.0 / 3.0) * b1 * f + (1.0 / 5.0) * f**2) * p_m
        p2 = ((4.0 / 3.0) * b1 * f + (4.0 / 7.0) * f**2) * p_m
        p4 = ((8.0 / 35.0) * f**2) * p_m
        pk_in = jnp.stack([p0, p2, p4], axis=0)

        q0 = q_base.at[1].set(q_scale * q_base[1])
        q0 = fsw.apply_theta_cut_to_window(s_win, q0, theta_cut, 1500.0, q_ells=(0, 2, 4))
        q_dict = {0: q0, 1: q0 / 1500.0}
        W = fsw.build_window_matrix(
            k_out,
            k_in,
            s_win,
            q_dict,
            ells_out=(0, 2, 4),
            ells_in=ells_wa,
            wa_orders_in=orders_wa,
            n_fft=256,
            k_fft_range=(1e-4, 5.0),
        )
        W_gic = fsw.global_integral_constraint_window(
            W, s_win, q_dict, n_fft=256, s_fft_range=(1e-2, 5e3)
        )
        sigma_r = fsw.sigma_r_from_sigma_nmad(sigma_nmad, 1.0, 178.0)
        S_pz = fsw.photoz_multipole_matrix(k_in, sigma_r, f_cat=f_cat, n_mu=64)
        dpk_fc = fsw.fiber_collision_tophat_delta_pk(k_out, d_fc, f_s)
        pk_obs = fsw.observe_pk_multipoles(
            pk_in, W_gic, wide_angle_matrix=M_wa, photoz_matrix=S_pz, delta_pk_fc=dpk_fc
        )
        return jnp.sum(pk_obs**2) * 1e-6

    theta = jnp.asarray([1.5, 0.8, 1.0, 0.01, 0.02, 1.5, 0.15, math.radians(0.05)])
    grad_ad = np.asarray(jax.grad(loss_fn)(theta))
    assert np.all(np.isfinite(grad_ad))

    # Central finite differences for every single parameter
    eps = 1e-6
    grad_fd = np.zeros_like(grad_ad)
    for i in range(len(theta)):
        step = jnp.zeros_like(theta).at[i].set(eps)
        grad_fd[i] = float((loss_fn(theta + step) - loss_fn(theta - step)) / (2.0 * eps))

    assert np.allclose(grad_ad, grad_fd, rtol=1e-4, atol=1e-5), (
        f"Autodiff vs FD mismatch:\n  AD={grad_ad}\n  FD={grad_fd}"
    )
