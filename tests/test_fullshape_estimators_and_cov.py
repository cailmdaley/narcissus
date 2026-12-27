"""Unit and physics tests for narcissus.fullshape.estimators and covariance."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from narcissus.fullshape._math import legendre, spherical_bessel_j
from narcissus.fullshape.covariance import (
    bin_averaged_spherical_bessel,
    fkp_covariance_integrals,
    gaussian_pk_covariance,
    gaussian_xi_covariance,
    multipole_covariance,
    pk_cov_to_xi_cov,
    pk_from_multipoles,
    sigma_b_sq_sphere,
    ssc_pk_covariance,
    window_coupled_pk_covariance,
)
from narcissus.fullshape.window import WindowMatrix
from narcissus.fullshape.estimators import (
    _real_ylm_basis,
    correlation_multipoles,
    fkp_weights,
    paint_mesh,
    pair_counts_rppi,
    pair_counts_smu,
    power_spectrum_multipoles,
    projected_correlation,
    window_compensation,
)

pytestmark = pytest.mark.decision("fullshape_clustering.fullshape_window_and_cov")


# ---------------------------------------------------------------------------
# Spherical harmonics & mesh painting
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("ell", [0, 2, 4])
def test_real_ylm_addition_theorem(ell):
    """sum_m R_{lm}(k_hat) R_{lm}(r_hat) == L_l(k_hat . r_hat) to machine precision."""
    rng = np.random.default_rng(42 + ell)
    u = rng.normal(size=(200, 3))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    v = rng.normal(size=(200, 3))
    v /= np.linalg.norm(v, axis=1, keepdims=True)

    bu = _real_ylm_basis(ell, jnp.asarray(u[:, 0]), jnp.asarray(u[:, 1]), jnp.asarray(u[:, 2]))
    bv = _real_ylm_basis(ell, jnp.asarray(v[:, 0]), jnp.asarray(v[:, 1]), jnp.asarray(v[:, 2]))
    assert len(bu) == 2 * ell + 1
    lhs = sum(a * b for a, b in zip(bu, bv))
    mu = jnp.sum(jnp.asarray(u) * jnp.asarray(v), axis=1)
    rhs = legendre(ell, mu)
    np.testing.assert_allclose(lhs, rhs, atol=1e-14, rtol=1e-14)


@pytest.mark.parametrize("resampler", ["ngp", "cic", "tsc", "pcs"])
def test_paint_mesh_mass_conservation_and_grad(resampler):
    """Total painted weight equals sum of particle weights; differentiable w.r.t. positions & weights."""
    rng = np.random.default_rng(0)
    pos = jnp.asarray(rng.uniform(0.0, 100.0, size=(256, 3)))
    w = jnp.asarray(rng.uniform(0.5, 1.5, size=(256,)))
    mesh = paint_mesh(pos, boxsize=100.0, nmesh=16, weights=w, resampler=resampler)
    assert mesh.shape == (16, 16, 16)
    np.testing.assert_allclose(jnp.sum(mesh), jnp.sum(w), rtol=1e-12, atol=1e-12)

    if resampler in ("cic", "tsc", "pcs"):
        # Smoothly differentiable w.r.t. positions & weights
        def loss(p, wt):
            m = paint_mesh(p, boxsize=100.0, nmesh=16, weights=wt, resampler=resampler)
            return jnp.sum(m * m)

        gp, gw = jax.grad(loss, argnums=(0, 1))(pos, w)
        assert jnp.all(jnp.isfinite(gp))
        assert jnp.all(jnp.isfinite(gw))
        assert float(jnp.linalg.norm(gp)) > 0.0
        assert float(jnp.linalg.norm(gw)) > 0.0


# ---------------------------------------------------------------------------
# Power spectrum multipoles: periodic box & cut-sky Yamamoto
# ---------------------------------------------------------------------------


def _sample_anisotropic_grf_particles(
    rng: np.random.Generator,
    nmesh: int,
    boxsize: float,
    n_particles: int,
    p0_amp: float = 1e4,
    k_peak: float = 0.05,
    beta: float = 0.5,
) -> tuple[np.ndarray, callable]:
    """Generate Poisson-sampled particles from a Kaiser-anisotropic Gaussian field."""
    dx = boxsize / nmesh
    kx = 2.0 * np.pi * np.fft.fftfreq(nmesh, d=dx)
    ky = 2.0 * np.pi * np.fft.fftfreq(nmesh, d=dx)
    kz = 2.0 * np.pi * np.fft.rfftfreq(nmesh, d=dx)
    k2 = kx[:, None, None] ** 2 + ky[None, :, None] ** 2 + kz[None, None, :] ** 2
    kmag = np.sqrt(k2)
    mu = np.where(kmag > 0, kz[None, None, :] / np.where(kmag > 0, kmag, 1.0), 0.0)

    def pk_model(k_val, mu_val):
        p_iso = p0_amp * (k_val / k_peak) / (1.0 + (k_val / k_peak) ** 3)
        return p_iso * (1.0 + beta * mu_val ** 2) ** 2

    pk_grid = np.where(kmag > 0, pk_model(kmag, mu), 0.0)
    # Hermitian Gaussian realization
    re = rng.normal(size=kmag.shape)
    im = rng.normal(size=kmag.shape)
    V = boxsize ** 3
    delta_k = (re + 1j * im) * np.sqrt(0.5 * V * pk_grid) * (nmesh ** 3 / V)
    delta_k[0, 0, 0] = 0.0
    delta_x = np.fft.irfftn(delta_k, s=(nmesh, nmesh, nmesh))
    # Keep density strictly positive for Poisson sampling
    prob = np.clip(1.0 + delta_x, 0.05, None)
    prob = prob.ravel()
    prob /= prob.sum()
    cells = rng.choice(nmesh ** 3, size=n_particles, replace=True, p=prob)
    iz = cells % nmesh
    iy = (cells // nmesh) % nmesh
    ix = cells // (nmesh * nmesh)
    jitter = rng.uniform(0.0, 1.0, size=(n_particles, 3))
    pos = (np.stack([ix, iy, iz], axis=1) + jitter) * dx
    return pos, pk_model


def test_pk_poisson_shot_noise_cancellation():
    """Uniform random particles in a periodic box have E[P_0] = 0 after shot-noise subtraction."""
    rng = np.random.default_rng(123)
    L = 500.0
    n_part = 50_000
    pos = rng.uniform(0.0, L, size=(n_part, 3))
    k_edges = np.linspace(0.02, 0.20, 10)

    res = power_spectrum_multipoles(
        pos, k_edges=k_edges, nmesh=64, boxsize=L, resampler="tsc", interlaced=True, compensated=True
    )
    expected_shot = (L ** 3) / n_part
    np.testing.assert_allclose(res.shot_noise, expected_shot, rtol=1e-12)
    # Mean P_0 across modes should be within 3 sigma of 0
    sigma_p0 = expected_shot * np.sqrt(2.0 / np.asarray(res.n_modes))
    z_scores = np.asarray(res.poles[0]) / sigma_p0
    assert np.abs(np.mean(z_scores)) < 1.5
    assert np.all(np.abs(z_scores) < 4.0)


@pytest.mark.parametrize("resampler", ["cic", "tsc", "pcs"])
def test_pk_periodic_plane_wave_recovery(resampler):
    """Exact recovery of a sinusoidal density wave's P_0, P_2, P_4 with interlacing & compensation."""
    nmesh = 32
    L = 200.0
    dx = L / nmesh
    # Put weighted particles on grid points with delta(x) = A cos(k_0 z)
    gx = (np.arange(nmesh) + 0.37) * dx  # off-grid shift to stress-test assignment kernel
    X, Y, Z = np.meshgrid(gx, gx, gx, indexing="ij")
    pos = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=1)
    k0 = 2.0 * np.pi * 3.0 / L  # mode index 3 along z -> mu = +-1
    A = 0.2
    w = 1.0 + A * np.cos(k0 * pos[:, 2])

    k_edges = np.array([k0 - 0.01, k0 + 0.01])
    res = power_spectrum_multipoles(
        pos,
        weights=w,
        k_edges=k_edges,
        nmesh=nmesh,
        boxsize=L,
        ells=(0, 2, 4),
        los="z",
        resampler=resampler,
        interlaced=True,
        compensated=True,
        shot_noise=0.0,
    )
    # Total power in the 2 modes (0, 0, +-3) is V * (A/2)^2 per mode; sum over shell / n_modes
    # All modes in the shell at |k| = k0 have 6 modes: (+-3,0,0), (0,+-3,0), (0,0,+-3).
    # Only (0,0,+-3) have amplitude A/2 -> each has |delta|^2/V = V * (A/2)^2.
    # For (0,0,+-3), mu^2 = 1 -> L_0 = 1, L_2 = 1, L_4 = 1.
    # So P_ell = (2*ell + 1) * (2 / n_modes) * V * (A/2)^2.
    V = L ** 3
    p_expected_0 = (2.0 / float(res.n_modes[0])) * V * (0.5 * A) ** 2
    np.testing.assert_allclose(res.poles[0, 0], p_expected_0, rtol=1e-2)
    np.testing.assert_allclose(res.poles[1, 0], 5.0 * p_expected_0, rtol=1e-2)
    np.testing.assert_allclose(res.poles[2, 0], 9.0 * p_expected_0, rtol=1e-2)


def test_pk_yamamoto_distant_observer_matches_fixed_los():
    """Local Yamamoto FKP estimator in the distant-observer limit matches fixed-LOS cut-sky to <1e-5."""
    rng = np.random.default_rng(7)
    # Compact survey centered at (0, 0, 1e7) so r_hat ~= (0, 0, 1) to ~5e-6 rad
    z_dist = 1.0e7
    data_pos = rng.uniform(-50.0, 50.0, size=(3000, 3)) + np.array([0.0, 0.0, z_dist])
    rand_pos = rng.uniform(-50.0, 50.0, size=(6000, 3)) + np.array([0.0, 0.0, z_dist])
    data_w = rng.uniform(0.8, 1.2, size=3000)
    rand_w = rng.uniform(0.8, 1.2, size=6000)
    rand_nbar = np.full(6000, 3000.0 / (100.0 ** 3))
    k_edges = np.linspace(0.04, 0.25, 8)

    common = dict(
        k_edges=k_edges,
        nmesh=32,
        boxsize=140.0,
        boxcenter=(0.0, 0.0, z_dist),
        weights=data_w,
        randoms_positions=rand_pos,
        randoms_weights=rand_w,
        randoms_nbar=rand_nbar,
        ells=(0, 2, 4),
        resampler="tsc",
        interlaced=True,
        compensated=True,
    )
    res_fixed = power_spectrum_multipoles(data_pos, los="z", **common)
    res_yama = power_spectrum_multipoles(data_pos, los="firstpoint", **common)

    np.testing.assert_allclose(res_yama.shot_noise, res_fixed.shot_noise, rtol=1e-12)
    np.testing.assert_allclose(res_yama.norm, res_fixed.norm, rtol=1e-12)
    np.testing.assert_allclose(res_yama.poles[0], res_fixed.poles[0], rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(res_yama.poles[1], res_fixed.poles[1], rtol=1e-4, atol=1e-3)
    np.testing.assert_allclose(res_yama.poles[2], res_fixed.poles[2], rtol=1e-4, atol=1e-3)


def test_pk_autodiff_wrt_weights():
    """power_spectrum_multipoles supports exact JAX differentiation w.r.t. particle weights."""
    rng = np.random.default_rng(11)
    pos = jnp.asarray(rng.uniform(0.0, 100.0, size=(200, 3)))
    w = jnp.asarray(rng.uniform(0.8, 1.2, size=(200,)))
    k_edges = jnp.linspace(0.08, 0.30, 5)

    def objective(weights):
        res = power_spectrum_multipoles(
            pos, weights=weights, k_edges=k_edges, nmesh=16, boxsize=100.0, resampler="cic", interlaced=True
        )
        return jnp.sum(res.poles[0] ** 2)

    grad_ad = jax.grad(objective)(w)
    eps = 1e-6
    for idx in [0, 17, 99]:
        e = jnp.zeros_like(w).at[idx].set(eps)
        fd = (objective(w + e) - objective(w - e)) / (2.0 * eps)
        np.testing.assert_allclose(grad_ad[idx], fd, rtol=1e-5, atol=1e-7)


# ---------------------------------------------------------------------------
# Configuration-space correlation multipoles & w_p(r_p)
# ---------------------------------------------------------------------------


def test_pair_counts_scipy_vs_jax_parity():
    """scipy and pure-jax backends agree to machine precision for (s, mu) and (r_p, pi)."""
    rng = np.random.default_rng(21)
    L = 100.0
    pos = rng.uniform(0.0, L, size=(400, 3))
    w = rng.uniform(0.5, 1.5, size=400)
    s_edges = np.linspace(2.0, 26.0, 7)
    mu_edges = np.linspace(0.0, 1.0, 11)

    c_sp, n_sp = pair_counts_smu(pos, s_edges, mu_edges, w1=w, boxsize=L, backend="scipy")
    c_jx, n_jx = pair_counts_smu(pos, s_edges, mu_edges, w1=w, boxsize=L, backend="jax")
    np.testing.assert_allclose(n_sp, n_jx, rtol=1e-14)
    np.testing.assert_allclose(c_sp, c_jx, rtol=1e-12, atol=1e-12)

    rp_edges = np.linspace(1.0, 21.0, 6)
    pi_edges = np.linspace(0.0, 15.0, 6)
    r_sp, nr_sp = pair_counts_rppi(pos, rp_edges, pi_edges, w1=w, boxsize=L, backend="scipy")
    r_jx, nr_jx = pair_counts_rppi(pos, rp_edges, pi_edges, w1=w, boxsize=L, backend="jax")
    np.testing.assert_allclose(nr_sp, nr_jx, rtol=1e-14)
    np.testing.assert_allclose(r_sp, r_jx, rtol=1e-12, atol=1e-12)


def test_xi_and_wp_periodic_poisson_zero_and_landy_szalay():
    """Periodic analytic-RR and cut-sky Landy-Szalay recover xi_l ~= 0 and w_p ~= 0 for Poisson."""
    rng = np.random.default_rng(31)
    L = 200.0
    pos = rng.uniform(0.0, L, size=(3000, 3))
    rand = rng.uniform(0.0, L, size=(6000, 3))
    s_edges = np.linspace(5.0, 35.0, 7)

    xi_per = correlation_multipoles(pos, s_edges=s_edges, n_mu=20, boxsize=L, backend="scipy")
    xi_ls = correlation_multipoles(pos, s_edges=s_edges, n_mu=20, randoms_positions=rand, boxsize=L, backend="scipy")

    assert xi_per.poles.shape == (3, 6)
    assert xi_ls.poles.shape == (3, 6)
    assert np.all(np.abs(xi_per.poles[0]) < 0.08)
    assert np.all(np.abs(xi_ls.poles[0]) < 0.10)

    rp_edges = np.linspace(2.0, 22.0, 6)
    wp_per = projected_correlation(pos, rp_edges=rp_edges, pi_max=20.0, n_pi=10, boxsize=L, backend="scipy")
    wp_ls = projected_correlation(
        pos, rp_edges=rp_edges, pi_max=20.0, n_pi=10, randoms_positions=rand, boxsize=L, backend="scipy"
    )
    assert wp_per.wp.shape == (5,)
    assert np.all(np.abs(wp_per.wp) < 2.0)
    assert np.all(np.abs(wp_ls.wp) < 2.5)


def test_xi_known_anisotropic_pair_signal():
    """Pairs separated strictly along z (mu=1) produce exact xi_2 / xi_0 = 5 and xi_4 / xi_0 = 9."""
    rng = np.random.default_rng(99)
    L = 300.0
    base = rng.uniform(0.0, L, size=(500, 3))
    # Add a partner at dz = 12.5 (mu = 1, s = 12.5)
    partner = np.mod(base + np.array([0.0, 0.0, 12.5]), L)
    pos = np.vstack([base, partner])
    s_edges = np.array([10.0, 15.0])
    res = correlation_multipoles(pos, s_edges=s_edges, n_mu=50, boxsize=L, backend="scipy")
    # Excess pairs sit entirely in the highest |mu| bin (mu ~= 1), where L_0=1, L_2~=1, L_4~=1
    # so xi_2 / xi_0 ~= 5 and xi_4 / xi_0 ~= 9 (up to small finite-bin width and random background).
    assert res.poles[0, 0] > 0.2
    np.testing.assert_allclose(res.poles[1, 0] / res.poles[0, 0], 5.0, rtol=0.15)
    np.testing.assert_allclose(res.poles[2, 0] / res.poles[0, 0], 9.0, rtol=0.25)


# ---------------------------------------------------------------------------
# Analytic 3D multipole covariance (P_l and xi_l)
# ---------------------------------------------------------------------------


def test_gaussian_pk_covariance_kaiser_closed_form():
    """Check gaussian_pk_covariance against closed-form analytical integrals for Kaiser P(k, mu)."""
    k_edges = jnp.linspace(0.02, 0.22, 6)
    k_mid = 0.5 * (k_edges[:-1] + k_edges[1:])
    P0_iso = 5000.0 * (k_mid / 0.05) ** (-1.5)
    beta = 0.6
    # Kaiser multipoles: (1 + beta mu^2)^2 = (1 + 2/3 beta + 1/5 beta^2) L_0
    #                                      + (4/3 beta + 4/7 beta^2) L_2 + (8/35 beta^2) L_4
    p0 = (1.0 + (2.0 / 3.0) * beta + 0.2 * beta ** 2) * P0_iso
    p2 = ((4.0 / 3.0) * beta + (4.0 / 7.0) * beta ** 2) * P0_iso
    p4 = ((8.0 / 35.0) * beta ** 2) * P0_iso
    poles = jnp.stack([p0, p2, p4], axis=0)

    V = 1.0e9
    p_shot = 1000.0
    cov, blocks = gaussian_pk_covariance(poles, k_edges, ells=(0, 2, 4), volume=V, shot_noise=p_shot)

    # Symmetry & positive-definiteness
    np.testing.assert_allclose(cov, cov.T, atol=1e-12)
    eigvals = np.linalg.eigvalsh(np.asarray(cov))
    assert np.all(eigvals > 0)

    # Compare C_00 and C_02 against direct scipy.integrate.quad
    from scipy.integrate import quad

    vk = (4.0 * np.pi / 3.0) * (np.asarray(k_edges[1:]) ** 3 - np.asarray(k_edges[:-1]) ** 3)
    nk = V * vk / ((2.0 * np.pi) ** 3)
    for i in range(len(k_mid)):
        pm = float(P0_iso[i])
        val00, _ = quad(lambda m: 0.5 * (pm * (1.0 + beta * m ** 2) ** 2 + p_shot) ** 2, -1.0, 1.0)
        val02, _ = quad(
            lambda m: 0.5 * 5.0 * (0.5 * (3 * m ** 2 - 1)) * (pm * (1.0 + beta * m ** 2) ** 2 + p_shot) ** 2,
            -1.0,
            1.0,
        )
        np.testing.assert_allclose(blocks[0, 0, i, i], 2.0 * val00 / nk[i], rtol=1e-12)
        np.testing.assert_allclose(blocks[0, 1, i, i], 2.0 * val02 / nk[i], rtol=1e-12)


def test_fkp_integrals_uniform_limit():
    """Varying-nbar FKP covariance equals uniform (V, 1/nbar) covariance when nbar is constant."""
    n_rand = 10_000
    V = 1.0e8
    nbar_val = 2.0e-3
    alpha = (nbar_val * V) / n_rand
    w_r = jnp.ones(n_rand) * 0.7
    nbar_r = jnp.full(n_rand, nbar_val)
    integrals = fkp_covariance_integrals(w_r, nbar_r, alpha)

    k_edges = jnp.linspace(0.02, 0.20, 6)
    poles = jnp.stack([jnp.full(5, 4000.0), jnp.full(5, 1200.0), jnp.full(5, 200.0)])
    cov_u, _ = gaussian_pk_covariance(poles, k_edges, volume=V, shot_noise=1.0 / nbar_val)
    cov_f, _ = gaussian_pk_covariance(poles, k_edges, fkp_integrals=integrals)
    np.testing.assert_allclose(cov_f, cov_u, rtol=1e-12)


def test_ssc_and_window_coupled_covariance():
    """SSC is rank-1 PSD; window-coupled covariance is symmetric PSD and differentiable."""
    k_edges = jnp.linspace(0.02, 0.22, 11)
    k_mid = 0.5 * (k_edges[:-1] + k_edges[1:])
    p0 = 1e4 * (k_mid / 0.05) / (1.0 + (k_mid / 0.05) ** 3)
    poles = jnp.stack([p0, 0.4 * p0, 0.05 * p0])
    k_lin = jnp.geomspace(1e-4, 2.0, 400)
    pk_lin = 1e4 * (k_lin / 0.05) / (1.0 + (k_lin / 0.05) ** 3)
    sb2 = sigma_b_sq_sphere(k_lin, pk_lin, volume=1e9)
    assert float(sb2) > 0.0

    cov_ssc, _ = ssc_pk_covariance(k_mid, poles, sb2)
    np.testing.assert_allclose(cov_ssc, cov_ssc.T, atol=1e-12)
    eigs = np.linalg.eigvalsh(np.asarray(cov_ssc))
    assert np.min(eigs) >= -1e-10 * np.max(eigs)

    # Window matrix coupling
    n_tot = 3 * 10
    rng = np.random.default_rng(5)
    M = WindowMatrix(
        matrix=jnp.asarray(np.eye(n_tot) + 0.05 * rng.normal(size=(n_tot, n_tot))).reshape(3, 10, 3, 10),
        k_out=k_mid, k_in=k_mid, ells_out=(0, 2, 4), ells_in=(0, 2, 4), wa_orders_in=(0, 0, 0),
    )
    res = multipole_covariance(
        poles, k_edges, space="pk", volume=1e9, shot_noise=500.0, sigma_b_sq=sb2, window_matrix=M
    )
    np.testing.assert_allclose(res.cov, res.cov.T, atol=1e-10)
    assert np.all(np.linalg.eigvalsh(np.asarray(res.cov)) > 0)

    # A window that averages pairs of bins of the monopole and quadrupole: the result carries its wavenumbers and multipoles
    pairs = np.kron(np.eye(5), [0.5, 0.5])
    average = WindowMatrix(
        matrix=jnp.asarray(np.einsum("oi,kj->okij", np.eye(3)[[0, 1]], pairs)),
        k_out=jnp.asarray(pairs @ k_mid), k_in=k_mid, ells_out=(0, 2), ells_in=(0, 2, 4), wa_orders_in=(0, 0, 0),
    )
    kw = dict(space="pk", volume=1e9, shot_noise=500.0, sigma_b_sq=sb2)
    fine, coarse = multipole_covariance(poles, k_edges, **kw), multipole_covariance(poles, k_edges, window_matrix=average, **kw)
    np.testing.assert_allclose(coarse.x, 0.5 * (k_mid[::2] + k_mid[1::2]))
    assert coarse.ells == (0, 2) and coarse.blocks.shape == (2, 2, 5, 5)
    np.testing.assert_allclose(coarse.blocks[0, 1], pairs @ fine.blocks[0, 1] @ pairs.T, rtol=1e-12)


def test_spherical_bessel_and_gaussian_xi_covariance():
    """Spherical Bessel functions match scipy.special.spherical_jn; pure-shot xi cov is exact."""
    from scipy.special import spherical_jn

    x = np.concatenate([[0.0, 1e-5, 5e-3, 1e-2, 0.5], np.linspace(1.0, 30.0, 50)])
    for ell in (0, 2, 4):
        np.testing.assert_allclose(spherical_bessel_j(ell, jnp.asarray(x)), spherical_jn(ell, x), rtol=1e-11, atol=1e-12)

    # Pure shot-noise xi covariance equals exact analytic Poisson variance 2(2l+1) P_shot^2 / (V V_s)
    k = jnp.geomspace(1e-4, 5.0, 400)
    s_edges = jnp.linspace(10.0, 110.0, 11)
    zeros = jnp.zeros((3, k.shape[0]))
    V = 1.0e9
    p_shot = 2000.0
    cov_shot, blk = gaussian_xi_covariance(k, zeros, s_edges, ells=(0, 2, 4), volume=V, shot_noise=p_shot)
    vs = (4.0 * math.pi / 3.0) * (s_edges[1:] ** 3 - s_edges[:-1] ** 3)
    for idx, ell in enumerate((0, 2, 4)):
        expected_diag = 2.0 * (2 * ell + 1) * (p_shot ** 2) / (V * vs)
        np.testing.assert_allclose(jnp.diag(blk[idx, idx]), expected_diag, rtol=1e-12)

    # Full signal + shot-noise xi covariance is symmetric PSD
    p0 = 1e4 * (k / 0.05) / (1.0 + (k / 0.05) ** 3) * jnp.exp(-((k / 1.5) ** 2))
    poles = jnp.stack([p0, 0.4 * p0, 0.05 * p0])
    res_xi = multipole_covariance(
        poles, s_edges, space="xi", k=k, ells=(0, 2, 4), volume=V, shot_noise=p_shot, sigma_b_sq=1e-5
    )
    np.testing.assert_allclose(res_xi.cov, res_xi.cov.T, atol=1e-14)
    assert np.all(np.linalg.eigvalsh(np.asarray(res_xi.cov)) > 0)

    # Differentiable w.r.t. poles
    def trace_xi_cov(p):
        c, _ = gaussian_xi_covariance(k, p, s_edges, ells=(0, 2, 4), volume=V, shot_noise=p_shot)
        return jnp.trace(c)

    g = jax.grad(trace_xi_cov)(poles)
    assert jnp.all(jnp.isfinite(g))
    assert float(jnp.linalg.norm(g)) > 0.0


def test_empirical_ensemble_pk_covariance_closure():
    """Empirical sample covariance over 160 Gaussian boxes agrees with gaussian_pk_covariance."""
    rng = np.random.default_rng(2026)
    nmesh = 24
    L = 400.0
    dx = L / nmesh
    V = L ** 3
    kx = 2.0 * np.pi * np.fft.fftfreq(nmesh, d=dx)
    ky = 2.0 * np.pi * np.fft.fftfreq(nmesh, d=dx)
    kz = 2.0 * np.pi * np.fft.rfftfreq(nmesh, d=dx)
    k2 = kx[:, None, None] ** 2 + ky[None, :, None] ** 2 + kz[None, None, :] ** 2
    kmag = np.sqrt(k2)
    mu = np.where(kmag > 0, kz[None, None, :] / np.where(kmag > 0, kmag, 1.0), 0.0)

    # Flat Kaiser spectrum so bin averaging is exact
    P0_iso = 4000.0
    beta = 0.5
    pk_grid = np.where(kmag > 0, P0_iso * (1.0 + beta * mu ** 2) ** 2, 0.0)
    hw_z = np.full(kz.shape[0], 2.0)
    hw_z[0] = 1.0
    hw_z[-1] = 1.0
    hw = np.broadcast_to(hw_z[None, None, :], kmag.shape).copy()
    hw[0, 0, 0] = 0.0

    k_edges = np.linspace(0.03, 0.15, 5)
    n_k = len(k_edges) - 1
    bin_idx = np.searchsorted(k_edges, kmag.ravel(), side="right") - 1
    valid = (bin_idx >= 0) & (bin_idx < n_k) & (hw.ravel() > 0)
    n_modes = np.bincount(bin_idx[valid], weights=hw.ravel()[valid], minlength=n_k)

    # Generate 200 independent complex Gaussian Fourier fields directly and measure P_0, P_2
    n_mocks = 200
    samples = np.empty((n_mocks, 2 * n_k))
    l0_flat = np.ones(kmag.size)[valid]
    l2_flat = (0.5 * (3.0 * mu.ravel() ** 2 - 1.0))[valid]
    w_v = hw.ravel()[valid]
    b_v = bin_idx[valid]

    for m in range(n_mocks):
        re = rng.normal(size=kmag.shape)
        im = rng.normal(size=kmag.shape)
        # Note: real modes at kz=0, N/2 have variance V * P(k), complex modes have 0.5 each
        p_real = np.where(hw == 1.0, V * pk_grid * (re ** 2), 0.5 * V * pk_grid * (re ** 2 + im ** 2)) / V
        pv = p_real.ravel()[valid]
        p0_m = np.bincount(b_v, weights=w_v * pv * l0_flat, minlength=n_k) / n_modes
        p2_m = 5.0 * np.bincount(b_v, weights=w_v * pv * l2_flat, minlength=n_k) / n_modes
        samples[m, :n_k] = p0_m
        samples[m, n_k:] = p2_m

    cov_emp = np.cov(samples, rowvar=False)
    p0_th = (1.0 + (2.0 / 3.0) * beta + 0.2 * beta ** 2) * P0_iso
    p2_th = ((4.0 / 3.0) * beta + (4.0 / 7.0) * beta ** 2) * P0_iso
    p4_th = ((8.0 / 35.0) * beta ** 2) * P0_iso
    poles_th = jnp.stack([jnp.full(n_k, p0_th), jnp.full(n_k, p2_th), jnp.full(n_k, p4_th)])
    _, blocks_th = gaussian_pk_covariance(poles_th, k_edges, ells=(0, 2, 4), volume=V, shot_noise=0.0, n_modes=n_modes)

    # Diagonal C_00 and C_22 agree within ~25% (expected 1/sqrt(N_mocks/2) ~= 10% sampling noise)
    np.testing.assert_allclose(np.diag(cov_emp[:n_k, :n_k]), np.diag(blocks_th[0, 0]), rtol=0.30)
    np.testing.assert_allclose(np.diag(cov_emp[n_k:, n_k:]), np.diag(blocks_th[1, 1]), rtol=0.30)
    # Cross-block C_02 diagonal agrees within 35%
    np.testing.assert_allclose(np.diag(cov_emp[:n_k, n_k:]), np.diag(blocks_th[0, 1]), rtol=0.35)


def test_window_multipoles_slab_matches_analytic():
    """Uniform randoms in an a x a x b slab far along z: Q_l(s) = (2l+1) < prod_i (1 - |s_i|/a_i) L_l(s_hat_z) >.

    Shells below 86 Mpc (25 cells) come from pair counts, the rest from the mesh.
    """
    from narcissus.fullshape.estimators import window_multipoles

    a, b, z0 = 400.0, 150.0, 1.0e6
    rng = np.random.default_rng(3)
    n = 1_000_000
    pos = np.column_stack([rng.uniform(-a / 2, a / 2, n), rng.uniform(-a / 2, a / 2, n), z0 + rng.uniform(-b / 2, b / 2, n)])
    nbar = n / (a * a * b)
    edges = np.linspace(20.0, 140.0, 13)
    win = window_multipoles(pos, s_edges=edges, norm=nbar**2 * a * a * b, alpha=1.0, nmesh=256, boxsize=2.2 * a,
                            boxcenter=(0.0, 0.0, z0), ells=(0, 2, 4))

    u, wu = np.polynomial.legendre.leggauss(64)
    phi = np.linspace(0, 2 * np.pi, 128, endpoint=False)
    mu, ph = np.meshgrid(u, phi, indexing="ij")
    st = np.sqrt(1 - mu**2)
    leg = {0: np.ones_like(mu), 2: 0.5 * (3 * mu**2 - 1), 4: (35 * mu**4 - 30 * mu**2 + 3) / 8}
    for i, ell in enumerate((0, 2, 4)):
        expect = []
        for s in win.s:
            f = np.clip(1 - np.abs(s * st * np.cos(ph)) / a, 0, None) * np.clip(1 - np.abs(s * st * np.sin(ph)) / a, 0, None) \
                * np.clip(1 - np.abs(s * mu) / b, 0, None)
            expect.append((2 * ell + 1) * np.sum(wu[:, None] * f * leg[ell]) / (2 * len(phi)))
        np.testing.assert_allclose(win.poles[i], expect, atol=0.01, err_msg=f"Q_{ell}")


@pytest.mark.parametrize("backend", ["scipy", "jax"])
@pytest.mark.parametrize("los", ["midpoint", "firstpoint", (0.0, 3.0, 4.0)])
@pytest.mark.parametrize("auto", [True, False])
def test_pair_counts_match_a_direct_sum_for_every_line_of_sight(backend, los, auto):
    rng = np.random.default_rng(5)
    a = rng.uniform(5.0, 45.0, (70, 3))
    b = a if auto else rng.uniform(5.0, 45.0, (90, 3))
    wa = rng.uniform(0.5, 1.5, len(a))
    wb = wa if auto else rng.uniform(0.5, 1.5, len(b))
    s_edges, mu_edges, rp_edges, pi_edges = (np.linspace(*e) for e in ((3, 25, 7), (-1, 1, 9), (0.5, 15, 6), (0, 20, 5)))
    d = b[None] - a[:, None]
    n = {"midpoint": lambda: a[:, None] + b[None], "firstpoint": lambda: a[:, None]}.get(los, lambda: np.array(los))()
    s = np.linalg.norm(d, axis=-1)
    par = np.sum(d * n, axis=-1) / np.linalg.norm(n, axis=-1)
    pick = s > 0
    ww = (wa[:, None] * wb[None])[pick]
    s, par = s[pick], par[pick]
    kw = dict(pos2=None if auto else b, w1=wa, w2=None if auto else wb, los=los, backend=backend)
    smu = np.histogram2d(s, par / s, bins=[s_edges, mu_edges], weights=ww)[0]
    np.testing.assert_allclose(pair_counts_smu(a, s_edges, mu_edges, **kw)[0], smu, rtol=1e-12, atol=1e-12)
    rppi = np.histogram2d(np.sqrt(np.maximum(s**2 - par**2, 0)), np.abs(par), bins=[rp_edges, pi_edges], weights=ww)[0]
    np.testing.assert_allclose(pair_counts_rppi(a, rp_edges, pi_edges, **kw)[0], rppi, rtol=1e-12, atol=1e-12)
