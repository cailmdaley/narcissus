"""Unit tests for narcissus.redshift.redshift_clustering."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy import stats

from narcissus.cosmology import theory
from narcissus.fields import lensing, lognormal, sht
from narcissus.galaxies import clustering
from narcissus.redshift import redshift_clustering as wz

pytestmark = pytest.mark.decision("redshift_calibration.clustering_redshift_likelihood")

jax.config.update("jax_enable_x64", True)


def test_linear_gaussian_marginal_loglik_matches_exact_mvn():
    rng = np.random.default_rng(12)
    n_d, n_p = 15, 3
    A = rng.normal(size=(n_d, n_d))
    C = 0.1 * np.eye(n_d) + 0.02 * (A @ A.T) / n_d
    X = rng.normal(size=(n_d, n_p))
    mu = np.array([1.2, -0.3, 0.5])
    stds = np.array([2.0, 0.8, 1.5])
    Sigma0 = np.diag(stds**2)
    offset = rng.normal(scale=0.1, size=n_d)
    data = offset + X @ mu + rng.normal(scale=0.2, size=n_d)

    chol_c = np.linalg.cholesky(C)
    cov_inv = np.linalg.inv(C)
    logdet_c = 2.0 * np.sum(np.log(np.diag(chol_c)))
    prec0 = np.diag(1.0 / (stds**2))
    logdet_p0 = np.sum(-2.0 * np.log(stds))

    ll_fast = float(
        wz._linear_gaussian_marginal_loglik(
            jnp.asarray(data),
            jnp.asarray(cov_inv),
            jnp.asarray(logdet_c),
            jnp.asarray(X),
            jnp.asarray(mu),
            jnp.asarray(prec0),
            jnp.asarray(logdet_p0),
            offset=jnp.asarray(offset),
        )
    )
    ll_exact = float(
        stats.multivariate_normal.logpdf(data, mean=offset + X @ mu, cov=C + X @ Sigma0 @ X.T)
    )
    assert np.isclose(ll_fast, ll_exact, rtol=1e-12, atol=1e-12)


def test_powerlaw_marginal_loglik_matches_direct_quadrature_and_gradients():
    cosmo = theory.Cosmology(sigma_8=0.811, A_s=None)
    z_edges = np.linspace(0.2, 1.0, 17)
    z_grid = np.linspace(0.0, 1.4, 281)
    ops = wz.build_wz_operators(cosmo, z_edges, z_grid, scale_range=(1.5, 5.0), nonlinear=True)

    nz_true = np.exp(-0.5 * ((z_grid - 0.6) / 0.12) ** 2)
    nz_true /= np.trapezoid(nz_true, z_grid)
    b_u = 1.4 * ((1.0 + z_grid) / 1.6) ** 1.1
    b_r = np.full(len(ops.z_mid), 1.5)
    c_mag_u = 1.8

    # Synthetic noiseless nz_bias data
    y_true = np.asarray(
        (ops.R_mat @ (b_u * nz_true))
        + c_mag_u * (ops.M_r_to_u @ nz_true) / ops.w_mm_slice
    )
    cov = np.diag((0.05 * np.ones_like(y_true)) ** 2)

    ll_gh = float(
        wz.wz_log_likelihood_nz(
            jnp.asarray(nz_true),
            jnp.asarray(y_true),
            jnp.asarray(cov),
            ops,
            b_r=jnp.asarray(b_r),
            bias_model="powerlaw",
            alpha_prior=(1.0, 0.8),
            b0_prior=(1.5, 2.0),
            include_magnification=True,
            c_mag_u_prior=(0.0, 3.0),
            n_quad=25,
        )
    )

    # Brute-force Riemann integral over alpha on fine grid
    a_grid = np.linspace(1.0 - 6 * 0.8, 1.0 + 6 * 0.8, 401)
    da = a_grid[1] - a_grid[0]
    lp_a = -0.5 * ((a_grid - 1.0) / 0.8) ** 2 - 0.5 * np.log(2 * np.pi * 0.8**2)
    ll_a = np.array(
        [
            float(
                wz.wz_log_likelihood_nz(
                    jnp.asarray(nz_true),
                    jnp.asarray(y_true),
                    jnp.asarray(cov),
                    ops,
                    b_r=jnp.asarray(b_r),
                    bias_model="powerlaw",
                    alpha_prior=(float(a), 0.0),
                    b0_prior=(1.5, 2.0),
                    include_magnification=True,
                    c_mag_u_prior=(0.0, 3.0),
                )
            )
            for a in a_grid
        ]
    )
    ll_brute = float(np.log(np.sum(np.exp(lp_a + ll_a - np.max(lp_a + ll_a)) * da)) + np.max(lp_a + ll_a))
    assert np.isclose(ll_gh, ll_brute, rtol=1e-7, atol=1e-7)

    # Check JAX gradient w.r.t. (dz_shift, stretch) against central finite differences
    def f(params):
        nz_c = wz.shift_stretch_nz(ops.z_grid, jnp.asarray(nz_true), params[0], params[1])
        return wz.wz_log_likelihood_nz(
            nz_c,
            jnp.asarray(y_true),
            jnp.asarray(cov),
            ops,
            b_r=jnp.asarray(b_r),
            bias_model="powerlaw",
            alpha_prior=(1.0, 0.8),
            include_magnification=True,
            c_mag_u_prior=(0.0, 3.0),
        )

    # Evaluate away from exact z_grid multiples (0.005) where linear jnp.interp has a slope kink
    p0 = jnp.array([0.023, 1.053])
    g_ad = np.asarray(jax.grad(f)(p0))
    eps = 1e-6
    g_fd = np.zeros(2)
    for k in range(2):
        dp = np.zeros(2)
        dp[k] = eps
        g_fd[k] = (float(f(p0 + dp)) - float(f(p0 - dp))) / (2.0 * eps)
    assert np.allclose(g_ad, g_fd, rtol=1e-5, atol=1e-5)


def test_shift_stretch_and_modes_recovery_noiseless():
    cosmo = theory.Cosmology(sigma_8=0.811, A_s=None)
    z_edges = np.linspace(0.15, 1.15, 21)
    z_grid = np.linspace(0.0, 1.4, 281)
    ops = wz.build_wz_operators(cosmo, z_edges, z_grid, scale_range=(1.5, 5.0))

    nz_fid = np.exp(-0.5 * ((z_grid - 0.60) / 0.12) ** 2)
    nz_fid /= np.trapezoid(nz_fid, z_grid)

    dz_true = 0.045
    stretch_true = 1.12
    nz_true = np.asarray(wz.shift_stretch_nz(ops.z_grid, jnp.asarray(nz_fid), dz_true, stretch_true))
    b_u_true = 1.3 * ((1.0 + z_grid) / 1.65) ** 1.4
    b_r = np.full(len(ops.z_mid), 1.6)
    c_mag_u_true = 2.4

    y_true = np.asarray(
        (ops.R_mat @ (b_u_true * nz_true))
        + c_mag_u_true * (ops.M_r_to_u @ nz_true) / ops.w_mm_slice
    )
    sigma = 0.02 * np.ones_like(y_true)
    meas = wz.ClusteringMeasurement(
        z_edges=z_edges,
        z_mid=np.asarray(ops.z_mid),
        dz=np.asarray(ops.dz),
        w_ur=y_true * b_r * np.asarray(ops.w_mm_slice),
        w_ur_err=sigma * b_r * np.asarray(ops.w_mm_slice),
        w_ur_cov=np.diag((sigma * b_r * np.asarray(ops.w_mm_slice)) ** 2),
        w_ur_jk=np.zeros((2, len(y_true))),
        w_rr=b_r**2 * np.asarray(ops.w_mm_slice) / np.asarray(ops.dz),
        w_rr_err=np.zeros_like(b_r),
        w_rr_jk=np.zeros((2, len(y_true))),
        w_mm=np.asarray(ops.w_mm_slice),
        b_r=b_r,
        nz_bias=y_true,
        nz_bias_err=sigma,
        nz_bias_cov=np.diag(sigma**2),
        nz_bias_jk=np.zeros((2, len(y_true))),
        scale_range=(1.5, 5.0),
        scale_unit="cMpc",
        estimator="LS",
        weight_mode="bin",
        r_power=-1.0,
        n_patch=0,
    )

    # With magnification + bias marginalisation, exact shift and mean redshift are recovered
    fit = wz.fit_nz_shift_stretch(
        meas,
        ops,
        nz_fid,
        bias_model="powerlaw",
        alpha_prior=(1.4, 0.5),
        include_magnification=True,
        c_mag_u_prior=(0.0, 4.0),
        dz_prior=(0.0, 0.2),
        ln_stretch_prior=(0.0, 0.3),
    )
    z_mean_true = float(np.trapezoid(z_grid * nz_true, z_grid))
    assert abs(fit.z_mean_post - z_mean_true) < 0.008
    assert abs(fit.dz_map - dz_true) < 0.015

    # Without magnification modelling (holding true bias slope fixed), positive c_mag_u pulls <z> low
    fit_nomag = wz.fit_nz_shift_stretch(
        meas,
        ops,
        nz_fid,
        bias_model="powerlaw",
        alpha_prior=(1.4, 0.0),
        include_magnification=False,
        dz_prior=(0.0, 0.2),
        ln_stretch_prior=(0.0, 0.3),
        n_dz=101,
    )
    assert fit_nomag.z_mean_post < z_mean_true - 0.003

    # Mode amplitude fit recovery
    d1 = np.gradient(nz_fid, z_grid)
    d2 = np.gradient(d1, z_grid)
    modes = np.stack([-0.05 * d1, 0.004 * d2], axis=0)
    u_true = np.array([0.8, -0.4])
    nz_m_true = np.asarray(wz.mode_amplitude_nz(ops.z_grid, jnp.asarray(nz_fid), jnp.asarray(modes), jnp.asarray(u_true)))
    y_m = np.asarray(ops.R_mat @ (1.3 * nz_m_true))
    meas_m = wz.ClusteringMeasurement(
        z_edges=z_edges,
        z_mid=np.asarray(ops.z_mid),
        dz=np.asarray(ops.dz),
        w_ur=y_m * b_r * np.asarray(ops.w_mm_slice),
        w_ur_err=sigma * b_r * np.asarray(ops.w_mm_slice),
        w_ur_cov=np.diag((sigma * b_r * np.asarray(ops.w_mm_slice)) ** 2),
        w_ur_jk=np.zeros((2, len(y_m))),
        w_rr=b_r**2 * np.asarray(ops.w_mm_slice) / np.asarray(ops.dz),
        w_rr_err=np.zeros_like(b_r),
        w_rr_jk=np.zeros((2, len(y_m))),
        w_mm=np.asarray(ops.w_mm_slice),
        b_r=b_r,
        nz_bias=y_m,
        nz_bias_err=sigma,
        nz_bias_cov=np.diag(sigma**2),
        nz_bias_jk=np.zeros((2, len(y_m))),
        scale_range=(1.5, 5.0),
        scale_unit="cMpc",
        estimator="LS",
        weight_mode="bin",
        r_power=-1.0,
        n_patch=0,
    )
    # Note: for a Gaussian n(z), a linear bias slope c_1*(z - z0) is exactly degenerate with
    # the first-derivative shift mode m_1 = -d(n_fid)/dz; constrain the linear bias slope so u is identifiable.
    mfit = wz.fit_nz_modes(
        meas_m,
        ops,
        nz_fid,
        modes,
        bias_model="poly",
        poly_order=1,
        poly_prior_stds=(3.0, 0.05),
        include_magnification=False,
        u_prior_std=3.0,
    )
    zm_m_true = float(np.trapezoid(z_grid * nz_m_true, z_grid))
    assert abs(mfit.z_mean_post - zm_m_true) < 0.005

    # Hartlap guard: full covariance with n_patch <= n_d + 2 raises; diagonal_cov=True succeeds
    meas_few = wz.ClusteringMeasurement(**{**meas.__dict__, "n_patch": 10})
    with pytest.raises(ValueError, match="diagonal_cov=True"):
        wz.fit_nz_shift_stretch(meas_few, ops, nz_fid, diagonal_cov=False, hartlap=True)
    fit_diag = wz.fit_nz_shift_stretch(
        meas_few,
        ops,
        nz_fid,
        bias_model="powerlaw",
        alpha_prior=(1.4, 0.5),
        include_magnification=True,
        c_mag_u_prior=(0.0, 4.0),
        diagonal_cov=True,
    )
    assert abs(fit_diag.z_mean_post - z_mean_true) < 0.008


def test_measure_clustering_matches_yet_another_wizz(tmp_path):
    treecorr = pytest.importorskip("treecorr")
    yaw = pytest.importorskip("yaw")
    from astropy.cosmology import FlatLambdaCDM

    # Small clustered mock on a 40-deg polar cap
    cosmo = theory.Cosmology(omega_m=0.3153, omega_b=0.0493, h=0.6736, sigma_8=0.811, A_s=None, m_nu=0.0)
    nside = 64
    lmax = 128
    z_edges = np.array([0.3, 0.5, 0.7, 0.9])
    shells = [
        theory.RadialWindow(
            za=jnp.linspace(z_edges[i], z_edges[i + 1], 16),
            wa=jnp.ones(16),
            zeff=0.5 * (z_edges[i] + z_edges[i + 1]),
        )
        for i in range(len(z_edges) - 1)
    ]
    cls = theory.shell_cls(cosmo, shells, lmax=lmax)
    lat = jax.random.normal(jax.random.key(3), (len(shells), 2 * sht.nalm(lmax) - (lmax + 1)))
    deltas = np.asarray(lognormal.lognormal_shells(cls, lat, nside, lmax=lmax, ncorr=2))

    # Northern cap visibility
    import ducc0

    hb = ducc0.healpix.Healpix_Base(nside, "RING")
    ang = hb.pix2ang(np.arange(hb.npix(), dtype=np.int64))
    vis = ((ang[:, 0] < np.radians(40.0))).astype(np.float64)

    z_g = np.linspace(0.3, 0.9, 121)
    nz_ref = np.ones_like(z_g)
    nz_unk = np.exp(-0.5 * ((z_g - 0.60) / 0.12) ** 2)

    cat_ref = clustering.sample_galaxies(deltas, shells, z_g, nz_ref, ngal=0.002, key=jax.random.key(4), bias=1.5, visibility=vis)
    cat_unk = clustering.sample_galaxies(deltas, shells, z_g, nz_unk, ngal=0.002, key=jax.random.key(5), bias=1.3, visibility=vis)
    ra_rr, dec_rr, z_rr = clustering.sample_uniform_randoms(0.008, jax.random.key(6), visibility=vis, z_nz=z_g, nz=nz_ref)
    ra_ru, dec_ru, _ = clustering.sample_uniform_randoms(0.008, jax.random.key(7), visibility=vis)

    # Build shared TreeCorr k-means patches so both codes use identical patches
    n_patch = 8
    base = treecorr.Catalog(ra=ra_rr, dec=dec_rr, ra_units="deg", dec_units="deg", npatch=n_patch, rng=np.random.default_rng(0))
    pc = base.patch_centers
    p_rr = base.patch
    p_r = treecorr.Catalog(ra=cat_ref.ra, dec=cat_ref.dec, ra_units="deg", dec_units="deg", patch_centers=pc).patch
    p_u = treecorr.Catalog(ra=cat_unk.ra, dec=cat_unk.dec, ra_units="deg", dec_units="deg", patch_centers=pc).patch
    p_ru = treecorr.Catalog(ra=ra_ru, dec=dec_ru, ra_units="deg", dec_units="deg", patch_centers=pc).patch

    meas = wz.measure_clustering_redshifts(
        cat_unk.ra,
        cat_unk.dec,
        cat_ref.ra,
        cat_ref.dec,
        cat_ref.z,
        ra_rr,
        dec_rr,
        z_edges,
        cosmo=cosmo,
        z_rand_ref=z_rr,
        ra_rand_unk=ra_ru,
        dec_rand_unk=dec_ru,
        scale_range=(5.0, 20.0),
        scale_unit="pMpc",
        n_rad_bins=25,
        estimator="LS",
        weight_mode="pair",
        r_power=-1.0,
        patch_unk=p_u,
        patch_ref=p_r,
        patch_rand_ref=p_rr,
        patch_rand_unk=p_ru,
        bin_slop=0.0,
    )

    # Compare against yet_another_wizz on identical catalogues & patches
    astropy_cosmo = FlatLambdaCDM(H0=100.0 * float(cosmo.h), Om0=float(cosmo.omega_m))
    cfg = yaw.Configuration.create(
        rmin=5.0,
        rmax=20.0,
        unit="Mpc",
        rweight=-1.0,
        resolution=25,
        edges=z_edges,
        closed="left",
        cosmology=astropy_cosmo,
        max_workers=1,
    )
    import pyarrow as pa
    import pyarrow.parquet as pq

    p_r_pq = tmp_path / "r.parquet"
    p_rr_pq = tmp_path / "rr.parquet"
    p_u_pq = tmp_path / "u.parquet"
    p_ru_pq = tmp_path / "ru.parquet"
    pq.write_table(pa.table({"ra": cat_ref.ra, "dec": cat_ref.dec, "z": cat_ref.z, "patch": p_r}), p_r_pq)
    pq.write_table(pa.table({"ra": ra_rr, "dec": dec_rr, "z": z_rr, "patch": p_rr}), p_rr_pq)
    pq.write_table(pa.table({"ra": cat_unk.ra, "dec": cat_unk.dec, "patch": p_u}), p_u_pq)
    pq.write_table(pa.table({"ra": ra_ru, "dec": dec_ru, "patch": p_ru}), p_ru_pq)

    yc_r = yaw.Catalog.from_file(tmp_path / "r", p_r_pq, ra_name="ra", dec_name="dec", redshift_name="z", patch_name="patch", overwrite=True, max_workers=1)
    yc_rr = yaw.Catalog.from_file(tmp_path / "rr", p_rr_pq, ra_name="ra", dec_name="dec", redshift_name="z", patch_name="patch", overwrite=True, max_workers=1)
    yc_u = yaw.Catalog.from_file(tmp_path / "u", p_u_pq, ra_name="ra", dec_name="dec", patch_name="patch", overwrite=True, max_workers=1)
    yc_ru = yaw.Catalog.from_file(tmp_path / "ru", p_ru_pq, ra_name="ra", dec_name="dec", patch_name="patch", overwrite=True, max_workers=1)

    y_cross = yaw.crosscorrelate(cfg, yc_r, yc_u, ref_rand=yc_rr, unk_rand=yc_ru, max_workers=1)[0].sample()
    y_auto = yaw.autocorrelate(cfg, yc_r, random=yc_rr, max_workers=1)[0].sample()

    # Exact pair-count agreement at bin_slop=0
    assert np.allclose(meas.w_ur, y_cross.data, rtol=1e-2, atol=2e-3)
    assert np.allclose(meas.w_rr, y_auto.data, rtol=1e-2, atol=2e-3)
    assert np.allclose(meas.w_ur_err, y_cross.error, rtol=5e-2, atol=2e-3)


def test_measure_clustering_sparse_explicit_patches():
    """Explicit patch arrays keep full n_patch even when a slice omits the highest patch ID."""
    rng = np.random.default_rng(7)
    n_patch = 6
    ra_u = rng.uniform(210.0, 214.0, 600)
    dec_u = rng.uniform(45.0, 49.0, 600)
    ra_rr = rng.uniform(210.0, 214.0, 1200)
    dec_rr = rng.uniform(45.0, 49.0, 1200)
    p_u = np.arange(len(ra_u)) % n_patch
    p_rr = np.arange(len(ra_rr)) % n_patch

    # Reference slice 0 has all patches 0..5; slice 1 deliberately omits patch 5
    ra_r = rng.uniform(210.0, 214.0, 240)
    dec_r = rng.uniform(45.0, 49.0, 240)
    z_r = np.concatenate([np.full(120, 0.35), np.full(120, 0.55)])
    p_r = np.concatenate([np.arange(120) % n_patch, np.arange(120) % (n_patch - 1)])

    meas = wz.measure_clustering_redshifts(
        ra_u,
        dec_u,
        ra_r,
        dec_r,
        z_r,
        ra_rr,
        dec_rr,
        np.array([0.30, 0.45, 0.60]),
        ra_rand_unk=ra_rr,
        dec_rand_unk=dec_rr,
        scale_range=(1.5, 5.0),
        scale_unit="cMpc",
        n_rad_bins=4,
        estimator="LS",
        patch_unk=p_u,
        patch_ref=p_r,
        patch_rand_ref=p_rr,
        patch_rand_unk=p_rr,
        bin_slop=0.1,
    )
    assert meas.n_patch == n_patch
    assert meas.w_ur_jk.shape == (n_patch, 2)
    assert np.all(np.isfinite(meas.w_ur))
    assert np.all(np.isfinite(meas.w_ur_jk))
