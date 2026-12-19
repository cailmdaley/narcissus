"""Tests for Hoffman-Ribak and gradient-based constrained realizations."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from narcissus.fields import condition, lognormal, sht

pytestmark = pytest.mark.decision("lightcone_engine.constrained_realization_solver")

jax.config.update("jax_enable_x64", True)


def _toy_shell_cls(n_shells: int, lmax: int, ncorr: int | None = None) -> np.ndarray:
    """Smooth positive-definite shell C_ell matrix with zero monopole and dipole."""
    ell = np.arange(lmax + 1, dtype=np.float64)
    base = np.zeros(lmax + 1, dtype=np.float64)
    base[2:] = 3e-4 / (ell[2:] + 12.0) ** 1.3
    cls = np.zeros((n_shells, n_shells, lmax + 1), dtype=np.float64)
    for i in range(n_shells):
        amp_i = 1.0 + 0.2 * i
        for j in range(n_shells):
            lag = abs(i - j)
            if ncorr is not None and lag > ncorr:
                continue
            amp_j = 1.0 + 0.2 * j
            corr = np.exp(-0.55 * lag) * np.exp(-lag * ell / (4.0 * max(lmax, 1)))
            cls[i, j] = np.sqrt(amp_i * amp_j) * corr * base
    return cls


def _dcsbi_conditional_mean(cov_ell, lmax, constrained_lmax, d_lm_obs, w_partner, n_ell_partner):
    """Conditional mean drawn by dcsbi's `_draw_multivariate_alms` when its fluctuations are zero.

    The conditioning lines of `_draw_multivariate_alms` in data-conditioned-sbi
    (Cail Daley), `src/dcsbi/glass_sim.py` at commit 1d78095, with healpy indexing
    replaced by `sht.alm_ell_m` (same ordering).
    """
    ell_alm, _ = sht.alm_ell_m(lmax)
    ell_obs, _ = sht.alm_ell_m(sht.alm_size_to_lmax(d_lm_obs.shape[1]))
    alms = np.zeros((cov_ell.shape[1], ell_alm.size), dtype=np.complex128)
    for ell in range(2, constrained_lmax + 1):
        eigvals, eigvecs = np.linalg.eigh(cov_ell[ell])
        C_reg = (eigvecs * np.maximum(eigvals, 0.0)) @ eigvecs.T
        S = w_partner @ C_reg @ w_partner.T + np.diag(n_ell_partner[ell])
        K = C_reg @ w_partner.T @ np.linalg.solve(S, np.eye(S.shape[0]))
        alms[:, ell_alm == ell] = K @ d_lm_obs[:, ell_obs == ell]
    return alms


def test_iternorm_covariance_matches_band_truncated_gls():
    """Verify `lognormal.iternorm_weights` realizes exact band-truncated covariance `L L^T`."""
    n_shells, lmax, ncorr = 6, 20, 2
    gls = jnp.asarray(_toy_shell_cls(n_shells, lmax, ncorr=ncorr))
    weights = lognormal.iternorm_weights(gls, ncorr)
    # Build dense L per ell
    l_mat = np.zeros((lmax + 1, n_shells, n_shells), dtype=np.float64)
    for i, w_i in enumerate(weights):
        w_np = np.asarray(w_i)
        n_used = w_np.shape[-1]
        l_mat[:, i, i - n_used + 1 : i + 1] = w_np
    cov_realized = np.einsum("lik,ljk->ijl", l_mat, l_mat)
    np.testing.assert_allclose(cov_realized, np.asarray(gls), rtol=1e-13, atol=1e-16)


@pytest.mark.parametrize("ncorr", [None, 2])
def test_noiseless_exact_constraint_and_unconditioned_bit_identity(ncorr: int | None):
    """Noiseless linear conditioning hits `W a_cond == d_obs` and leaves unconditioned modes bit-identical."""
    n_shells, n_obs, lmax, lmax_cond = 5, 2, 24, 14
    gls = jnp.asarray(_toy_shell_cls(n_shells, lmax, ncorr=ncorr))
    rng = np.random.default_rng(11 + (0 if ncorr is None else ncorr))
    w = jnp.asarray(
        [
            [0.4, 0.3, 0.2, 0.1, 0.0],
            [0.0, 0.15, 0.25, 0.35, 0.25],
        ],
        dtype=jnp.float64,
    )
    n_real = (lmax + 1) ** 2
    z_true = jnp.asarray(rng.standard_normal((n_shells, n_real)))
    a_true = lognormal.correlate_latents(gls, z_true, lmax=lmax, ncorr=ncorr)
    # Truncate observed alms to lmax_cond packing to test cross-lmax embedding
    obs_full = jnp.einsum("ms,sp->mp", w, a_true)
    src_idx, dst_idx = condition._alm_transfer_indices(lmax, lmax_cond, 0, lmax_cond)
    d_obs = jnp.zeros((n_obs, sht.nalm(lmax_cond)), dtype=obs_full.dtype).at[:, dst_idx].set(
        obs_full[:, src_idx]
    )

    z_draw = jnp.asarray(rng.standard_normal((n_shells, n_real)))
    a_uncond = lognormal.correlate_latents(gls, z_draw, lmax=lmax, ncorr=ncorr)
    a_cond_eager = condition.condition_hr(
        gls, d_obs, z_draw, obs_weights=w, noise_cov=None, lmin=2, lmax_cond=lmax_cond, ncorr=ncorr
    )
    a_cond = jax.jit(
        lambda z: condition.condition_hr(
            gls, d_obs, z, obs_weights=w, noise_cov=None, lmin=2, lmax_cond=lmax_cond, ncorr=ncorr
        )
    )(z_draw)

    ell, _ = sht.alm_ell_m(lmax)
    proj = np.asarray(jnp.einsum("ms,sp->mp", w, a_cond))
    obs_full_np = np.asarray(obs_full)
    m_in = (ell >= 2) & (ell <= lmax_cond)
    m_out = ~m_in
    np.testing.assert_allclose(proj[:, m_in], obs_full_np[:, m_in], rtol=1e-12, atol=1e-14)
    np.testing.assert_array_equal(np.asarray(a_cond_eager)[:, m_out], np.asarray(a_uncond)[:, m_out])
    np.testing.assert_allclose(
        np.asarray(a_cond)[:, m_out], np.asarray(a_uncond)[:, m_out], rtol=1e-14, atol=1e-16
    )


def test_analytic_conditional_mean_and_covariance_ensemble():
    """Verify ensemble conditional mean and covariance per ell against exact analytic formulas."""
    n_shells, n_obs, lmax, lmax_cond = 4, 2, 20, 12
    gls = jnp.asarray(_toy_shell_cls(n_shells, lmax))
    w = jnp.asarray(
        [
            [0.5, 0.3, 0.15, 0.05],
            [0.05, 0.25, 0.4, 0.3],
        ],
        dtype=jnp.float64,
    )
    ell_arr = np.arange(lmax + 1, dtype=np.float64)
    noise = jnp.asarray(
        np.stack(
            [
                3e-6 * (1.0 + 0.05 * ell_arr),
                2e-6 * (1.0 + 0.03 * ell_arr),
            ],
            axis=0,
        )
    )
    noise = noise.at[:, :2].set(0.0)

    rng = np.random.default_rng(42)
    n_real = (lmax + 1) ** 2
    z_true = jnp.asarray(rng.standard_normal((n_shells, n_real)))
    n_true = jnp.asarray(rng.standard_normal((n_obs, n_real)))
    a_true = lognormal.correlate_latents(gls, z_true, lmax=lmax)
    u_n = sht.real_to_complex_alm(n_true, lmax)
    ell_alm, m_alm = sht.alm_ell_m(lmax)
    d_obs = jnp.einsum("ms,sp->mp", w, a_true) + u_n * jnp.sqrt(noise)[:, ell_alm]

    ops = condition.condition_hr_operators(
        gls, obs_weights=w, noise_cov=noise, lmin=2, lmax_cond=lmax_cond
    )
    # Analytic conditional mean
    gain_l = jnp.moveaxis(ops.gain, -1, 0)
    mu_analytic = np.asarray(jnp.einsum("psm,mp->sp", gain_l[ell_alm], d_obs))
    cov_analytic = np.asarray(ops.cond_cov)  # (S, S, lmax+1)

    # Zero-latent call gives exact conditional mean
    mu_zero = np.asarray(
        condition.condition_hr(
            gls,
            d_obs,
            jnp.zeros((n_shells, n_real)),
            obs_weights=w,
            noise_cov=noise,
            noise_latents=jnp.zeros((n_obs, n_real)),
            lmin=2,
            lmax_cond=lmax_cond,
        )
    )
    np.testing.assert_allclose(mu_zero, mu_analytic, rtol=1e-14, atol=1e-16)

    # Ensemble of 2000 draws conditioned on the SAME fixed d_obs
    n_ens = 2000
    draw_fn = jax.jit(
        jax.vmap(
            lambda z, nz: condition.condition_hr(
                gls,
                d_obs,
                z,
                obs_weights=w,
                noise_cov=noise,
                noise_latents=nz,
                lmin=2,
                lmax_cond=lmax_cond,
            )
        )
    )
    z_ens = jnp.asarray(rng.standard_normal((n_ens, n_shells, n_real)))
    nz_ens = jnp.asarray(rng.standard_normal((n_ens, n_obs, n_real)))
    samples = np.asarray(draw_fn(z_ens, nz_ens))  # (N, S, nalm)

    mean_emp = samples.mean(axis=0)
    resid = samples - mean_emp[None, :, :]

    # Check mean and covariance per ell using real isometric weighting (m=0 weight 1, m>0 weight 2)
    mode_w = np.where(m_alm == 0, 1.0, 2.0)
    mean_z_scores = []
    cov_z_scores = []
    for l in range(2, lmax + 1):
        idx = np.where(ell_alm == l)[0]
        dof_l = 2 * l + 1
        c_ana = cov_analytic[:, :, l]

        # Check sample mean error normalized by expected MC variance C_cond / n_ens
        dm = mean_emp[:, idx] - mu_analytic[:, idx]
        # Quadratic form summed over m (2l+1 real degrees of freedom per shell)
        inv_c = np.linalg.inv(c_ana)
        q = np.sum(mode_w[idx] * np.real(np.einsum("sp,sr,rp->p", np.conj(dm), inv_c, dm)))
        # Expected q ~ chi2(n_shells * dof_l) / n_ens
        chi2_red = (n_ens * q) / (n_shells * dof_l)
        mean_z_scores.append((chi2_red - 1.0) / np.sqrt(2.0 / (n_shells * dof_l)))

        # Empirical per-ell covariance matrix averaged over both N and (2l+1) m-modes
        cov_emp = np.einsum(
            "p,nsp,ntp->st", mode_w[idx], np.conj(resid[:, :, idx]), resid[:, :, idx]
        ).real / ((n_ens - 1) * dof_l)
        # Standard error of Wishart covariance entry (i,j) with M = (n_ens-1)*dof_l real dof
        n_eff = (n_ens - 1) * dof_l
        se = np.sqrt((c_ana * c_ana + np.outer(np.diag(c_ana), np.diag(c_ana))) / n_eff)
        z_mat = (cov_emp - c_ana) / se
        cov_z_scores.append(z_mat[np.triu_indices(n_shells)])

    mean_z = np.array(mean_z_scores)
    cov_z = np.concatenate(cov_z_scores)
    assert np.max(np.abs(mean_z)) < 4.0, f"Conditional mean z-score outlier: max={np.max(np.abs(mean_z))}"
    assert np.max(np.abs(cov_z)) < 4.5, f"Conditional cov z-score outlier: max={np.max(np.abs(cov_z))}"
    assert 0.7 < np.std(cov_z) < 1.3, f"Expected unit-RMS cov z-scores, got std={np.std(cov_z)}"


def test_value_for_value_against_dcsbi_and_dr1_cmbx():
    """Compare value-for-value against dcsbi._draw_multivariate_alms and dr1_cmbx two-pass HR."""

    n_shells, n_obs, lmax, l_split = 4, 2, 24, 14
    gls_np = _toy_shell_cls(n_shells, lmax)
    cov_ell = np.moveaxis(gls_np, -1, 0)  # (lmax+1, S, S)
    w_np = np.array(
        [
            [0.5, 0.3, 0.15, 0.05],
            [0.05, 0.2, 0.45, 0.3],
        ],
        dtype=np.float64,
    )
    ell_arr = np.arange(lmax + 1, dtype=np.float64)
    n_ell_dcsbi = np.stack([2e-6 * (1.0 + 0.02 * ell_arr), 4e-6 * (1.0 + 0.04 * ell_arr)], axis=-1)  # (nl, M)

    rng = np.random.default_rng(77)
    n_real = (lmax + 1) ** 2
    z_obs = jnp.asarray(rng.standard_normal((n_shells, n_real)))
    a_obs_true = lognormal.correlate_latents(jnp.asarray(gls_np), z_obs, lmax=lmax)
    d_obs_np = np.asarray(jnp.einsum("ms,sp->mp", jnp.asarray(w_np), a_obs_true))

    # (1) dcsbi's exact conditional mean mu = K @ d_obs
    mu_dcsbi = _dcsbi_conditional_mean(cov_ell, lmax, l_split, d_obs_np, w_np, n_ell_dcsbi)
    mu_fwd = np.asarray(
        condition.condition_hr(
            jnp.asarray(gls_np),
            jnp.asarray(d_obs_np),
            jnp.zeros((n_shells, n_real)),
            obs_weights=jnp.asarray(w_np),
            noise_cov=jnp.asarray(n_ell_dcsbi.T),
            noise_latents=jnp.zeros((n_obs, n_real)),
            lmin=2,
            lmax_cond=l_split,
        )
    )
    np.testing.assert_allclose(mu_fwd, mu_dcsbi, rtol=1e-13, atol=1e-16)

    # (2) Exact match of conditional covariance C_cond against dcsbi's formula
    ops = condition.condition_hr_operators(
        jnp.asarray(gls_np),
        obs_weights=jnp.asarray(w_np),
        noise_cov=jnp.asarray(n_ell_dcsbi.T),
        lmin=2,
        lmax_cond=l_split,
    )
    for l in range(2, l_split + 1):
        C = cov_ell[l]
        S = w_np @ C @ w_np.T + np.diag(n_ell_dcsbi[l])
        K = C @ w_np.T @ np.linalg.solve(S, np.eye(n_obs))
        c_cond_dcsbi = 0.5 * ((C - K @ w_np @ C) + (C - K @ w_np @ C).T)
        np.testing.assert_allclose(np.asarray(ops.gain[:, :, l]), K, rtol=1e-13, atol=1e-15)
        np.testing.assert_allclose(np.asarray(ops.cond_cov[:, :, l]), c_cond_dcsbi, rtol=1e-13, atol=1e-15)

    # (3) Value-for-value match against dr1_cmbx two-pass external-field HR formula
    # External scalar kappa_in with minimum-norm target cross and f_cond_cap=0.98
    c_in = np.einsum("s,t,stl->l", w_np[0], w_np[0], gls_np) * 1.4
    # Target crosses for 2 observables (intentionally inflate ell=2,3 so f_cond_cap triggers)
    t_cross = np.einsum("ms,t,stl->ml", w_np, w_np[0], gls_np)
    t_cross[:, 2:4] *= 1.5
    c_ad = np.asarray(condition.min_norm_cross_cov(jnp.asarray(gls_np), jnp.asarray(w_np), jnp.asarray(t_cross)))
    z_lat = rng.standard_normal((n_shells, n_real))
    n_lat = rng.standard_normal((n_real,))
    kappa_in = d_obs_np[0]

    # Reference dr1_cmbx formula directly
    a_sim_ref = np.asarray(lognormal.correlate_latents(jnp.asarray(gls_np), jnp.asarray(z_lat), lmax=lmax))
    u_r_ref = np.asarray(sht.real_to_complex_alm(jnp.asarray(n_lat), lmax))
    ell_alm, _ = sht.alm_ell_m(lmax)
    c_ref = c_ad.copy()
    h_ref = np.zeros_like(c_ref)
    r_spec = np.zeros(lmax + 1)
    for l in range(2, lmax + 1):
        h_l = np.linalg.solve(cov_ell[l], c_ref[:, l])
        f_pre = float(h_l @ c_ref[:, l]) / c_in[l]
        if f_pre > 0.98:
            s_l = np.sqrt(0.98 / f_pre)
            c_ref[:, l] *= s_l
            h_l *= s_l
        h_ref[:, l] = h_l
        r_spec[l] = c_in[l] - float(h_l @ c_ref[:, l])
    kappa_sim = np.einsum("sp,sp->p", h_ref[:, ell_alm], a_sim_ref) + u_r_ref * np.sqrt(r_spec)[ell_alm]
    inv_cin = np.where(c_in > 0, 1.0 / np.where(c_in > 0, c_in, 1.0), 0.0)
    delta_k = (kappa_in - kappa_sim) * inv_cin[ell_alm]
    a_cond_dr1 = a_sim_ref + c_ref[:, ell_alm] * delta_k[None, :]

    a_cond_ours = np.asarray(
        condition.condition_hr(
            jnp.asarray(gls_np),
            jnp.asarray(kappa_in),
            jnp.asarray(z_lat),
            cross_cov=jnp.asarray(c_ad),
            obs_cov=jnp.asarray(c_in),
            noise_latents=jnp.asarray(n_lat),
            f_cond_cap=0.98,
            lmin=2,
        )
    )
    np.testing.assert_allclose(a_cond_ours, a_cond_dr1, rtol=1e-13, atol=1e-16)

    # Confirm f_cond_cap triggered on ell=2,3 and stayed untouched elsewhere
    ops_ext = condition.condition_hr_operators(
        jnp.asarray(gls_np),
        cross_cov=jnp.asarray(c_ad),
        obs_cov=jnp.asarray(c_in),
        f_cond_cap=0.98,
        lmin=2,
    )
    assert float(ops_ext.f_pre[2]) > 0.98 and np.isclose(float(ops_ext.f_cond[2]), 0.98, rtol=1e-12)
    assert float(ops_ext.scale[2]) < 1.0
    np.testing.assert_allclose(np.asarray(ops_ext.scale[4:]), 1.0, rtol=1e-14)


def test_condition_hr_gradients_vs_fd():
    """Verify jax.grad of condition_hr w.r.t. gls, obs_alm, obs_weights, noise_cov, and latents."""
    n_shells, n_obs, lmax, lmax_cond = 3, 2, 10, 8
    gls0 = jnp.asarray(_toy_shell_cls(n_shells, lmax))
    w0 = jnp.asarray([[0.6, 0.3, 0.1], [0.1, 0.4, 0.5]], dtype=jnp.float64)
    ell = np.arange(lmax + 1, dtype=np.float64)
    n0 = jnp.asarray(np.stack([2e-6 * (1.0 + 0.1 * ell), 3e-6 * (1.0 + 0.05 * ell)]))
    n0 = n0.at[:, :2].set(0.0)

    rng = np.random.default_rng(101)
    n_real = (lmax + 1) ** 2
    z0 = jnp.asarray(rng.standard_normal((n_shells, n_real)))
    nz0 = jnp.asarray(rng.standard_normal((n_obs, n_real)))
    obs_r0 = jnp.asarray(1e-3 * rng.standard_normal((n_obs, n_real)))
    target_w = jnp.asarray(rng.standard_normal((n_shells, lmax + 1)))

    def loss(amp_g, w, n_scale, obs_r, z, nz):
        obs_alm = sht.real_to_complex_alm(obs_r, lmax)
        a_c = condition.condition_hr(
            amp_g * gls0,
            obs_alm,
            z,
            obs_weights=w,
            noise_cov=n_scale * n0,
            noise_latents=nz,
            lmin=2,
            lmax_cond=lmax_cond,
        )
        cls = jnp.stack([sht.alm2cl(a_c[i], lmax=lmax) for i in range(n_shells)])
        return jnp.sum(target_w * cls)

    f_jit = jax.jit(loss)
    grads = jax.jit(jax.grad(loss, argnums=(0, 1, 2, 3, 4, 5)))(
        jnp.asarray(1.0), w0, jnp.asarray(1.0), obs_r0, z0, nz0
    )
    for g in grads:
        assert np.all(np.isfinite(np.asarray(g))), "Found non-finite gradient in condition_hr"

    args = [jnp.asarray(1.0), w0, jnp.asarray(1.0), obs_r0, z0, nz0]
    eps = 1e-6
    for idx, (arg, g) in enumerate(zip(args, grads)):
        if arg.ndim == 0:
            v = jnp.asarray(1.0)
        else:
            v_np = rng.standard_normal(arg.shape)
            v = jnp.asarray(v_np / np.linalg.norm(v_np))
        args_p = list(args)
        args_m = list(args)
        args_p[idx] = arg + eps * v
        args_m[idx] = arg - eps * v
        fd = float((f_jit(*args_p) - f_jit(*args_m)) / (2.0 * eps))
        ad = float(jnp.sum(g * v))
        np.testing.assert_allclose(ad, fd, rtol=1e-6, atol=1e-11)


def test_masked_rto_exact_gaussian_posterior_and_lognormal_map_grad():
    """Verify exact Gaussian RTO matches closed-form masked posterior mean & cov, and lognormal MAP converges."""
    # Part 1: Exact matrix-inversion posterior check at nside=8, lmax=10, S=2
    nside, lmax, n_shells = 8, 10, 2
    npix = sht.nside2npix(nside)
    n_real = (lmax + 1) ** 2
    gls = jnp.asarray(_toy_shell_cls(n_shells, lmax))
    variances = lognormal.cl2var(jnp.diagonal(gls, axis1=0, axis2=1).T)
    born_w = jnp.asarray([0.4, 0.6], dtype=jnp.float64)

    # Half-sky mask (northern hemisphere)
    mask = np.zeros(npix, dtype=np.float64)
    mask[: npix // 2] = 1.0
    sigma_pix = 0.015
    inv_var = jnp.asarray(mask / (sigma_pix**2))

    rng = np.random.default_rng(314)
    z_true = jnp.asarray(rng.standard_normal((n_shells, n_real)))
    kappa_true = condition.forward_convergence_map(
        z_true, gls, variances, born_w, nside, lmax=lmax, model="gaussian"
    )
    data = kappa_true + jnp.asarray(sigma_pix * rng.standard_normal(npix)) * jnp.asarray(mask)

    # Build exact linear operator A: R^{S*n_real} -> R^{npix} via jacfwd
    def lin_fwd(z_flat):
        return condition.forward_convergence_map(
            z_flat.reshape((n_shells, n_real)), gls, variances, born_w, nside, lmax=lmax, model="gaussian"
        )

    a_mat = np.asarray(jax.jacfwd(lin_fwd)(jnp.zeros(n_shells * n_real)))  # (npix, D)
    w_vec = np.asarray(inv_var)
    prec = np.eye(n_shells * n_real) + a_mat.T @ (w_vec[:, None] * a_mat)
    cov_post_z = np.linalg.inv(prec)
    mu_post_z = cov_post_z @ (a_mat.T @ (w_vec * np.asarray(data)))
    mu_post_pix = a_mat @ mu_post_z
    var_post_pix = np.einsum("pi,ij,pj->p", a_mat, cov_post_z, a_mat)

    # Check MAP reproduces exact closed-form Gaussian posterior mean
    vg_g = condition.make_map_value_and_grad(gls, variances, born_w, nside, lmax=lmax, model="gaussian")
    z_map, info_map = condition.solve_map_latents(
        data, inv_var, gls, variances, born_w, nside, lmax=lmax, model="gaussian", gtol=1e-9, _vg_fn=vg_g
    )
    assert info_map["grad_norm_final"] < 1e-7
    np.testing.assert_allclose(np.asarray(z_map).ravel(), mu_post_z, rtol=1e-6, atol=1e-7)

    # Check ensemble of 120 RTO draws reproduces exact posterior mean & pixel variance inside and outside mask
    n_rto = 120
    kappas_rto = np.zeros((n_rto, npix))
    for i in range(n_rto):
        zp = jnp.asarray(rng.standard_normal((n_shells, n_real)))
        pn = jnp.asarray(rng.standard_normal(npix))
        z_opt, _ = condition.solve_map_latents(
            data,
            inv_var,
            gls,
            variances,
            born_w,
            nside,
            prior_mean=zp,
            pix_noise_std=pn,
            lmax=lmax,
            model="gaussian",
            gtol=1e-7,
            _vg_fn=vg_g,
        )
        kappas_rto[i] = np.asarray(
            condition.forward_convergence_map(z_opt, gls, variances, born_w, nside, lmax=lmax, model="gaussian")
        )

    emp_var_in = np.mean(np.var(kappas_rto[:, mask > 0], axis=0, ddof=1))
    ana_var_in = np.mean(var_post_pix[mask > 0])
    emp_var_out = np.mean(np.var(kappas_rto[:, mask == 0], axis=0, ddof=1))
    ana_var_out = np.mean(var_post_pix[mask == 0])
    # RTO mean matches exact MAP within ~3 sigma_MC, and variances inside & outside mask match within ~12%
    emp_mean = kappas_rto.mean(axis=0)
    z_mean_rms = np.sqrt(np.mean((emp_mean - mu_post_pix) ** 2 / (var_post_pix / n_rto)))
    assert z_mean_rms < 1.35, f"RTO mean z-score RMS too high: {z_mean_rms}"
    np.testing.assert_allclose(emp_var_in, ana_var_in, rtol=0.12)
    np.testing.assert_allclose(emp_var_out, ana_var_out, rtol=0.12)

    # Part 2: Lognormal MAP objective gradient vs FD and convergence
    kappa_ln = condition.forward_convergence_map(
        z_true, gls, variances, born_w, nside, lmax=lmax, model="lognormal"
    )
    data_ln = kappa_ln + jnp.asarray(sigma_pix * rng.standard_normal(npix)) * jnp.asarray(mask)
    vg_ln = condition.make_map_value_and_grad(gls, variances, born_w, nside, lmax=lmax, model="lognormal")
    z_test = jnp.asarray(rng.standard_normal((n_shells, n_real)))
    v = jnp.asarray(rng.standard_normal((n_shells, n_real)))
    v = v / jnp.linalg.norm(v)
    _, g_ln = vg_ln(z_test, data_ln, inv_var, jnp.zeros_like(z_test), jnp.zeros(npix))
    eps = 1e-6
    vp, _ = vg_ln(z_test + eps * v, data_ln, inv_var, jnp.zeros_like(z_test), jnp.zeros(npix))
    vm, _ = vg_ln(z_test - eps * v, data_ln, inv_var, jnp.zeros_like(z_test), jnp.zeros(npix))
    np.testing.assert_allclose(float(jnp.sum(g_ln * v)), float((vp - vm) / (2.0 * eps)), rtol=1e-6, atol=1e-10)

    z_ln_map, info_ln = condition.solve_map_latents(
        data_ln, inv_var, gls, variances, born_w, nside, lmax=lmax, model="lognormal", gtol=1e-7, _vg_fn=vg_ln
    )
    assert info_ln["loss_final"] < info_ln["loss_init"]
    assert info_ln["grad_norm_final"] < 1e-5


def test_min_norm_projection_avoids_c_inversion_and_handles_rank_deficiency():
    """Verify min_norm_cross_cov(return_projection=True, eigenvalue_rtol=...) + projection=..."""
    lmax = 16
    gls_np = _toy_shell_cls(4, lmax)
    # Make shell covariance singular by duplicating shell 0 into shell 3
    gls_sing = gls_np.copy()
    gls_sing[3, :] = gls_sing[0, :]
    gls_sing[:, 3] = gls_sing[:, 0]
    gls_sing[3, 3] = gls_sing[0, 0]

    # Rank-deficient observable matrix: obs 2 is exact linear combo of obs 0 and 1
    obs_w = np.array(
        [
            [0.6, 0.3, 0.1, 0.0],
            [0.1, 0.4, 0.5, 0.0],
            [0.7, 0.7, 0.6, 0.0],
        ],
        dtype=np.float64,
    )
    w_cmb = np.array([0.2, 0.3, 0.4, 0.1], dtype=np.float64)
    # Realizable target cross-spectrum t = A C w_cmb
    t_cross = np.einsum("ks,srl,r->kl", obs_w, gls_sing, w_cmb)
    c_in = np.einsum("s,srl,r->l", w_cmb, gls_sing, w_cmb) * 2.0

    c_ad, h_proj = condition.min_norm_cross_cov(
        jnp.asarray(gls_sing),
        jnp.asarray(obs_w),
        jnp.asarray(t_cross),
        eigenvalue_rtol=1e-12,
        return_projection=True,
    )
    assert np.all(np.isfinite(np.asarray(c_ad)))
    assert np.all(np.isfinite(np.asarray(h_proj)))
    # Check observable cross reconstruction A C_ad = t_cross
    reconstructed = np.einsum("ks,sl->kl", obs_w, np.asarray(c_ad))
    np.testing.assert_allclose(reconstructed[:, 2:], t_cross[:, 2:], rtol=1e-11, atol=1e-15)

    ops = condition.condition_hr_operators(
        jnp.asarray(gls_sing),
        cross_cov=c_ad,
        obs_cov=jnp.asarray(c_in),
        projection=h_proj,
        f_cond_cap=0.98,
        return_cond_cov=False,
    )
    assert ops.cond_cov is None
    assert np.all(np.isfinite(np.asarray(ops.gain)))
    assert np.all(np.asarray(ops.f_cond) <= 0.98 + 1e-12)

    # On full-rank gls, passing explicit projection matches C_l^{-1} path to machine precision
    t_full = np.einsum("ks,srl,r->kl", obs_w[:2], gls_np, w_cmb)
    c_ad_f, h_f = condition.min_norm_cross_cov(
        jnp.asarray(gls_np),
        jnp.asarray(obs_w[:2]),
        jnp.asarray(t_full),
        eigenvalue_rtol=1e-12,
        return_projection=True,
    )
    ops_with_h = condition.condition_hr_operators(
        jnp.asarray(gls_np), cross_cov=c_ad_f, obs_cov=jnp.asarray(c_in), projection=h_f, f_cond_cap=0.98
    )
    ops_inv = condition.condition_hr_operators(
        jnp.asarray(gls_np), cross_cov=c_ad_f, obs_cov=jnp.asarray(c_in), f_cond_cap=0.98
    )
    np.testing.assert_allclose(np.asarray(ops_with_h.gain), np.asarray(ops_inv.gain), rtol=1e-11, atol=1e-14)
    np.testing.assert_allclose(np.asarray(ops_with_h.projection), np.asarray(ops_inv.projection), rtol=1e-11, atol=1e-14)
    np.testing.assert_allclose(np.asarray(ops_with_h.f_cond), np.asarray(ops_inv.f_cond), rtol=1e-11, atol=1e-14)

    # Verify condition_hr works with explicit projection (and new scan path)
    rng = np.random.default_rng(123)
    n_real = (lmax + 1) ** 2
    z = jnp.asarray(rng.standard_normal((4, n_real)))
    zn = jnp.asarray(rng.standard_normal((1, n_real)))
    d_obs = sht.real_to_complex_alm(jnp.asarray(rng.standard_normal(n_real)), lmax) * jnp.sqrt(
        jnp.asarray(c_in)[sht.alm_ell_m(lmax)[0]]
    )
    a_with_h = condition.condition_hr(
        jnp.asarray(gls_np), d_obs, z, cross_cov=c_ad_f, obs_cov=jnp.asarray(c_in), projection=h_f,
        noise_latents=zn, f_cond_cap=0.98,
    )
    a_inv = condition.condition_hr(
        jnp.asarray(gls_np), d_obs, z, cross_cov=c_ad_f, obs_cov=jnp.asarray(c_in),
        noise_latents=zn, f_cond_cap=0.98,
    )
    np.testing.assert_allclose(np.asarray(a_with_h), np.asarray(a_inv), rtol=1e-11, atol=1e-14)


def test_condition_hr_masked_resid_preserves_outside_mask_variance():
    """Verify HR-masked-resid matches reference formula, limits, and preserves outside-mask variance."""
    nside, lmax, n_shells = 32, 64, 3
    npix = sht.nside2npix(nside)
    n_real = (lmax + 1) ** 2
    gls = jnp.asarray(_toy_shell_cls(n_shells, lmax, ncorr=2))
    bw = jnp.asarray([0.2, 0.35, 0.45], dtype=jnp.float64)

    # Northern cap mask (theta < 65 deg, f_sky ~ 0.29) with interior & exterior regions
    hpx_info = sht._hpx_sht_info(nside)
    theta_pix = np.repeat(hpx_info["theta"], hpx_info["nphi"].astype(np.int64))
    mask = (theta_pix < np.deg2rad(65.0)).astype(np.float64)
    in_mask = mask > 0.5
    far_out = theta_pix > np.deg2rad(100.0)
    out_mask = ~in_mask

    # Choose homogeneous white pixel noise with SNR ~ 1 at ell = 20
    cl_k = np.einsum("s,t,stl->l", np.asarray(bw), np.asarray(bw), np.asarray(gls))
    n_ell_val = float(cl_k[20])
    omega_pix = 4.0 * np.pi / npix
    sigma_pix = float(np.sqrt(n_ell_val / omega_pix))
    n_ell = np.full(lmax + 1, n_ell_val, dtype=np.float64)
    n_ell[:2] = 0.0

    rng = np.random.default_rng(2026)
    z_true = jnp.asarray(rng.standard_normal((n_shells, n_real)))
    a_true = lognormal.correlate_latents(gls, z_true, lmax=lmax, ncorr=2)
    k_true_map = sht.alm2map(jnp.einsum("s,sp->p", bw, a_true), nside, lmax=lmax, spin=0)
    obs_full = k_true_map + jnp.asarray(sigma_pix * rng.standard_normal(npix))
    obs_masked = obs_full * jnp.asarray(mask)

    # (1) Exact value-for-value match against reference inline HR-masked-resid formula
    z_one = jnp.asarray(rng.standard_normal((n_shells, n_real)))
    pn_one = jnp.asarray(rng.standard_normal(npix))
    a_helper = condition.condition_hr_masked_resid(
        gls,
        obs_masked,
        jnp.asarray(mask),
        z_one,
        obs_weights=bw,
        noise_cov=jnp.asarray(n_ell),
        pix_noise_std=pn_one,
        sigma_pix=sigma_pix,
        lmin=2,
        ncorr=2,
    )
    ops_ref = condition.condition_hr_operators(gls, obs_weights=bw, noise_cov=jnp.asarray(n_ell), lmin=2, ncorr=2)
    ell_j = jnp.asarray(sht.alm_ell_m(lmax)[0])
    a_sim_ref = lognormal.correlate_latents(gls, z_one, lmax=lmax, ncorr=2)
    k_sim_map = sht.alm2map(jnp.einsum("s,sp->p", bw, a_sim_ref), nside, lmax=lmax, spin=0)
    resid_alm = sht.map2alm(jnp.asarray(mask) * (obs_masked - k_sim_map - sigma_pix * pn_one), lmax, spin=0, niter=3)
    a_ref = a_sim_ref + ops_ref.gain[:, 0, ell_j] * resid_alm[None, :]
    np.testing.assert_allclose(np.asarray(a_helper), np.asarray(a_ref), rtol=1e-14, atol=1e-16)

    # Auto-derived homogeneous white noise_cov matches explicit n_ell (for lmin=2)
    a_auto = condition.condition_hr_masked_resid(
        gls,
        obs_masked,
        jnp.asarray(mask),
        z_one,
        obs_weights=bw,
        pix_noise_std=pn_one,
        sigma_pix=sigma_pix,
        lmin=2,
        ncorr=2,
    )
    np.testing.assert_allclose(np.asarray(a_auto), np.asarray(a_helper), rtol=1e-14, atol=1e-16)

    # (2) Empty mask returns bit-identical unconstrained draw
    a_empty = condition.condition_hr_masked_resid(
        gls,
        obs_masked,
        jnp.zeros(npix, dtype=jnp.float64),
        z_one,
        obs_weights=bw,
        pix_noise_std=pn_one,
        sigma_pix=sigma_pix,
        lmin=2,
        ncorr=2,
    )
    np.testing.assert_array_equal(np.asarray(a_empty), np.asarray(a_sim_ref))

    # (3) Full-sky mask with harmonic noise_latents matches condition_hr to SHT quadrature accuracy
    nh_one = jnp.asarray(rng.standard_normal(n_real))
    obs_band = sht.alm2map(sht.map2alm(obs_full, lmax, spin=0, niter=3), nside, lmax=lmax, spin=0)
    obs_band_alm = sht.map2alm(obs_band, lmax, spin=0, niter=3)
    a_full_resid = condition.condition_hr_masked_resid(
        gls,
        obs_band,
        jnp.ones(npix, dtype=jnp.float64),
        z_one,
        obs_weights=bw,
        noise_cov=jnp.asarray(n_ell),
        noise_latents=nh_one,
        lmin=2,
        ncorr=2,
    )
    a_full_hr = condition.condition_hr(
        gls,
        obs_band_alm,
        z_one,
        obs_weights=bw,
        noise_cov=jnp.asarray(n_ell),
        noise_latents=nh_one,
        lmin=2,
        ncorr=2,
    )
    rel_full = float(jnp.linalg.norm(a_full_resid - a_full_hr) / jnp.linalg.norm(a_full_hr))
    assert rel_full < 1e-4, f"Full-sky HR-masked-resid vs HR mismatch: {rel_full}"

    # (4) Ensemble variance preservation outside the mask vs naive HR-masked
    obs_masked_alm = sht.map2alm(obs_masked, lmax, spin=0, niter=3)
    mask_j = jnp.asarray(mask)

    @jax.jit
    def draw_uncond(z):
        a = lognormal.correlate_latents(gls, z, lmax=lmax, ncorr=2)
        return sht.alm2map(jnp.einsum("s,sp->p", bw, a), nside, lmax=lmax, spin=0)

    @jax.jit
    def draw_hr_naive(z, nh):
        a = condition.condition_hr(
            gls, obs_masked_alm, z, obs_weights=bw, noise_cov=jnp.asarray(n_ell),
            noise_latents=nh, lmin=2, ncorr=2,
        )
        return sht.alm2map(jnp.einsum("s,sp->p", bw, a), nside, lmax=lmax, spin=0)

    @jax.jit
    def draw_hr_resid(z, pn):
        a = condition.condition_hr_masked_resid(
            gls, obs_masked, mask_j, z, obs_weights=bw,
            pix_noise_std=pn, sigma_pix=sigma_pix, lmin=2, ncorr=2,
        )
        return sht.alm2map(jnp.einsum("s,sp->p", bw, a), nside, lmax=lmax, spin=0)

    n_ens = 80
    k_unc = np.empty((n_ens, npix))
    k_naive = np.empty((n_ens, npix))
    k_resid = np.empty((n_ens, npix))
    for i in range(n_ens):
        zi = jnp.asarray(rng.standard_normal((n_shells, n_real)))
        nhi = jnp.asarray(rng.standard_normal(n_real))
        pni = jnp.asarray(rng.standard_normal(npix))
        k_unc[i] = np.asarray(draw_uncond(zi))
        k_naive[i] = np.asarray(draw_hr_naive(zi, nhi))
        k_resid[i] = np.asarray(draw_hr_resid(zi, pni))

    # Unconditional second moment E[kappa^2] outside mask: naive HR pulls to zero, HR-masked-resid preserves 1.00
    var_unc_out = float(np.mean(k_unc[:, out_mask] ** 2))
    var_naive_out = float(np.mean(k_naive[:, out_mask] ** 2))
    var_resid_out = float(np.mean(k_resid[:, out_mask] ** 2))
    var_unc_far = float(np.mean(k_unc[:, far_out] ** 2))
    var_resid_far = float(np.mean(k_resid[:, far_out] ** 2))

    assert var_naive_out / var_unc_out < 0.85, (
        f"Expected naive HR-masked to lose outside-mask variance, got {var_naive_out / var_unc_out:.4f}"
    )
    assert 0.96 < var_resid_out / var_unc_out < 1.04, (
        f"HR-masked-resid outside-mask variance ratio out of bounds: {var_resid_out / var_unc_out:.4f}"
    )
    assert 0.98 < var_resid_far / var_unc_far < 1.02, (
        f"HR-masked-resid far-outside-mask variance ratio out of bounds: {var_resid_far / var_unc_far:.4f}"
    )

    # Inside the mask, HR-masked-resid tracks truth much better than unconstrained draws
    # (especially on SNR >= 1 scales ell <= 20) and matches oracle full-sky HR closely
    k_true_np = np.asarray(k_true_map)
    rms_unc_in = float(np.sqrt(np.mean((k_unc[:, in_mask] - k_true_np[in_mask]) ** 2)))
    rms_resid_in = float(np.sqrt(np.mean((k_resid[:, in_mask] - k_true_np[in_mask]) ** 2)))
    assert rms_resid_in < 0.82 * rms_unc_in, (
        f"Expected HR-masked-resid to condition inside mask, got {rms_resid_in:.5f} vs {rms_unc_in:.5f}"
    )
    # Low-pass (ell <= 20, SNR >= 1) RMS inside the mask drops substantially
    lp_filt = jnp.asarray((np.arange(lmax + 1) <= 20).astype(np.float64))
    lp_true = np.asarray(
        sht.alm2map(sht.almxfl(sht.map2alm(k_true_map, lmax, niter=3), lp_filt, lmax=lmax), nside, lmax=lmax)
    )
    lp_unc = np.array(
        [
            np.asarray(
                sht.alm2map(
                    sht.almxfl(sht.map2alm(jnp.asarray(m), lmax, niter=3), lp_filt, lmax=lmax),
                    nside,
                    lmax=lmax,
                )
            )
            for m in k_unc[:20]
        ]
    )
    lp_resid = np.array(
        [
            np.asarray(
                sht.alm2map(
                    sht.almxfl(sht.map2alm(jnp.asarray(m), lmax, niter=3), lp_filt, lmax=lmax),
                    nside,
                    lmax=lmax,
                )
            )
            for m in k_resid[:20]
        ]
    )
    lp_rms_unc_in = float(np.sqrt(np.mean((lp_unc[:, in_mask] - lp_true[in_mask]) ** 2)))
    lp_rms_resid_in = float(np.sqrt(np.mean((lp_resid[:, in_mask] - lp_true[in_mask]) ** 2)))
    assert lp_rms_resid_in < 0.72 * lp_rms_unc_in, (
        f"Expected strong low-pass conditioning inside mask, got {lp_rms_resid_in:.5f} vs {lp_rms_unc_in:.5f}"
    )

    # (5) External-field mode (cross_cov, obs_cov, projection, f_cond_cap) runs cleanly and preserves cap
    obs_w2 = jnp.asarray([[0.5, 0.35, 0.15], [0.1, 0.3, 0.6]], dtype=jnp.float64)
    t_cross = jnp.einsum("ks,srl,r->kl", obs_w2, gls, bw)
    c_in = jnp.einsum("s,srl,r->l", bw, gls, bw) * 1.6
    c_ad, h_proj = condition.min_norm_cross_cov(
        gls, obs_w2, t_cross, ncorr=2, eigenvalue_rtol=1e-12, return_projection=True
    )
    a_ext = condition.condition_hr_masked_resid(
        gls,
        obs_masked,
        mask_j,
        z_one,
        cross_cov=c_ad,
        obs_cov=c_in,
        projection=h_proj,
        noise_latents=nh_one,
        f_cond_cap=0.98,
        lmin=2,
        ncorr=2,
    )
    assert a_ext.shape == (n_shells, sht.nalm(lmax))
    assert np.all(np.isfinite(np.asarray(a_ext)))
    print(
        f"\n[HR-masked-resid] var_out/unc={var_resid_out/var_unc_out:.4f} "
        f"(far_out={var_resid_far/var_unc_far:.4f}, naive={var_naive_out/var_unc_out:.4f}), "
        f"rms_in/unc={rms_resid_in/rms_unc_in:.4f}, lp_rms_in/unc={lp_rms_resid_in/lp_rms_unc_in:.4f}, "
        f"fullsky_rel_err={rel_full:.2e}"
    )


def test_solve_map_latents_lognormal_warnings():
    """Verify solve_map_latents warns for LN-MAP and uncorrected LN-RTO, and stays silent for Gaussian RTO."""
    nside, lmax, n_shells = 8, 8, 2
    npix = sht.nside2npix(nside)
    n_real = (lmax + 1) ** 2
    gls = jnp.asarray(_toy_shell_cls(n_shells, lmax))
    variances = lognormal.cl2var(jnp.diagonal(gls, axis1=0, axis2=1).T)
    born_w = jnp.asarray([0.4, 0.6], dtype=jnp.float64)
    inv_var = jnp.ones(npix, dtype=jnp.float64) * 100.0
    data = jnp.zeros(npix, dtype=jnp.float64)

    with pytest.warns(UserWarning, match="LN-MAP"):
        condition.solve_map_latents(
            data, inv_var, gls, variances, born_w, nside, lmax=lmax, model="lognormal", maxiter=2
        )

    with pytest.warns(UserWarning, match="LN-RTO"):
        condition.solve_map_latents(
            data,
            inv_var,
            gls,
            variances,
            born_w,
            nside,
            prior_mean=jnp.zeros((n_shells, n_real)),
            pix_noise_std=jnp.zeros(npix),
            lmax=lmax,
            model="lognormal",
            maxiter=2,
        )

    import warnings

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        condition.solve_map_latents(
            data,
            inv_var,
            gls,
            variances,
            born_w,
            nside,
            prior_mean=jnp.zeros((n_shells, n_real)),
            pix_noise_std=jnp.zeros(npix),
            lmax=lmax,
            model="gaussian",
            maxiter=2,
        )
    assert not [w for w in caught if issubclass(w.category, UserWarning)]
