"""Tests for narcissus.fullshape.joint (3D full-shape x 2D lensing bridge)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from narcissus.cosmology import spectra, theory
from narcissus.cosmology.theory import Cosmology, comoving_distance, linear_matter_power, nonlinear_matter_power
from narcissus.fullshape import joint


def _fiducial_cosmo() -> Cosmology:
    return Cosmology(
        omega_m=0.315,
        omega_b=0.049,
        h=0.674,
        n_s=0.965,
        sigma_8=0.811,
        A_s=None,
        w0=-1.0,
        m_nu=0.06,
    )


def _gaussian_nz(z: np.ndarray, mean: float, sigma: float) -> np.ndarray:
    nz = np.exp(-0.5 * ((z - mean) / sigma) ** 2)
    return nz / np.trapezoid(nz, z)


def test_growth_rate_and_fsigma8_differentiable():
    cosmo = _fiducial_cosmo()
    z = 0.51
    f_val = float(joint.growth_rate(cosmo, z))
    # Standard LCDM approximation Omega_m(z)^0.55
    om_z = cosmo.omega_m * (1.0 + z) ** 3 / (cosmo.omega_m * (1.0 + z) ** 3 + (1.0 - cosmo.omega_m))
    f_approx = om_z**0.55
    assert abs(f_val - f_approx) / f_approx < 0.015

    fs8 = float(joint.fsigma8(cosmo, z))
    assert 0.40 < fs8 < 0.55

    # Exact JAX gradient wrt omega_m
    def _fs8_of_om(om):
        c = Cosmology(omega_m=om, omega_b=0.049, h=0.674, n_s=0.965, sigma_8=0.811, A_s=None)
        return joint.fsigma8(c, z)

    grad_om = float(jax.grad(_fs8_of_om)(0.315))
    assert np.isfinite(grad_om) and grad_om > 0.0


def test_kaiser_limit_exact():
    """In the linear-bias, zero-FoG, zero-counterterm, zero-photoz limit, P_ell matches Kaiser."""
    cosmo = _fiducial_cosmo()
    b1 = 1.9
    params = joint.JointParams(
        cosmo=cosmo,
        bias=joint.GalaxyBiasParams(b1=b1, b2=0.0, bs2=0.0, b3nl=0.0, c0=0.0, c2=0.0, c4=0.0, sigma_v=0.0, p_shot=0.0),
        photoz=joint.PhotoZSmearingParams(sigma_z0=0.0, f_out=0.0),
    )
    k = jnp.geomspace(0.01, 0.25, 20)
    z_eff = 0.51
    p_ells = joint.pk_multipoles_3d(params, k, z_eff, nonlinear_bias=False)

    f = float(joint.growth_rate(cosmo, z_eff))
    pk_mm = np.asarray(nonlinear_matter_power(cosmo, k, z_eff, nonlinear=True, matter_type="cb"))

    kaiser_0 = (b1**2 + (2.0 / 3.0) * b1 * f + (1.0 / 5.0) * f**2) * pk_mm
    kaiser_2 = ((4.0 / 3.0) * b1 * f + (4.0 / 7.0) * f**2) * pk_mm
    kaiser_4 = ((8.0 / 35.0) * f**2) * pk_mm

    np.testing.assert_allclose(np.asarray(p_ells[0]), kaiser_0, rtol=3e-4)
    np.testing.assert_allclose(np.asarray(p_ells[2]), kaiser_2, rtol=3e-4)
    np.testing.assert_allclose(np.asarray(p_ells[4]), kaiser_4, rtol=3e-4)


def test_ap_scaling_identity_and_isotropic():
    cosmo = _fiducial_cosmo()
    z_eff = 0.51
    a_par, a_perp = joint.ap_scaling_factors(cosmo, cosmo, z_eff)
    assert np.isclose(float(a_par), 1.0, atol=1e-12)
    assert np.isclose(float(a_perp), 1.0, atol=1e-12)

    k = jnp.geomspace(0.02, 0.2, 12)
    base = joint.JointParams(cosmo=cosmo, bias=joint.GalaxyBiasParams(b1=2.0, sigma_v=3.0))
    scaled = joint.JointParams(
        cosmo=cosmo,
        bias=joint.GalaxyBiasParams(b1=2.0, sigma_v=3.0),
        alpha_par=1.02,
        alpha_perp=1.02,
    )
    p_base = joint.pk_multipoles_3d(base, k / 1.02, z_eff, nonlinear_bias=False)
    p_scaled = joint.pk_multipoles_3d(scaled, k, z_eff, nonlinear_bias=False)
    # Isotropic AP dilation: P_ell^{obs}(k) = P_ell^{true}(k / alpha) / alpha^3
    np.testing.assert_allclose(np.asarray(p_scaled[0]), np.asarray(p_base[0]) / (1.02**3), rtol=1e-3)


def test_photoz_smearing_sigma_nmad_0p01_and_kernels():
    """Verify sigma_NMAD = 0.01 radial damping on 3D P_ell while 2D DeltaSigma is invariant."""
    cosmo = _fiducial_cosmo()
    z_eff = 0.70
    k = jnp.geomspace(0.01, 0.25, 24)
    R = np.geomspace(1.0, 40.0, 12)

    p_spec = joint.JointParams(
        cosmo=cosmo,
        bias=joint.GalaxyBiasParams.coevolution(b1=1.8, b2=0.3, sigma_v=3.0),
        photoz=joint.PhotoZSmearingParams(sigma_z0=0.0, f_out=0.0),
    )
    p_pz = joint.JointParams(
        cosmo=cosmo,
        bias=joint.GalaxyBiasParams.coevolution(b1=1.8, b2=0.3, sigma_v=3.0),
        photoz=joint.PhotoZSmearingParams(sigma_z0=0.01, f_out=0.02, kernel="gaussian"),
    )

    pk_spec = joint.pk_multipoles_3d(p_spec, k, z_eff)
    pk_pz = joint.pk_multipoles_3d(p_pz, k, z_eff)

    # Strong radial damping at k = 0.15 Mpc^-1 (where k * sigma_chi >> 1)
    assert float(pk_pz[0][-1]) < 0.5 * float(pk_spec[0][-1])
    # Surviving transverse (mu=0) modes drive quadrupole P_2 negative at high k
    assert float(pk_pz[2][-1]) < 0.0

    # 2D galaxy-galaxy lensing DeltaSigma(R) is transverse (k_par = 0), invariant to sigma_z0
    ds_spec = np.asarray(joint.delta_sigma(p_spec, R, z_eff))
    ds_pz = np.asarray(joint.delta_sigma(p_pz, R, z_eff))
    np.testing.assert_allclose(ds_spec, ds_pz, rtol=1e-12)

    # All three kernels differentiate cleanly wrt sigma_z0 and f_out
    for kernel in ("gaussian", "lorentzian", "double_gaussian"):
        def _p0_sum(sz, fo):
            par = joint.JointParams(
                cosmo=cosmo,
                bias=joint.GalaxyBiasParams(b1=1.8, sigma_v=3.0),
                photoz=joint.PhotoZSmearingParams(sigma_z0=sz, f_out=fo, f_tail=0.1, tail_scale=3.0, kernel=kernel),
            )
            return jnp.sum(joint.pk_multipoles_3d(par, k, z_eff, nonlinear_bias=False)[0])

        g_sz, g_fo = jax.grad(_p0_sum, argnums=(0, 1))(0.01, 0.02)
        assert np.isfinite(float(g_sz)) and float(g_sz) < 0.0
        assert np.isfinite(float(g_fo)) and float(g_fo) < 0.0


def _sigma3_sq_quadrature(k: np.ndarray, q: np.ndarray, pq: np.ndarray) -> np.ndarray:
    """McDonald & Roy (2009) Eqs. 17 and 22 by direct quadrature in (ln q, mu):
    sigma_3^2(k) = (105/16) int d^3q/(2pi)^3 P(q) [D_2(-q, k) S_2(q, k - q) + 8/63]."""
    mu, w_mu = np.polynomial.legendre.leggauss(512)
    out = []
    for kk in k:
        r = q[:, None] / kk
        s2 = (mu - r) ** 2 / (1.0 + r * r - 2.0 * r * mu) - 1.0 / 3.0
        d2 = (2.0 / 7.0) * (mu * mu - 1.0)
        ang = (d2 * s2 + 8.0 / 63.0) @ w_mu
        out.append((105.0 / 16.0) * np.trapezoid(q**3 * pq * ang / (4.0 * np.pi**2), np.log(q)))
    return np.asarray(out)


def test_b3nl_term_is_mcdonald_roy_sigma3():
    """`b3nl` multiplies 2 b1 sigma_3^2 P_L in P_gg and sigma_3^2 P_L in P_gm (Saito+2014 Eqs. A22, 12)."""
    cosmo = _fiducial_cosmo()
    z = 0.5
    k = jnp.asarray([1e-4, 0.02, 0.1, 0.3])
    q = np.geomspace(1e-6, 1e2, 8001) * (1.0 + 1e-9)  # keep q != k
    pq = np.asarray(linear_matter_power(cosmo, jnp.asarray(q), z, matter_type="cb"))
    sig3_ref = _sigma3_sq_quadrature(np.asarray(k), q, pq)

    b1, b3nl = 2.0, 0.1
    base, with_b3nl = (joint.JointParams(cosmo=cosmo, bias=joint.GalaxyBiasParams(b1=b1, b3nl=b)) for b in (0.0, b3nl))
    d_gg = joint.galaxy_auto_power_3d(with_b3nl, k, z) - joint.galaxy_auto_power_3d(base, k, z)
    d_gm = joint.galaxy_matter_power_3d(with_b3nl, k, z, matter_type="cb") - joint.galaxy_matter_power_3d(
        base, k, z, matter_type="cb"
    )
    sig3_plin = sig3_ref * np.asarray(linear_matter_power(cosmo, k, z, matter_type="cb"))
    np.testing.assert_allclose(np.asarray(d_gg), 2.0 * b1 * b3nl * sig3_plin, rtol=1e-3)
    np.testing.assert_allclose(np.asarray(d_gm), b3nl * sig3_plin, rtol=1e-3)


def test_xi_multipoles_bao_peak_and_grad():
    cosmo = _fiducial_cosmo()
    params = joint.JointParams(
        cosmo=cosmo,
        bias=joint.GalaxyBiasParams(b1=2.0, sigma_v=3.0),
    )
    k = jnp.geomspace(1e-3, 1.5, 256)
    s = jnp.linspace(40.0, 200.0, 33)
    pk = joint.pk_multipoles_3d(params, k, 0.51, nonlinear_bias=False)
    xi = joint.xi_multipoles_from_pk(k, pk, s, k_damp=0.8)

    s_np = np.asarray(s)
    s2_xi0 = (s_np**2) * np.asarray(xi[0])
    # BAO bump in Mpc is around r_d ~ 147 Mpc (s in [130, 170] Mpc)
    bao_window = (s_np >= 120.0) & (s_np <= 180.0)
    s_peak = s_np[bao_window][np.argmax(s2_xi0[bao_window])]
    assert 130.0 <= s_peak <= 165.0
    # Quadrupole xi_2 is negative on linear scales
    assert float(xi[2][5]) < 0.0


def test_delta_sigma_gamma_t_and_3x2pt_shared_params():
    cosmo = _fiducial_cosmo()
    z_grid = jnp.linspace(0.05, 1.5, 80)
    nz_lens = jnp.asarray(_gaussian_nz(np.asarray(z_grid), 0.50, 0.05))
    nz_src = jnp.asarray(_gaussian_nz(np.asarray(z_grid), 0.90, 0.15))

    R = np.geomspace(1.0, 40.0, 12)
    params = joint.JointParams(
        cosmo=cosmo,
        bias=joint.GalaxyBiasParams.coevolution(b1=2.0, b2=0.4, sigma_v=3.5),
        ia=joint.IntrinsicAlignmentParams(A_IA=0.5, eta_IA=0.0),
    )

    ds = np.asarray(joint.delta_sigma(params, R, 0.50))
    assert np.all(ds > 0.0)
    # Typical LRG DeltaSigma(R=5 Mpc) is O(1 - 15) Msun / pc^2
    assert 0.5 < ds[np.argmin(np.abs(R - 5.0))] < 30.0

    # 3x2pt positivity, Cauchy-Schwarz, and exact JAX Jacobian wrt shared params
    ell = jnp.geomspace(30.0, 1000.0, 15)
    cls = joint.cl_3x2pt(params, ell, z_grid, nz_lens, nz_src, include_ia=True, nonlinear_bias=True)
    c_gg, c_gk, c_kk = np.asarray(cls["gg"]), np.asarray(cls["gk"]), np.asarray(cls["kk"])
    assert np.all(c_gg > 0.0)
    assert np.all(c_kk > 0.0)
    assert np.all(np.abs(c_gk) <= np.sqrt(c_gg * c_kk) + 1e-15)

    def _vec(theta):
        om, s8, b1, b2, bs2, a_ia = theta
        p = joint.JointParams(
            cosmo=Cosmology(omega_m=om, omega_b=0.049, h=0.674, n_s=0.965, sigma_8=s8, A_s=None),
            bias=joint.GalaxyBiasParams(b1=b1, b2=b2, bs2=bs2, sigma_v=3.5),
            ia=joint.IntrinsicAlignmentParams(A_IA=a_ia),
        )
        c = joint.cl_3x2pt(p, ell, z_grid, nz_lens, nz_src)
        return jnp.concatenate([c["gg"], c["gk"], c["kk"]])

    jac = np.asarray(jax.jacfwd(_vec)(jnp.array([0.315, 0.811, 2.0, 0.4, -0.57, 0.5])))
    assert np.all(np.isfinite(jac))
    assert np.all(np.linalg.norm(jac, axis=0) > 0.0)


@pytest.mark.parametrize("sigma_z0,f_out", [(0.0, 0.0), (0.01, 0.02)])
def test_joint_covariance_spd_and_degeneracy_breaking(sigma_z0: float, f_out: float):
    """Joint 3D P_ell + 2D DeltaSigma breaks (b1, sigma_8, Omega_m) degeneracies for both spec-z and sigma_NMAD=0.01."""
    cosmo = _fiducial_cosmo()
    z_eff = 0.55
    k_bins = np.linspace(0.02, 0.20, 15)
    dk = float(k_bins[1] - k_bins[0])
    R_bins = np.geomspace(1.5, 40.0, 10)
    z_src = np.linspace(0.1, 1.8, 80)
    nz_src = _gaussian_nz(z_src, 0.95, 0.20)

    fid_params = joint.JointParams(
        cosmo=cosmo,
        bias=joint.GalaxyBiasParams.coevolution(b1=2.0, b2=0.3, sigma_v=3.5),
        photoz=joint.PhotoZSmearingParams(sigma_z0=sigma_z0, f_out=f_out),
    )

    v_3d = 3.0e9  # Mpc^3
    area_deg2 = 3000.0
    l_par = 600.0
    chi_l = float(comoving_distance(cosmo, z_eff))
    v_ov = min(v_3d, area_deg2 * (np.pi / 180.0) ** 2 * chi_l**2 * l_par)

    cov_3d = joint.cov_pk_multipoles_3d(
        fid_params, k_bins, dk, z_eff, nbar_3d=5e-4, v_eff=v_3d, ells=(0, 2)
    )
    cov_2d = joint.cov_delta_sigma(
        fid_params,
        R_bins,
        z_eff,
        z_src,
        nz_src,
        area_deg2=area_deg2,
        l_par_mpc=l_par,
        nbar_lens_3d=5e-4,
        n_src_arcmin2=10.0,
    )
    cov_cross = joint.cov_cross_pk3d_delta_sigma(
        fid_params, k_bins, dk, R_bins, z_eff, v_3d=v_3d, v_ov=v_ov, nbar_3d=5e-4, ells=(0, 2)
    )
    cov_joint = joint.assemble_joint_covariance(cov_3d, cov_2d, cov_cross)

    # Symmetry, positive-definiteness, Cauchy-Schwarz bound, and L_2(0) sign flip
    eigvals = np.linalg.eigvalsh(cov_joint)
    assert np.all(eigvals > 0.0)
    diag = np.sqrt(np.diag(cov_joint))
    corr = cov_joint / np.outer(diag, diag)
    n3 = cov_3d.shape[0]
    assert np.max(np.abs(corr[:n3, n3:])) < 0.95
    # P_0 x DeltaSigma and P_2 x DeltaSigma have opposite signs since L_0(0)=+1, L_2(0)=-1/2
    nk = k_bins.size
    assert np.allclose(cov_cross[nk : 2 * nk], -2.5 * cov_cross[:nk], rtol=1e-12)

    # Fisher degeneracy breaking on (omega_m, sigma_8, b1, sigma_v)
    theta_fid = np.array([0.315, 0.811, 2.0, 3.5])
    prior_sigma = np.array([0.1, 0.2, 1.0, 3.0])

    def _unpack(theta):
        om, s8, b1, sv = theta
        return joint.JointParams(
            cosmo=Cosmology(omega_m=om, omega_b=0.049, h=0.674, n_s=0.965, sigma_8=s8, A_s=None),
            bias=joint.GalaxyBiasParams.coevolution(b1=b1, b2=0.3, sigma_v=sv),
            photoz=joint.PhotoZSmearingParams(sigma_z0=sigma_z0, f_out=f_out),
        )

    def _m3d(theta):
        pk = joint.pk_multipoles_3d(_unpack(theta), jnp.asarray(k_bins), z_eff, fiducial_cosmo=cosmo, ells=(0, 2))
        return jnp.concatenate([pk[0], pk[2]])

    def _m2d(theta):
        return joint.delta_sigma(_unpack(theta), R_bins, z_eff)

    def _mjoint(theta):
        return jnp.concatenate([_m3d(theta), _m2d(theta)])

    f_3d, _ = joint.fisher_matrix(_m3d, theta_fid, cov_3d, prior_sigma=prior_sigma)
    f_2d, _ = joint.fisher_matrix(_m2d, theta_fid, cov_2d, prior_sigma=prior_sigma)
    f_jt, _ = joint.fisher_matrix(_mjoint, theta_fid, cov_joint, prior_sigma=prior_sigma)

    sig_3d, _ = joint.marginalized_errors(f_3d)
    sig_2d, _ = joint.marginalized_errors(f_2d)
    sig_jt, _ = joint.marginalized_errors(f_jt)

    # Joint strictly tightens sigma_8 and b1 over both individual probes
    assert sig_jt[1] < sig_3d[1] and sig_jt[1] < sig_2d[1]
    assert sig_jt[2] < sig_3d[2] and sig_jt[2] < sig_2d[2]


def test_map_recovery_noiseless():
    cosmo = _fiducial_cosmo()
    z_eff = 0.51
    k_bins = np.linspace(0.02, 0.18, 12)
    dk = float(k_bins[1] - k_bins[0])
    R_bins = np.geomspace(2.0, 35.0, 8)
    z_src = np.linspace(0.1, 1.8, 64)
    nz_src = _gaussian_nz(z_src, 0.95, 0.20)

    theta_true = np.array([0.811, 2.0, 3.5])

    def _unpack(theta):
        s8, b1, sv = theta
        return joint.JointParams(
            cosmo=Cosmology(omega_m=0.315, omega_b=0.049, h=0.674, n_s=0.965, sigma_8=s8, A_s=None),
            bias=joint.GalaxyBiasParams(b1=b1, sigma_v=sv),
        )

    def _theory(theta):
        p = _unpack(theta)
        pk = joint.pk_multipoles_3d(p, jnp.asarray(k_bins), z_eff, ells=(0, 2), nonlinear_bias=False)
        ds = joint.delta_sigma(p, R_bins, z_eff, nonlinear_bias=False)
        return jnp.concatenate([pk[0], pk[2], ds])

    data = np.asarray(_theory(jnp.asarray(theta_true)))
    fid_p = _unpack(jnp.asarray(theta_true))
    cov_3d = joint.cov_pk_multipoles_3d(fid_p, k_bins, dk, z_eff, nbar_3d=5e-4, v_eff=2e9, ells=(0, 2), nonlinear_bias=False)
    cov_2d = joint.cov_delta_sigma(fid_p, R_bins, z_eff, z_src, nz_src, area_deg2=2000.0, l_par_mpc=500.0, nbar_lens_3d=5e-4, n_src_arcmin2=10.0, nonlinear_bias=False)
    cov = joint.assemble_joint_covariance(cov_3d, cov_2d)

    spec = joint.ParameterSpec(
        names=("sigma_8", "b1", "sigma_v"),
        fiducial=theta_true,
        unpack_fn=_unpack,
        bounds=((0.5, 1.2), (0.5, 4.0), (0.0, 15.0)),
    )
    res = joint.fit_map_lbfgs(_theory, data, cov, spec, theta_init=np.array([0.75, 2.2, 4.5]))
    assert res["success"]
    assert res["chi2"] < 1e-6
    np.testing.assert_allclose(res["theta"], theta_true, rtol=1e-3)


def test_joint_3x2pt_alignments_match_the_tomographic_spectra():
    """The same `A_IA` gives the shear spectra of `cosmology.spectra`, with and without alignments."""
    cosmo = _fiducial_cosmo()
    z = np.linspace(0.02, 2.0, 400)
    lens, src = _gaussian_nz(z, 0.5, 0.05), _gaussian_nz(z, 0.6, 0.15)
    ell = np.array([200, 600, 1000])
    effect = []
    for a_ia in (0.0, 3.0):
        params = joint.JointParams(cosmo=cosmo, ia=joint.IntrinsicAlignmentParams(A_IA=a_ia))
        ours = joint.cl_3x2pt(params, ell, jnp.asarray(z), jnp.asarray(lens), jnp.asarray(src))["kk"]
        ref = spectra.angular_cls(cosmo, [spectra.WeakLensing(z, src[None], a1=a_ia)], ell, theory.nonlinear_matter_power, ell_limber=-1)
        effect.append((np.asarray(ours), np.asarray(ref[0, 0])))
    (k0, r0), (k3, r3) = effect
    np.testing.assert_allclose((k3 - k0) / k0, (r3 - r0) / r0, rtol=1e-2)
