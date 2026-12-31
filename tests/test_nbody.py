"""Tests for the 2LPT and particle-mesh lightcone shells."""

from __future__ import annotations

import healpy as hp
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.integrate import quad

from narcissus.cosmology import theory
from narcissus.fields import nbody

pytestmark = [pytest.mark.decision("lightcone_engine.matter_field_model"), pytest.mark.decision("spin2_convention")]

jax.config.update("jax_enable_x64", True)

COSMO = theory.Cosmology(omega_m=0.3, omega_b=0.045, h=0.7, n_s=0.96, sigma_8=0.8, A_s=None, m_nu=0.0)


def _toy_pk():
    k = np.logspace(-4, 2, 400)
    return k, 2e4 * k / (1.0 + (k / 0.02) ** 2) ** 1.4


@pytest.mark.parametrize("nside", [4, 16, 64])
def test_healpix_interp_weights_match_healpy(nside):
    rng = np.random.default_rng(nside)
    theta = np.arccos(rng.uniform(-1, 1, 500))
    phi = rng.uniform(0, 2 * np.pi, 500)
    theta = np.concatenate([theta, [1e-4, np.pi - 1e-4, 0.5 * np.pi]])
    phi = np.concatenate([phi, [0.1, 6.2, 0.0]])
    pix, w = nbody.healpix_interp_weights(jnp.asarray(theta), jnp.asarray(phi), nside)
    hpix, hw = hp.get_interp_weights(nside, theta, phi)
    npix = 12 * nside**2
    rows = np.repeat(np.arange(len(theta)), 4)
    ours = np.zeros((len(theta), npix))
    ref = np.zeros((len(theta), npix))
    np.add.at(ours, (rows, np.asarray(pix).ravel()), np.asarray(w).ravel())
    np.add.at(ref, (rows, hpix.T.ravel()), hw.T.ravel())
    np.testing.assert_allclose(ours, ref, atol=1e-9)


def test_background_matches_theory():
    bg = nbody.background(COSMO)
    z = jnp.asarray([0.0, 0.5, 1.0, 2.0, 5.0])
    a = 1.0 / (1.0 + z)
    d1 = bg.at(bg.d1, a)
    # Exact LCDM growth: D(a) proportional to E(a) * integral_0^a da' / (a' E(a'))^3.
    e = lambda x: np.sqrt(0.3 / x**3 + 0.7)  # noqa: E731
    growth = [e(x) * quad(lambda y: (y * e(y)) ** -3, 0, x, epsabs=0, epsrel=1e-12)[0] for x in np.asarray(a)]
    np.testing.assert_allclose(d1, np.asarray(growth) / growth[0], rtol=1e-6)
    # theory's distance includes radiation (about 1e-4 at z = 5).
    chi = bg.at(bg.chi, a)
    np.testing.assert_allclose(chi, theory.comoving_distance(COSMO, z), rtol=5e-4, atol=1e-6)
    # Second-order growth: D2 ~ -3/7 Omega_m(a)^(-1/143) D1^2 (Bouchet et al. 1995).
    om_a = 0.3 * (1 + z) ** 3 / (0.3 * (1 + z) ** 3 + 0.7)
    np.testing.assert_allclose(bg.at(bg.d2, a), -3 / 7 * om_a ** (-1 / 143) * d1**2, rtol=3e-3)
    np.testing.assert_allclose(bg.a_of_chi(chi[1:]), a[1:], rtol=1e-6)


def test_lpt_two_plane_waves():
    n, box = 32, 100.0
    kf = 2 * np.pi / box
    g = np.arange(n) * box / n
    xx, yy, _ = np.meshgrid(g, g, g, indexing="ij")
    amp_a, amp_b, m = 0.3, 0.2, 2
    k = m * kf
    delta = amp_a * np.cos(k * xx) + amp_b * np.cos(k * yy)
    psi1, psi2 = nbody.lpt(jnp.asarray(delta), box)
    # psi1 = -grad(phi1) with phi1 = -delta / k^2.
    np.testing.assert_allclose(psi1[..., 0], -amp_a * np.sin(k * xx) / k, atol=1e-12)
    np.testing.assert_allclose(psi1[..., 1], -amp_b * np.sin(k * yy) / k, atol=1e-12)
    # 2LPT source = phi1_xx phi1_yy = amp_a amp_b cos(k x) cos(k y); phi2 = -source / (2 k^2).
    np.testing.assert_allclose(psi2[..., 0], amp_a * amp_b * np.sin(k * xx) * np.cos(k * yy) / (2 * k), atol=1e-12)
    np.testing.assert_allclose(psi2[..., 1], amp_a * amp_b * np.cos(k * xx) * np.sin(k * yy) / (2 * k), atol=1e-12)
    np.testing.assert_allclose(psi2[..., 2], 0.0, atol=1e-12)


def test_linear_field_power():
    n, box = 64, 500.0
    k, pk = _toy_pk()
    latents = jax.random.normal(jax.random.key(1), (n, n, n))
    delta = np.asarray(nbody.linear_field(latents, box, jnp.asarray(k), jnp.asarray(pk)))
    dk = np.fft.rfftn(delta) * (box / n) ** 3
    kf = 2 * np.pi / box
    kx = np.fft.fftfreq(n, 1 / n) * kf
    kz = np.fft.rfftfreq(n, 1 / n) * kf
    kk = np.sqrt(kx[:, None, None] ** 2 + kx[None, :, None] ** 2 + kz[None, None, :] ** 2)
    sel = (kk > 0.05) & (kk < 0.2)
    measured = np.mean(np.abs(dk[sel]) ** 2) / box**3
    expected = np.mean(np.interp(kk[sel], k, pk))
    assert abs(measured / expected - 1) < 0.03


def test_pm_reproduces_linear_growth():
    """FastPM step factors keep the large-scale displacement at D1(a) psi1 for few steps."""
    n, box = 64, 4000.0
    k, pk = _toy_pk()
    latents = jax.random.normal(jax.random.key(2), (n, n, n))
    delta = 1e-3 * nbody.linear_field(latents, box, jnp.asarray(k), jnp.asarray(pk))
    x, _ = nbody.pm_particles(COSMO, delta, box_size=box, a_final=1.0, a_init=0.1, n_steps=3, mesh_factor=2)
    psi1, _ = nbody.lpt(delta, box)
    q = np.stack(np.meshgrid(*[np.arange(n) * box / n] * 3, indexing="ij"), -1).reshape(-1, 3)
    # Compare at the fundamental mode, where the mesh window and lattice discreteness,
    # both of order (k / k_Nyquist)^2, bias the particle-mesh force by less than 1e-3.
    disp_k = np.fft.rfftn((np.asarray(x) - q).reshape(n, n, n, 3), axes=(0, 1, 2))
    psi_k = np.fft.rfftn(np.asarray(psi1), axes=(0, 1, 2))
    m = np.fft.fftfreq(n, 1 / n)
    mm = np.sqrt(m[:, None, None] ** 2 + m[None, :, None] ** 2 + np.fft.rfftfreq(n, 1 / n)[None, None, :] ** 2)
    sel = (mm > 0) & (mm < 1.1)
    rel = np.linalg.norm(disp_k[sel] - psi_k[sel]) / np.linalg.norm(psi_k[sel])
    assert rel < 3e-3


def _small_lightcone(steps):
    n, box, nside = 16, 400.0, 8
    k, pk = _toy_pk()
    latents = jax.random.normal(jax.random.key(3), (n, n, n))
    edges = np.array([100.0, 300.0, 600.0])

    def shells(latents, omega_m):
        cosmo = theory.Cosmology(omega_m=omega_m, h=0.7, sigma_8=0.8, A_s=None, m_nu=0.0)
        delta = nbody.linear_field(latents, box, jnp.asarray(k), jnp.asarray(pk))
        if steps is None:
            return nbody.lpt_shells(cosmo, delta, box_size=box, chi_edges=edges, nside=nside, n_blocks=2, margin=40.0)
        return nbody.pm_shells(cosmo, delta, box_size=box, chi_edges=edges, nside=nside, n_steps_init=steps,
                               mesh_factor=1, n_blocks=2, margin=40.0)

    return latents, shells


@pytest.mark.parametrize("steps", [None, 2])
def test_shells_mass_and_gradients(steps):
    latents, shells = _small_lightcone(steps)
    out = shells(latents, 0.3)
    assert out.shape == (2, 12 * 8**2)
    # Counts are normalised by the mean density: shell means vanish up to lattice discreteness.
    assert np.all(np.abs(np.asarray(out).mean(axis=1)) < 0.03)
    assert np.std(np.asarray(out)) > 0.05

    weights = jax.random.normal(jax.random.key(4), out.shape)
    loss = lambda lat, om: jnp.sum(weights * shells(lat, om))  # noqa: E731
    g_lat, g_om = jax.grad(loss, argnums=(0, 1))(latents, 0.3)
    direction = jax.random.normal(jax.random.key(5), latents.shape)
    # Steps of 1e-4 move particles across pixel boundaries and finite differences fail;
    # at 1e-6 they converge to the adjoint.
    eps = 1e-6
    fd = (loss(latents + eps * direction, 0.3) - loss(latents - eps * direction, 0.3)) / (2 * eps)
    np.testing.assert_allclose(jnp.vdot(g_lat, direction), fd, rtol=1e-3)
    fd_om = (loss(latents, 0.3 + eps) - loss(latents, 0.3 - eps)) / (2 * eps)
    np.testing.assert_allclose(g_om, fd_om, rtol=1e-3)


def test_pm_particles_gradient():
    """Reverse mode through the reversible integrator matches finite differences."""
    n, box = 16, 300.0
    k, pk = _toy_pk()
    latents = jax.random.normal(jax.random.key(6), (n, n, n))
    weights = jax.random.normal(jax.random.key(7), (n**3, 3))

    def loss(lat, om):
        cosmo = theory.Cosmology(omega_m=om, h=0.7, sigma_8=0.8, A_s=None, m_nu=0.0)
        delta = nbody.linear_field(lat, box, jnp.asarray(k), jnp.asarray(pk))
        x, p = nbody.pm_particles(cosmo, delta, box_size=box, n_steps=5, mesh_factor=1)
        return jnp.sum(weights * x) + 1e-3 * jnp.sum(weights * p)

    g_lat, g_om = jax.grad(loss, argnums=(0, 1))(latents, 0.3)
    direction = jax.random.normal(jax.random.key(8), latents.shape)
    eps = 1e-6
    fd = (loss(latents + eps * direction, 0.3) - loss(latents - eps * direction, 0.3)) / (2 * eps)
    np.testing.assert_allclose(jnp.vdot(g_lat, direction), fd, rtol=1e-4)
    fd_om = (loss(latents, 0.3 + eps) - loss(latents, 0.3 - eps)) / (2 * eps)
    np.testing.assert_allclose(g_om, fd_om, rtol=1e-4)


def test_pm_force_adjoint():
    """The hand-written force adjoint agrees with finite differences of the force."""
    n_mesh, box = 16, 100.0
    x = jax.random.uniform(jax.random.key(9), (500, 3), maxval=box)
    w = jax.random.normal(jax.random.key(10), (500, 3))
    loss = lambda x: jnp.sum(w * nbody._pm_force(x, n_mesh, box))  # noqa: E731
    g = jax.grad(loss)(x)
    d = jax.random.normal(jax.random.key(11), x.shape)
    eps = 1e-6
    fd = (loss(x + eps * d) - loss(x - eps * d)) / (2 * eps)
    np.testing.assert_allclose(jnp.vdot(g, d), fd, rtol=1e-6)


def test_lagrangian_fields_plane_waves():
    """Every column for one and for two crossed plane waves, against the analytic values."""
    n, box = 16, 100.0
    k = 2 * 2 * np.pi / box
    g = np.arange(n) * box / n
    x, y, _ = np.meshgrid(g, g, g, indexing="ij")
    delta = 0.1 * np.cos(k * x)
    f = np.asarray(nbody.lagrangian_fields(jnp.asarray(delta), box))
    assert f.shape[-1] == 19
    np.testing.assert_allclose(f[..., 0], delta, atol=1e-12)
    np.testing.assert_allclose(f[..., 1], delta**2 - (delta**2).mean(), atol=1e-12)
    s2 = (4 / 9 + 1 / 9 + 1 / 9) * delta**2
    np.testing.assert_allclose(f[..., 2], s2 - s2.mean(), atol=1e-12)
    np.testing.assert_allclose(f[..., 3], -k**2 * delta, atol=1e-12)
    s = np.stack([2 / 3 * delta, -1 / 3 * delta, 0 * delta, 0 * delta, 0 * delta], axis=-1)
    np.testing.assert_allclose(f[..., 4:9], s, atol=1e-12)
    np.testing.assert_allclose(f[..., 9:14], 0.0, atol=1e-12)  # G_2 vanishes for one plane wave
    np.testing.assert_allclose(f[..., 14:19], -k**2 * s, atol=1e-12)
    # G_2 = -2 a b for a = A cos kx, b = B cos ky, so t_xx = t_yy = -(2/21) a b and t_xy = (2/7) A B sin kx sin ky
    A, B = 0.1, 0.05
    delta = A * np.cos(k * x) + B * np.cos(k * y)
    t = np.asarray(nbody.lagrangian_fields(jnp.asarray(delta), box, ("t",)))
    cc, ss = A * B * np.cos(k * x) * np.cos(k * y), A * B * np.sin(k * x) * np.sin(k * y)
    np.testing.assert_allclose(t, np.stack([-2 / 21 * cc, -2 / 21 * cc, 2 / 7 * ss, 0 * cc, 0 * cc], axis=-1), atol=1e-12)
    assert nbody.lagrangian_fields(jnp.asarray(delta), box, ("1", "delta_s")).shape[-1] == 6
    assert nbody.lagrangian_fields(jnp.asarray(delta), box, ("1",)).shape == (n, n, n, 0)


def test_operator_channels_growth_and_projection():
    """Each channel is its operator times D1(a)^order at the crossing; tensors project as the shear of their density."""
    bg = nbody.background(COSMO)
    ops = nbody.SCALAR_OPERATORS + nbody.SPIN2_OPERATORS
    rng = np.random.default_rng(1)
    lag = jnp.asarray(rng.normal(size=(5, 19)))
    a = jnp.asarray([0.3, 0.5, 0.7, 0.9, 1.0])
    # On the z, x and y axes, then two generic directions.
    r = jnp.asarray([[0.0, 0.0, 500.0], [500.0, 0.0, 0.0], [0.0, 500.0, 0.0], [300.0, -200.0, 350.0], [-120.0, -410.0, -250.0]])
    w = np.asarray(nbody._operator_channels(ops, lambda p: p)(lag, bg, r, a))
    d = np.asarray(bg.at(bg.d1, a))
    lag, r = np.asarray(lag), np.asarray(r)
    np.testing.assert_allclose(w[:, 0], 1.0)
    for j, (col, order) in enumerate([(0, 1), (1, 2), (2, 2), (3, 1)]):
        np.testing.assert_allclose(w[:, 1 + j], d**order * lag[:, col], rtol=1e-12)

    def matrix(col):
        xx, yy, xy, xz, yz = lag[:, col : col + 5].T
        return np.stack([[xx, xy, xz], [xy, yy, yz], [xz, yz, -xx - yy]]).transpose(2, 0, 1)

    s = matrix(4)
    tensors = {"s": (s, 1), "delta_s": (lag[:, 0, None, None] * s, 2), "s_s": (s @ s, 2), "t": (matrix(9), 2), "nabla2s": (matrix(14), 1)}
    # Sky basis built independently: e_phi along z x r (e_y on the pole, where phi = 0), e_theta = e_phi x r.
    rhat = r / np.linalg.norm(r, axis=1, keepdims=True)
    e_p = np.cross([0.0, 0.0, 1.0], rhat)
    norm = np.linalg.norm(e_p, axis=1, keepdims=True)
    e_p = np.where(norm > 0, e_p / np.where(norm > 0, norm, 1.0), [0.0, 1.0, 0.0])
    e_t = np.cross(e_p, rhat)
    np.testing.assert_allclose(e_t[:3], [[1, 0, 0], [0, 0, -1], [0, 0, -1]], atol=1e-15)
    np.testing.assert_allclose(e_p[:3], [[0, 1, 0], [0, 1, 0], [-1, 0, 0]], atol=1e-15)
    for i, name in enumerate(nbody.SPIN2_OPERATORS):
        o, order = tensors[name]
        pair = w[:, 5 + 2 * i : 7 + 2 * i] / d[:, None] ** order
        quad = lambda u, v: np.einsum("ma,mab,mb->m", u, o, v)  # noqa: E731
        np.testing.assert_allclose(pair[:, 0], quad(e_p, e_p) - quad(e_t, e_t), rtol=1e-10, atol=1e-12, err_msg=name)
        np.testing.assert_allclose(pair[:, 1], -2 * quad(e_t, e_p), rtol=1e-10, atol=1e-12, err_msg=name)
        # (O_phiphi - O_thetatheta, -2 O_thetaphi) on the z, x and y axes
        expect = [(o[0, 1, 1] - o[0, 0, 0], -2 * o[0, 0, 1]), (o[1, 1, 1] - o[1, 2, 2], 2 * o[1, 1, 2]),
                  (o[2, 0, 0] - o[2, 2, 2], -2 * o[2, 0, 2])]
        np.testing.assert_allclose(pair[:3], expect, rtol=1e-10, atol=1e-12, err_msg=name)


def test_tidal_shell_shears_like_lensing():
    """The painted `s` shell's E mode anticorrelates with the `delta` shell, as the shear of a convergence does."""
    from narcissus.fields import lensing

    cosmo = theory.Cosmology(omega_m=0.3, h=0.7, sigma_8=0.8, A_s=None, m_nu=0.0)
    n, box, nside = 32, 500.0, 32
    k = np.logspace(-3, 1, 200)
    pk = 2e4 * (k / 0.02) / (1 + (k / 0.02) ** 2.5)
    delta = nbody.linear_field(jax.random.normal(jax.random.key(7), (n, n, n)), box, jnp.asarray(k), jnp.asarray(pk))
    basis = nbody.lpt_shells(cosmo, delta, box_size=box, chi_edges=np.array([350.0, 450.0]), nside=nside, n_blocks=4,
                             margin=40.0, chunk_particles=2**15, operators=("1", "delta", "s"))
    lmax = 2 * nside
    s, dens = np.asarray(basis["s"])[0], np.asarray(basis["delta"])[0]
    e_alm = hp.map2alm(np.array([0 * dens, s[0], s[1]]), lmax=lmax, pol=True)[1]
    d_alm = hp.map2alm(dens, lmax=lmax)
    shear_e = np.asarray(lensing.kappa_alm_to_shear_alm(jnp.asarray(d_alm), lmax=lmax))[0]
    # E x delta is negative at every multipole (correlation about -0.95), like E x kappa.
    for e in (e_alm, shear_e):
        assert np.all(hp.alm2cl(e, d_alm)[2:] < 0)


@pytest.mark.parametrize("steps", [None, 2])
def test_operator_shells_and_gradients(steps):
    """The "1" basis shell is the matter shell, and gradients through every operator match finite differences."""
    n, box, nside = 16, 400.0, 8
    k, pk = _toy_pk()
    latents = jax.random.normal(jax.random.key(3), (n, n, n))
    edges = np.array([100.0, 300.0, 600.0])
    ops = nbody.SCALAR_OPERATORS + nbody.SPIN2_OPERATORS

    def shells(latents, omega_m, operators):
        cosmo = theory.Cosmology(omega_m=omega_m, h=0.7, sigma_8=0.8, A_s=None, m_nu=0.0)
        delta = nbody.linear_field(latents, box, jnp.asarray(k), jnp.asarray(pk))
        kw = dict(box_size=box, chi_edges=edges, nside=nside, n_blocks=2, margin=40.0, operators=operators)
        if steps is None:
            return nbody.lpt_shells(cosmo, delta, **kw)
        return nbody.pm_shells(cosmo, delta, n_steps_init=steps, mesh_factor=1, **kw)

    basis = shells(latents, 0.3, ops)
    np.testing.assert_allclose(basis["1"] - 1.0, shells(latents, 0.3, None), atol=1e-6)
    assert basis["s"].shape == (2, 2, 12 * nside**2)
    weights = {o: jax.random.normal(jax.random.key(20 + i), v.shape) for i, (o, v) in enumerate(basis.items())}
    loss = lambda lat, om: sum(jnp.sum(weights[o] * v) for o, v in shells(lat, om, ops).items())  # noqa: E731
    g_lat, g_om = jax.grad(loss, argnums=(0, 1))(latents, 0.3)
    direction = jax.random.normal(jax.random.key(5), latents.shape)
    # Steps of 1e-4 move particles across pixel boundaries and finite differences fail;
    # at 1e-6 they converge to the adjoint.
    eps = 1e-6
    fd = (loss(latents + eps * direction, 0.3) - loss(latents - eps * direction, 0.3)) / (2 * eps)
    np.testing.assert_allclose(jnp.vdot(g_lat, direction), fd, rtol=1e-3)
    fd_om = (loss(latents, 0.3 + eps) - loss(latents, 0.3 - eps)) / (2 * eps)
    np.testing.assert_allclose(g_om, fd_om, rtol=1e-3)


def test_combinations_need_their_operators():
    """A nonzero coefficient of an operator that was not painted raises instead of dropping the term."""
    from narcissus.fields import alignments
    from narcissus.galaxies import clustering

    basis = {"1": jnp.ones((2, 12)), "delta": jnp.zeros((2, 12)), "s": jnp.zeros((2, 2, 12 * 4**2))}
    clustering.hybrid_bias(basis, b1=1.0, b2=0.0, bs=np.zeros(2))
    with pytest.raises(ValueError, match="s2"):
        clustering.hybrid_bias(basis, b1=1.0, bs=-0.3)
    with pytest.raises(ValueError, match="delta2"):
        jax.jit(lambda b2: clustering.hybrid_bias(basis, b2=b2))(0.0)
    alignments.lagrangian_intrinsic_shear_alm(basis, 1.0, lmax=7)
    with pytest.raises(ValueError, match="'t'"):
        alignments.lagrangian_intrinsic_shear_alm(basis, 1.0, c_t=0.5, lmax=7)


def test_pgd_shells_gradients():
    """Gradients of PGD-corrected shells with respect to the white noise and the PGD parameters."""
    n, box, nside = 16, 400.0, 8
    k, pk = _toy_pk()
    latents = jax.random.normal(jax.random.key(12), (n, n, n))
    edges = np.array([100.0, 300.0, 600.0])
    weights = jax.random.normal(jax.random.key(13), (2, 12 * nside**2))

    def loss(lat, pgd):
        delta = nbody.linear_field(lat, box, jnp.asarray(k), jnp.asarray(pk))
        out = nbody.pm_shells(COSMO, delta, box_size=box, chi_edges=edges, nside=nside, n_steps_init=2,
                              mesh_factor=1, n_blocks=2, margin=40.0, pgd=pgd)
        return jnp.sum(weights * out)

    pgd = nbody.Pgd(alpha=jnp.asarray(0.3), mu=jnp.asarray(0.5), k_l=jnp.asarray(0.02), k_s=jnp.asarray(0.08))
    assert loss(latents, pgd) != loss(latents, pgd._replace(alpha=jnp.asarray(0.0)))
    g_lat, g_pgd = jax.grad(loss, argnums=(0, 1))(latents, pgd)
    direction = jax.random.normal(jax.random.key(14), latents.shape)
    eps = 1e-4
    fd = (loss(latents + eps * direction, pgd) - loss(latents - eps * direction, pgd)) / (2 * eps)
    np.testing.assert_allclose(jnp.vdot(g_lat, direction), fd, rtol=2e-2)
    for name in pgd._fields:
        v = getattr(pgd, name)
        up, down = pgd._replace(**{name: v * (1 + 1e-3)}), pgd._replace(**{name: v * (1 - 1e-3)})
        fd = (loss(latents, up) - loss(latents, down)) / (2e-3 * v)
        np.testing.assert_allclose(getattr(g_pgd, name), fd, rtol=2e-2, err_msg=name)


def test_pgd_moves_particles_to_peaks():
    """Particles around a single overdensity move towards it; alpha = 0 moves nothing."""
    box, n_mesh = 100.0, 32
    rng = np.random.default_rng(0)
    halo = np.array([50.0, 50.0, 50.0])
    x = jnp.asarray(np.concatenate([halo + rng.normal(0, 3.0, (2000, 3)), rng.uniform(0, box, (2000, 3))]))
    pgd = nbody.Pgd(alpha=1.0, mu=0.0, k_l=0.05, k_s=1.0)
    shift = np.asarray(nbody.pgd_displacement(x, 1.0, pgd, box_size=box, n_mesh=n_mesh))
    near = np.linalg.norm(np.asarray(x) - halo, axis=1) < 15.0
    inward = np.sum(shift[near] * (halo - np.asarray(x)[near]), axis=1)
    assert np.mean(inward > 0) > 0.95
    assert np.all(nbody.pgd_displacement(x, 1.0, pgd._replace(alpha=0.0), box_size=box, n_mesh=n_mesh) == 0.0)


def test_emulator_shells_lightcone(monkeypatch):
    """With the Zel'dovich displacement `D1 psi1` in place of the network, `emulator_shells`
    is the Zel'dovich lightcone: the node pairs, the clip on the crossing and the
    interpolation in D1 between nodes reproduce `lpt_shells` without its second order.
    Its gradients agree with finite differences."""
    n, box, nside = 16, 400.0, 16
    k, pk = _toy_pk()
    latents = jax.random.normal(jax.random.key(19), (n, n, n))
    edges = np.array([0.0, 150.0, 300.0, 450.0, 600.0, 750.0])
    lpt = nbody.lpt
    monkeypatch.setattr(nbody, "lpt", lambda d, b: (lpt(d, b)[0], jnp.zeros_like(lpt(d, b)[1])))
    monkeypatch.setattr(nbody, "emulator_displacement", lambda psi1, om, d1, **kw: d1 * psi1)
    kw = dict(box_size=box, chi_edges=edges, nside=nside, n_blocks=2, margin=40.0)

    def shells(lat, om, shells_per_node=None):
        cosmo = theory.Cosmology(omega_m=om, h=0.7, sigma_8=0.8, A_s=None, m_nu=0.0)
        delta = nbody.linear_field(lat, box, jnp.asarray(k), jnp.asarray(pk))
        if shells_per_node is None:
            return nbody.lpt_shells(cosmo, delta, **kw)
        return nbody.emulator_shells(cosmo, delta, shells_per_node=shells_per_node, **kw)

    zeldovich = np.asarray(shells(latents, 0.3))
    assert np.std(zeldovich) > 0.1
    for shells_per_node in (1, 2):
        out = np.asarray(shells(latents, 0.3, shells_per_node))
        np.testing.assert_allclose(out, zeldovich, atol=1e-6 * np.abs(zeldovich).max())

    weights = jax.random.normal(jax.random.key(20), zeldovich.shape)
    loss = lambda lat, om: jnp.sum(weights * shells(lat, om, 2))  # noqa: E731
    g_lat, g_om = jax.grad(loss, argnums=(0, 1))(latents, 0.3)
    direction = jax.random.normal(jax.random.key(21), latents.shape)
    eps = 1e-6
    fd = (loss(latents + eps * direction, 0.3) - loss(latents - eps * direction, 0.3)) / (2 * eps)
    np.testing.assert_allclose(jnp.vdot(g_lat, direction), fd, rtol=1e-3)
    fd_om = (loss(latents, 0.3 + eps) - loss(latents, 0.3 - eps)) / (2 * eps)
    np.testing.assert_allclose(g_om, fd_om, rtol=1e-3)


def test_emulator_forward_matches_package():
    """The channels-last forward pass reproduces `StyleNBodyEmulatorCore.apply`."""
    pytest.importorskip("jax_nbody_emulator")
    from jax_nbody_emulator import StyleNBodyEmulatorCore, load_default_parameters

    x = 3.0 * jax.random.normal(jax.random.key(18), (104, 104, 104, 3), dtype=jnp.float32)
    om, dz = jnp.float32(0.35), jnp.float32(0.7)
    ref = StyleNBodyEmulatorCore().apply(load_default_parameters(), jnp.moveaxis(x, -1, 0)[None], om[None], dz[None])[0]
    out = nbody._emulator_apply(nbody._emulator(), x, om, dz)
    # float32 rounding: the two differ by 2e-7 of the maximum, as the package does from float64.
    np.testing.assert_allclose(out, jnp.moveaxis(ref, 0, -1), atol=2e-6 * float(jnp.abs(ref).max()))


def test_conv_valid_adjoint():
    """The hand-written adjoint of the emulator's convolution equals autodiff's."""
    x = jax.random.normal(jax.random.key(22), (9, 9, 9, 5))
    for k in (1, 2, 3):
        w = jax.random.normal(jax.random.key(23), (k, k, k, 5, 4))
        ref = lambda x, w: jax.lax.conv_general_dilated(x[None], w, (1, 1, 1), "VALID", dimension_numbers=("NDHWC", "DHWIO", "NDHWC"))[0]  # noqa: E731
        y, vjp = jax.vjp(nbody._conv_valid, x, w)
        y_ref, vjp_ref = jax.vjp(ref, x, w)
        cot = jax.random.normal(jax.random.key(24), y.shape)
        np.testing.assert_allclose(y, y_ref, rtol=1e-12)
        for ours, theirs in zip(vjp(cot), vjp_ref(cot)):
            np.testing.assert_allclose(ours, theirs, atol=1e-12 * float(jnp.abs(theirs).max()))


def test_emulator_gradients():
    """On the smallest box the network takes (8^3 particles, one block padded to 104^3),
    the float32 gradient of the emulated displacement with respect to the linear
    displacement, Omega_m and D1 agrees with float64 finite differences (the leaky ReLU
    kinks spoil float32 ones at the percent level)."""
    pytest.importorskip("jax_nbody_emulator")
    from jax_nbody_emulator import load_default_parameters

    n, h = 8, 0.7
    box = n * 1000.0 / 512 / h
    k, pk = _toy_pk()
    delta = nbody.linear_field(jax.random.normal(jax.random.key(15), (n, n, n), dtype=jnp.float32), box,
                               jnp.asarray(k), jnp.asarray(pk))
    psi1, _ = nbody.lpt(delta, box)
    weights = jax.random.normal(jax.random.key(16), psi1.shape, dtype=jnp.float32)
    loss = lambda psi, om, d1: jnp.sum(weights * nbody.emulator_displacement(psi, om, d1, box_size=box, h=h, tile=n))  # noqa: E731
    g_psi, g_om, g_d1 = jax.jit(jax.grad(loss, argnums=(0, 1, 2)))(psi1, 0.3, 0.8)
    direction = jax.random.normal(jax.random.key(17), psi1.shape, dtype=jnp.float32)
    ad = jnp.vdot(g_psi, direction) + 0.1 * g_om + 0.1 * g_d1

    # One block: the emulated displacement is the network on the periodically padded box.
    params = jax.tree_util.tree_map(lambda p: jnp.asarray(p, jnp.float64), load_default_parameters())["params"]
    psi64, dir64, w64 = (jnp.asarray(a, jnp.float64) for a in (psi1, direction, weights))
    loss64 = jax.jit(lambda t: jnp.sum(w64 * nbody._emulator_apply(
        params, jnp.pad((psi64 + t * dir64) * h, ((48, 48),) * 3 + ((0, 0),), mode="wrap"), 0.3 + 0.1 * t, 0.8 + 0.1 * t) / h))
    eps = 1e-5
    np.testing.assert_allclose(ad, (loss64(eps) - loss64(-eps)) / (2 * eps), rtol=1e-3)


@pytest.mark.parametrize("steps", [None, 2])
def test_observer_shift_matches_rolled_box(steps):
    """Shifting `observer` by an integer-cell vector matches rolling `delta` on a periodic box."""
    n, box, nside = 16, 400.0, 8
    k, pk = _toy_pk()
    latents = jax.random.normal(jax.random.key(30), (n, n, n))
    delta = nbody.linear_field(latents, box, jnp.asarray(k), jnp.asarray(pk))
    shift_cells = (3, 5, 7)
    cell = box / n
    obs = tuple(s * cell for s in shift_cells)
    delta_rolled = jnp.roll(delta, tuple(-s for s in shift_cells), axis=(0, 1, 2))
    edges = np.array([100.0, 260.0, 420.0])
    kw = dict(box_size=box, chi_edges=edges, nside=nside, n_blocks=2, margin=40.0)
    if steps is None:
        a = nbody.lpt_shells(COSMO, delta, observer=obs, periodic=True, **kw)
        b = nbody.lpt_shells(COSMO, delta_rolled, observer=(0.0, 0.0, 0.0), periodic=True, **kw)
    else:
        a = nbody.pm_shells(COSMO, delta, observer=obs, periodic=True, n_steps_init=steps, mesh_factor=1, **kw)
        b = nbody.pm_shells(COSMO, delta_rolled, observer=(0.0, 0.0, 0.0), periodic=True, n_steps_init=steps, mesh_factor=1, **kw)
    np.testing.assert_allclose(np.asarray(a), np.asarray(b), atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("steps", [None, 2])
def test_nonperiodic_observer_centered_shells_and_gradients(steps):
    """A single non-periodic observer-centered box matches periodic tiling inside the box and differentiates cleanly."""
    n, box, nside = 16, 600.0, 8
    k, pk = _toy_pk()
    latents = jax.random.normal(jax.random.key(31), (n, n, n))
    delta = nbody.linear_field(latents, box, jnp.asarray(k), jnp.asarray(pk))
    obs = (0.5 * box, 0.5 * box, 0.5 * box)
    # Inside box: chi_hi + margin = 240 < box/2 = 300, so periodic and non-periodic agree exactly.
    edges_in = np.array([80.0, 200.0])
    kw = dict(box_size=box, chi_edges=edges_in, nside=nside, observer=obs, n_blocks=2, margin=40.0)
    if steps is None:
        s_per = nbody.lpt_shells(COSMO, delta, periodic=True, **kw)
        s_non = nbody.lpt_shells(COSMO, delta, periodic=False, **kw)
    else:
        s_per = nbody.pm_shells(COSMO, delta, periodic=True, n_steps_init=steps, mesh_factor=1, **kw)
        s_non = nbody.pm_shells(COSMO, delta, periodic=False, n_steps_init=steps, mesh_factor=1, **kw)
    np.testing.assert_allclose(np.asarray(s_non), np.asarray(s_per), atol=1e-12)

    # Strictly beyond the box corners (sqrt(3) * 300 ~ 520): non-periodic paints zero particles (delta = -1).
    edges_out = np.array([700.0, 800.0])
    kw_out = dict(box_size=box, chi_edges=edges_out, nside=nside, observer=obs, periodic=False, n_blocks=2, margin=40.0)
    empty = nbody.lpt_shells(COSMO, delta, **kw_out) if steps is None else nbody.pm_shells(COSMO, delta, n_steps_init=steps, mesh_factor=1, **kw_out)
    np.testing.assert_allclose(np.asarray(empty), -1.0, atol=1e-12)

    # Gradient with respect to supplied external delta matches finite differences.
    weights = jax.random.normal(jax.random.key(32), s_non.shape)

    def loss(d):
        if steps is None:
            return jnp.sum(weights * nbody.lpt_shells(COSMO, d, periodic=False, **kw))
        return jnp.sum(weights * nbody.pm_shells(COSMO, d, periodic=False, n_steps_init=steps, mesh_factor=1, **kw))

    g = jax.grad(loss)(delta)
    direction = jax.random.normal(jax.random.key(33), delta.shape)
    eps = 1e-6
    fd = (loss(delta + eps * direction) - loss(delta - eps * direction)) / (2 * eps)
    np.testing.assert_allclose(jnp.vdot(g, direction), fd, rtol=2e-3)


def test_constrained_linear_field_modes_and_gradients():
    """`constrained_linear_field` handles masked large scales, 3D masks, Wiener completion, and gradients."""
    n, box = 32, 640.0
    k, pk = _toy_pk()
    k_j, pk_j = jnp.asarray(k), jnp.asarray(pk)
    delta_true = nbody.linear_field(jax.random.normal(jax.random.key(40), (n, n, n)), box, k_j, pk_j)
    delta_noise = nbody.linear_field(jax.random.normal(jax.random.key(41), (n, n, n)), box, k_j, pk_j)

    # Build a synthetic Wiener posterior mean with correlation r(k) and missing large scales k < k_min.
    k_min = 0.03
    kx, ky, kz = nbody._wavevectors(n, box, delta_true.dtype)
    kk = jnp.sqrt(kx**2 + ky**2 + kz**2)
    r_grid = jnp.where(kk >= k_min, jnp.exp(-0.5 * (kk / 0.08) ** 2), 0.0)
    dk_true = jnp.fft.rfftn(delta_true)
    dk_noise = jnp.fft.rfftn(delta_noise)
    # Posterior mean: d_W = r^2 d_true + r sqrt(1 - r^2) d_noise -> P_W = r^2 P, P_{W,true} = r^2 P.
    dk_w = r_grid**2 * dk_true + r_grid * jnp.sqrt(jnp.maximum(1.0 - r_grid**2, 0.0)) * dk_noise
    delta_obs = jnp.fft.irfftn(dk_w, s=(n, n, n))

    # 1. Deterministic mode removes k < k_min, applies 3D mask, and zeros the mean.
    g = np.arange(n) * (box / n) - 0.5 * box
    rr = np.sqrt(g[:, None, None] ** 2 + g[None, :, None] ** 2 + g[None, None, :] ** 2)
    mask = jnp.asarray((rr < 200.0).astype(np.float64))
    det = nbody.constrained_linear_field(delta_obs, box, mask=mask, k_min=k_min)
    assert abs(float(jnp.mean(det))) < 1e-12
    # Outside mask, det is constant (-mean of masked obs).
    outside = np.asarray(det)[rr >= 200.0]
    assert np.std(outside) < 1e-12

    # 2. Full-box constrained completion restores prior power P(k) across all k and preserves cross-power r^2 P.
    k_r = jnp.linspace(0.0, 0.5, 256)
    r_k = jnp.exp(-0.5 * (k_r / 0.08) ** 2)
    lat_fill = jax.random.normal(jax.random.key(42), (n, n, n))
    comp = nbody.constrained_linear_field(
        delta_obs, box, latents=lat_fill, k=k_j, pk=pk_j, k_r=k_r, r_k=r_k, k_min=k_min
    )
    dk_comp = np.asarray(jnp.fft.rfftn(comp))
    dk_t = np.asarray(dk_true)
    kk_np = np.asarray(kk)
    # Low-k band (masked in delta_obs): filled with unconstrained power, uncorrelated with truth.
    lo = (kk_np > 0) & (kk_np < k_min)
    ratio_lo = np.mean(np.abs(dk_comp[lo]) ** 2) / np.mean(np.abs(dk_t[lo]) ** 2)
    assert 0.4 < ratio_lo < 2.2
    # Mid-k band (high r(k)): strong correlation and near-unit power ratio.
    mid = (kk_np >= k_min) & (kk_np < 0.08)
    r_mid = np.real(np.sum(dk_comp[mid] * np.conj(dk_t[mid]))) / np.sqrt(
        np.sum(np.abs(dk_comp[mid]) ** 2) * np.sum(np.abs(dk_t[mid]) ** 2)
    )
    assert r_mid > 0.55

    # 3. Masked 3D completion matches unconstrained linear_field outside mask (up to box mean).
    comp_m = nbody.constrained_linear_field(
        delta_obs, box, mask=mask, latents=lat_fill, k=k_j, pk=pk_j, k_r=k_r, r_k=r_k, k_min=k_min
    )
    sim_full = nbody.linear_field(lat_fill, box, k_j, pk_j)
    diff_out = np.asarray(comp_m - sim_full)[rr >= 200.0]
    assert np.std(diff_out) < 1e-12

    # 4. Gradients are finite (even where r_k == 1.0) and match central finite differences.
    r_k_unit = jnp.clip(r_k + 0.3, 0.0, 1.0)  # hits 1.0 at low k
    w = jax.random.normal(jax.random.key(43), (n, n, n))

    def loss(d_o, lat, rk):
        c = nbody.constrained_linear_field(
            d_o, box, mask=mask, latents=lat, k=k_j, pk=pk_j, k_r=k_r, r_k=rk, k_min=k_min
        )
        return jnp.sum(w * c)

    g_do, g_lat, g_rk = jax.grad(loss, argnums=(0, 1, 2))(delta_obs, lat_fill, r_k_unit)
    assert np.all(np.isfinite(np.asarray(g_do)))
    assert np.all(np.isfinite(np.asarray(g_lat)))
    assert np.all(np.isfinite(np.asarray(g_rk)))
    eps = 1e-6
    dir_o = jax.random.normal(jax.random.key(44), delta_obs.shape)
    dir_l = jax.random.normal(jax.random.key(45), lat_fill.shape)
    fd_o = (loss(delta_obs + eps * dir_o, lat_fill, r_k_unit) - loss(delta_obs - eps * dir_o, lat_fill, r_k_unit)) / (2 * eps)
    fd_l = (loss(delta_obs, lat_fill + eps * dir_l, r_k_unit) - loss(delta_obs, lat_fill - eps * dir_l, r_k_unit)) / (2 * eps)
    np.testing.assert_allclose(jnp.vdot(g_do, dir_o), fd_o, rtol=1e-6)
    np.testing.assert_allclose(jnp.vdot(g_lat, dir_l), fd_l, rtol=1e-6)


@pytest.mark.parametrize("steps", [None, 2])
@pytest.mark.parametrize("ramp", [0.0, 60.0])
def test_gradient_sees_particles_cross_shell_edges(steps, ramp):
    """Along a path on which particles change shells, the integral of the gradient is the change
    of a function of the maps when the edges are ramps, and is not when they are hard."""
    n, box, nside = 16, 400.0, 8
    k, pk = _toy_pk()
    edges = np.array([100.0, 250.0, 400.0])
    one, two = jax.random.normal(jax.random.key(3), (2, n, n, n))
    npix = 12 * nside**2
    x, y, z = hp.pix2vec(nside, np.arange(npix))
    # Smooth on the sky, so the kinks where particles cross pixels average out; opposite in the two shells.
    weights = jnp.asarray(np.stack([1.0 + x + y * z, -1.0 - x - y * z]))

    @jax.jit
    @jax.value_and_grad
    def both(t):
        delta = nbody.linear_field(jnp.cos(t) * one + jnp.sin(t) * two, box, jnp.asarray(k), jnp.asarray(pk))
        kw = dict(box_size=box, chi_edges=edges, nside=nside, ramp=ramp, n_blocks=2, margin=40.0)
        if steps is None:
            return jnp.sum(weights * nbody.lpt_shells(COSMO, delta, **kw))
        return jnp.sum(weights * nbody.pm_shells(COSMO, delta, n_steps_init=steps, mesh_factor=1, **kw))

    t = np.linspace(0.0, 1.2, 13)
    value, slope = np.array([[float(v) for v in both(ti)] for ti in t]).T
    change = value - value[0]
    integral = np.concatenate([[0.0], np.cumsum(0.5 * (slope[1:] + slope[:-1]) * np.diff(t))])
    miss = np.abs(integral - change).max() / np.ptp(change)
    print(f"steps {steps} ramp {ramp}: change {change[-1]:.4f}, integral of the gradient {integral[-1]:.4f}, largest gap {miss:.4f}")
    assert miss < 1e-2 if ramp else miss > 0.1


def test_ramped_shells_keep_the_mass():
    """Ramps move particles between shells without losing any, and each shell is divided by its own mean count."""
    n, box, nside = 32, 800.0, 8
    k, pk = _toy_pk()
    delta = nbody.linear_field(jax.random.normal(jax.random.key(5), (n, n, n)), box, jnp.asarray(k), jnp.asarray(pk))
    kw = dict(box_size=box, nside=nside, n_blocks=2, margin=40.0)
    edges, ramp = np.array([0.0, 200.0, 350.0, 500.0, 600.0]), 60.0

    def mean_counts(ramp):
        # Particles per shell for a uniform universe, by quadrature of each shell's share.
        c = nbody.ramp_centres(edges, ramp)
        chi = np.linspace(0.0, edges[-1], 600001)
        rise = [np.ones_like(chi)] + [np.asarray(nbody._rise(chi, ci, ramp, np)) if ramp else (chi >= ci) * 1.0 for ci in c[1:]]
        return np.array([np.trapezoid((a - b) * chi**2, chi) for a, b in zip(rise[:-1], rise[1:])]) * 4 * np.pi * n**3 / box**3

    maps = {r: 1.0 + np.asarray(nbody.lpt_shells(COSMO, delta, chi_edges=edges, ramp=r, **kw)) for r in (0.0, ramp)}
    total = {r: m.mean(axis=1) @ mean_counts(r) for r, m in maps.items()}
    np.testing.assert_allclose(maps[ramp].mean(axis=1), 1.0, atol=0.05)
    # A lightcone of one shell with the same outer ramp must hold the same particles as the four together.
    one = 1.0 + np.asarray(nbody.lpt_shells(COSMO, delta, chi_edges=edges[[0, -1]], ramp=ramp, **kw))
    c = nbody.ramp_centres(edges, ramp)[-1]
    n_one = 4 * np.pi / 3 * (c**3 + 0.15 * c * ramp**2) * n**3 / box**3
    weights = mean_counts(ramp)
    np.testing.assert_allclose(weights.sum(), n_one, rtol=1e-6)
    np.testing.assert_allclose(weights @ maps[ramp], n_one * one[0], rtol=1e-5)
    # Hard shells likewise, and a ramp narrower than any gap between particles changes nothing.
    np.testing.assert_allclose(total[0.0], n**3 / box**3 * 4 * np.pi / 3 * edges[-1] ** 3, rtol=0.02)
    sharp = 1.0 + np.asarray(nbody.lpt_shells(COSMO, delta, chi_edges=edges, ramp=1e-7, **kw))
    np.testing.assert_allclose(sharp, maps[0.0], atol=1e-5)
    # A galaxy or a unit of volume is shared as a particle is: the windows add up to the unshared one.
    windows = nbody.shell_windows(COSMO, edges, ramp=ramp)
    z = np.linspace(0.01, float(nbody.shell_windows(COSMO, [0.0, 540.0])[0].za[-1]), 50)
    summed = sum(np.interp(z, w.za, w.wa, left=0.0, right=0.0) for w in windows)
    whole = nbody.shell_windows(COSMO, [0.0, 600.0], n_nodes=2000)[0]
    np.testing.assert_allclose(summed, np.interp(z, whole.za, whole.wa), rtol=5e-3)


@pytest.mark.parametrize("shells_per_step", [1, 2])
def test_ramped_shells_do_not_depend_on_the_time_steps(shells_per_step):
    """With one frozen displacement for all times, painting step by step and all at once agree across the ramps."""
    n, box, nside = 16, 400.0, 8
    k, pk = _toy_pk()
    delta = 1e-4 * nbody.linear_field(jax.random.normal(jax.random.key(6), (n, n, n)), box, jnp.asarray(k), jnp.asarray(pk))
    kw = dict(box_size=box, chi_edges=np.array([0.0, 100.0, 220.0, 330.0, 450.0]), nside=nside, ramp=60.0, n_blocks=2, margin=40.0,
              observer=(11.3, 7.1, 5.9))  # off the lattice: a particle at the observer has no direction
    lpt = np.asarray(nbody.lpt_shells(COSMO, delta, **kw))
    pm = np.asarray(nbody.pm_shells(COSMO, delta, n_steps_init=2, mesh_factor=1, shells_per_step=shells_per_step, **kw))
    np.testing.assert_allclose(pm, lpt, atol=2e-3)


def test_lpt_and_tidal_axis_permutation_symmetry():
    """Swapping x, y, z axes on an even grid permutes 1LPT/2LPT displacements and tidal fields identically."""
    n, box = 16, 200.0
    delta = jax.random.normal(jax.random.key(71), (n, n, n))
    psi1, psi2 = nbody.lpt(delta, box)
    # Swap axes 0 (x) and 2 (z), which differs between fftfreq and rfftfreq at Nyquist.
    delta_xz = jnp.swapaxes(delta, 0, 2)
    psi1_xz, psi2_xz = nbody.lpt(delta_xz, box)
    np.testing.assert_allclose(np.asarray(psi1_xz), np.asarray(jnp.swapaxes(psi1, 0, 2)[..., [2, 1, 0]]), atol=1e-12)
    np.testing.assert_allclose(np.asarray(psi2_xz), np.asarray(jnp.swapaxes(psi2, 0, 2)[..., [2, 1, 0]]), atol=1e-12)

    s2 = nbody.lagrangian_fields(delta, box, ("s2",))[..., 0]
    s2_xz = nbody.lagrangian_fields(delta_xz, box, ("s2",))[..., 0]
    np.testing.assert_allclose(np.asarray(s2_xz), np.asarray(jnp.swapaxes(s2, 0, 2)), atol=1e-12)
