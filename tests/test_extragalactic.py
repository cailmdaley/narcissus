"""Tests for `narcissus.fields.extragalactic` (CIB, radio sources, tSZ and unit conversions)."""

from __future__ import annotations

import math
from pathlib import Path

import ducc0
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.integrate import quad
from scipy.optimize import brentq

from narcissus.cosmology import theory
from narcissus.fields import extragalactic as eg

pytestmark = pytest.mark.decision("astrophysics_and_cmb.mm_foreground_model")

jax.config.update("jax_enable_x64", True)

COSMO = theory.Cosmology(omega_m=0.31, omega_b=0.049, h=0.68, n_s=0.965, sigma_8=0.81, A_s=None, m_nu=0.0)
H, K_B, C, T_CMB = 6.62607015e-34, 1.380649e-23, 2.99792458e8, 2.7255
FIXTURE = Path(__file__).parent / "fixtures" / "xgpaint_extragalactic.npz"

# Stein et al. (2020, Websky), table 3: uK per MJy/sr and uK per unit Compton-y, monochromatic.
WEBSKY_CONVERSIONS = {
    27: (4.5495e4, -5.3487e6), 39: (2.2253e4, -5.2384e6), 93: (4.6831e3, -4.2840e6),
    100: (4.1877e3, -4.1103e6), 143: (2.6320e3, -2.8355e6), 145: (2.5947e3, -2.7685e6),
    217: (2.0676e3, -2.1188e4), 225: (2.0716e3, 3.1517e5), 280: (2.3302e3, 2.7314e6),
    353: (3.3710e3, 6.1071e6), 545: (1.7508e4, 1.5257e7), 857: (6.9653e5, 3.0228e7),
}


def planck_jy_sr(nu_ghz, T):
    nu = nu_ghz * 1e9
    return 2 * H * nu**3 / C**2 / np.expm1(H * nu / (K_B * T)) / 1e-26


# ---------------------------------------------------------------------------
# spectral conversions
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("nu", sorted(WEBSKY_CONVERSIONS))
def test_conversions_match_websky_table(nu):
    uK_per_MJy, uK_per_y = WEBSKY_CONVERSIONS[nu]
    np.testing.assert_allclose(float(eg.intensity_to_temperature(1e6, nu)) * 1e6, uK_per_MJy, rtol=1e-4)
    # the tSZ spectral function passes through zero near 217 GHz: compare f(x) with an absolute floor
    np.testing.assert_allclose(float(eg.tsz_spectrum(nu)), uK_per_y / (T_CMB * 1e6), rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(float(eg.y_to_temperature(1.0, nu)), T_CMB * float(eg.tsz_spectrum(nu)), rtol=1e-14)


def test_dB_dT_is_the_derivative_of_the_planck_function():
    nu = np.array([30.0, 90.0, 150.0, 220.0, 280.0, 400.0, 857.0])
    dT = 1e-5
    numeric = (planck_jy_sr(nu, T_CMB + dT) - planck_jy_sr(nu, T_CMB - dT)) / (2 * dT)
    np.testing.assert_allclose(np.asarray(eg.dB_dT(nu)), numeric, rtol=1e-8)
    # a small temperature shift converts back to itself
    dI = planck_jy_sr(nu, T_CMB + 1e-8) - planck_jy_sr(nu, T_CMB)
    np.testing.assert_allclose(np.asarray(eg.intensity_to_temperature(dI, nu)), 1e-8, rtol=1e-6)


def test_tsz_spectrum_formula_sign_and_null():
    nu = np.geomspace(10.0, 1000.0, 50)
    x = H * nu * 1e9 / (K_B * T_CMB)
    np.testing.assert_allclose(np.asarray(eg.tsz_spectrum(nu)), x * (np.exp(x) + 1) / np.expm1(x) - 4, rtol=1e-10,
                               atol=1e-12)
    np.testing.assert_allclose(float(eg.tsz_spectrum(1.0)), -2.0, rtol=1e-3)  # Rayleigh-Jeans: dT/T = -2 y
    assert float(eg.tsz_spectrum(150.0)) < 0 < float(eg.tsz_spectrum(353.0))
    # x coth(x/2) = 4 at x = 3.830016
    null = brentq(lambda v: float(eg.tsz_spectrum(v)), 200.0, 240.0, xtol=1e-10)
    np.testing.assert_allclose(null, 3.830016 * K_B * T_CMB / H / 1e9, rtol=1e-6)
    assert abs(null - 217.5) < 0.1


# ---------------------------------------------------------------------------
# painting
# ---------------------------------------------------------------------------


def test_paint_points_conserves_flux_and_sums_duplicates():
    nside = 16
    npix = 12 * nside**2
    rng = np.random.default_rng(0)
    pix = rng.integers(0, npix, 20 * npix)  # every pixel holds many sources
    flux = rng.lognormal(size=pix.size)
    m = np.asarray(eg.paint_points(nside, jnp.asarray(pix), jnp.asarray(flux)))
    pix_sr = 4 * math.pi / npix
    np.testing.assert_allclose(m.sum() * pix_sr, flux.sum(), rtol=1e-12)
    np.testing.assert_allclose(m * pix_sr, np.bincount(pix, flux, npix), rtol=1e-12)


def test_point_pixels_finds_pixel_centres():
    nside = 64
    base = ducc0.healpix.Healpix_Base(nside, "RING")
    ang = base.pix2ang(np.arange(12 * nside**2))
    np.testing.assert_array_equal(eg.point_pixels(nside, ang[:, 0], ang[:, 1]), np.arange(12 * nside**2))


# ---------------------------------------------------------------------------
# fluxes against XGPaint.jl
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def xgpaint():
    return np.load(FIXTURE)


@pytest.mark.parametrize("kind", ["cen", "sat"])
@pytest.mark.parametrize("nu", [143.0, 150.0, 545.0])
def test_cib_flux_matches_xgpaint(xgpaint, kind, nu):
    n = xgpaint[f"cib_{kind}_mass"].size
    src = eg.CIBSources(theta=np.zeros(n), phi=np.zeros(n), z=xgpaint[f"cib_{kind}_redshift"],
                        chi=xgpaint[f"cib_{kind}_dist"], mass=xgpaint[f"cib_{kind}_mass"], host=np.arange(n), n_cen=n)
    flux = eg.cib_flux({**eg.CIB_PARAMS, "L0": eg.XGPAINT_L0}, src, nu)
    # XGPaint's CIB fluxes are in MJy; it uses CODATA 2010 h and k_B, hence the 2.5e-7 residual
    np.testing.assert_allclose(np.asarray(flux), 1e6 * xgpaint[f"cib_{kind}_flux_{nu:.0f}"], rtol=1e-6)


@pytest.mark.parametrize("nu", [143.0, 150.0, 545.0])
def test_radio_flux_matches_xgpaint(xgpaint, nu):
    cat = lambda k: np.concatenate([xgpaint[f"radio_I_{k}"], xgpaint[f"radio_II_{k}"]])
    n1, n = xgpaint["radio_I_u"].size, cat("u").size
    src = eg.RadioSources(theta=np.zeros(n), phi=np.zeros(n), z=cat("redshift"), chi=cat("dist"),
                          fr2=np.arange(n) >= n1, u_lum=cat("u"), a=cat("a"), cos_view=cat("cos_view"),
                          host=np.arange(n))
    np.testing.assert_allclose(np.asarray(eg.radio_flux(eg.RADIO_PARAMS, src, nu)), cat(f"flux_{nu:.0f}"), rtol=1e-6)


@pytest.mark.parametrize("fr", ["I", "II"])
def test_luminosity_function_matches_xgpaint(xgpaint, fr):
    p = eg.RADIO_PARAMS
    L = eg._broken_power_law(jnp.asarray(xgpaint["lf_u"]), p[fr + "_m"], p[fr + "_n"], p[fr + "_L_b"], p[fr + "_L_min"])
    np.testing.assert_allclose(np.asarray(L), xgpaint[f"lf_{fr}"], rtol=1e-12)


def test_luminosity_function_is_smooth_through_n_zero():
    u = jnp.linspace(0.01, 0.99, 99)
    p = eg.RADIO_PARAMS
    f = lambda n: eg._broken_power_law(u, p["I_m"], n, p["I_L_b"], p["I_L_min"])
    for n in (-1e-3, -1e-6, 1e-6, 1e-3):
        np.testing.assert_allclose(np.asarray(f(n)), np.asarray(f(0.0)), rtol=3 * abs(n))
    np.testing.assert_allclose(np.asarray(jax.jacfwd(f)(0.0)), np.asarray((f(1e-4) - f(-1e-4)) / 2e-4), rtol=1e-6)


# ---------------------------------------------------------------------------
# draws and gradients on a small halo catalog
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def halos():
    rng = np.random.default_rng(1)
    n = 2000
    return (np.arccos(rng.uniform(-1, 1, n)), rng.uniform(0, 2 * math.pi, n), rng.uniform(0.05, 3.0, n),
            10 ** rng.uniform(12.0, 15.0, n))


def _n_sat(M, p=eg.JIANG14_SHMF):
    f = lambda lnmu: (p["gamma1"] * math.exp(lnmu * p["alpha1"]) + p["gamma2"] * math.exp(lnmu * p["alpha2"])) * \
        math.exp(-p["beta"] * math.exp(lnmu * p["zeta"]))
    return np.array([quad(f, math.log(p["m_min"] / m), 0.0)[0] if m > p["m_min"] else 0.0 for m in M])


def test_cib_sources_deterministic_and_consistent(halos):
    theta, phi, z, M = halos
    a = eg.cib_sources(jax.random.key(5), COSMO, theta, phi, z, M)
    b = eg.cib_sources(jax.random.key(5), COSMO, theta, phi, z, M)
    c = eg.cib_sources(jax.random.key(6), COSMO, theta, phi, z, M)
    for f in ("theta", "phi", "z", "chi", "mass", "host"):
        np.testing.assert_array_equal(getattr(a, f), getattr(b, f))
    assert a.theta.size != c.theta.size or not np.array_equal(a.theta, c.theta)

    sat = slice(a.n_cen, None)
    n_bar = _n_sat(M).sum()
    assert abs((a.theta.size - a.n_cen) - n_bar) < 5 * math.sqrt(n_bar)
    host = a.host[sat]
    assert np.all(a.mass[sat] >= eg.JIANG14_SHMF["m_min"] * (1 - 1e-9))
    assert np.all(a.mass[sat] <= M[host])
    # satellites lie within R_200m of their host, at the redshift of their own distance
    chi = np.asarray(theory.comoving_distance(COSMO, jnp.asarray(z)))
    xyz = lambda r, th, ph: r[:, None] * eg._unit(th, ph)
    r = np.linalg.norm(xyz(a.chi[sat], a.theta[sat], a.phi[sat]) - xyz(chi[host], theta[host], phi[host]), axis=1)
    R200m = (3 * M[host] / (800 * math.pi * 2.78e11 * COSMO.omega_m * COSMO.h**2)) ** (1 / 3)
    assert np.all(r <= R200m * (1 + 1e-9))
    chi_of_z = np.asarray(theory.comoving_distance(COSMO, jnp.asarray(a.z[sat])))
    np.testing.assert_allclose(chi_of_z, a.chi[sat], rtol=1e-4)


def test_radio_sources_deterministic(halos):
    theta, phi, z, M = halos
    a = eg.radio_sources(jax.random.key(5), COSMO, theta, phi, z, M)
    b = eg.radio_sources(jax.random.key(5), COSMO, theta, phi, z, M)
    for f in ("theta", "z", "fr2", "u_lum", "a", "cos_view", "host"):
        np.testing.assert_array_equal(getattr(a, f), getattr(b, f))
    assert np.all(M[a.host] > eg.RADIO_PARAMS["min_mass"])
    n1, n2 = eg._radio_counts(eg.RADIO_PARAMS, M[M > 1e13], z[M > 1e13])
    assert abs((~a.fr2).sum() - n1.sum()) < 5 * math.sqrt(n1.sum())
    assert abs(a.fr2.sum() - n2.sum()) < 5 * math.sqrt(n2.sum()) + 1


CIB_KEYS = ["L0", "T0", "alpha", "beta", "eta", "z_plateau", "log10_M_eff", "sigma2_LM"]
RADIO_KEYS = ["I_R_int", "I_gamma", "I_m", "I_n", "I_L_b", "I_L_min",
              "II_R_int", "II_gamma", "II_m", "II_n", "II_L_b", "II_L_min"]


@pytest.mark.parametrize("model", ["cib", "radio"])
def test_painted_map_gradients_match_finite_differences(halos, model):
    theta, phi, z, M = halos
    nside, nu = 32, 150.0
    key = jax.random.key(3)
    if model == "cib":
        src = eg.cib_sources(key, COSMO, theta, phi, z, M)
        flux_fn, params, keys = eg.cib_flux, eg.CIB_PARAMS, CIB_KEYS
    else:
        src = eg.radio_sources(key, COSMO, theta, phi, z, M)
        flux_fn, params, keys = eg.radio_flux, eg.RADIO_PARAMS, RADIO_KEYS
    pix = jnp.asarray(eg.point_pixels(nside, src.theta, src.phi))
    w = jax.random.normal(jax.random.key(4), (12 * nside**2,))

    def loss(q):
        return 1e6 * jnp.sum(w * eg.intensity_to_temperature(eg.paint_points(nside, pix, flux_fn(q, src, nu)), nu))

    q0 = {k: jnp.asarray(float(v)) for k, v in params.items()}
    g = jax.grad(loss)(q0)
    for k in keys:
        h = 1e-5 * (abs(float(q0[k])) or 1.0)
        fd = (loss({**q0, k: q0[k] + h}) - loss({**q0, k: q0[k] - h})) / (2 * h)
        assert float(fd) != 0.0, k
        np.testing.assert_allclose(float(g[k]), float(fd), rtol=1e-6, err_msg=k)
