"""Convergence through ramped 2LPT shells against hard shells and against a Limber integral.

    python validation/validate_ramped_shells.py [n_fields]

Each field fills a 3 Gpc/h box with the observer at its centre, and twelve shells run from 300
to 1500 Mpc/h. Sources sit at one distance behind them. The Limber integral is written here
from the lensing kernel and the linear spectrum; it ends at the centres of the outer ramps
(`nbody.ramp_centres`). Prints JSON, with errors from the scatter between fields.
"""

import json
import sys

import jax

jax.config.update("jax_enable_x64", True)

import healpy as hp
import jax.numpy as jnp
import numpy as np

from narcissus.cosmology import theory
from narcissus.fields import lensing, nbody

H, N, NSIDE, LMAX = 0.674, 128, 64, 40
BOX, EDGES, RAMP = 3000.0 / H, np.linspace(300.0, 1500.0, 13) / H, 50.0 / H
CHI_S = 2100.0 / H
COSMO = theory.Cosmology(omega_m=0.315, sigma_8=0.811, A_s=None, omega_b=0.049, h=H, n_s=0.965, m_nu=0.0)
BANDS = [(6, 12), (12, 20), (20, 30), (30, 41)]

bg = nbody.background(COSMO)
k = jnp.geomspace(np.pi / BOX, 4 * np.pi * N / BOX, 512)
pk = theory.linear_matter_power(COSMO, k, 0.0)
to_dh = 100.0 * H / theory.C_KMS


def weights(ramp):
    """Born weights of the shells for the one source distance."""
    z_eff, w_lens, chi, e_z = lensing.shell_lensing_geometry(COSMO, nbody.shell_windows(COSMO, EDGES, ramp=ramp))
    cells = jnp.asarray(nbody.ramp_centres(EDGES, ramp)) * to_dh
    return np.asarray(lensing.born_weights(CHI_S * to_dh, z_eff, w_lens, chi, e_z, COSMO.omega_m, chi_edges=cells))


@jax.jit
def shells(latents):
    delta = nbody.linear_field(latents, BOX, k, pk)
    kw = dict(box_size=BOX, chi_edges=EDGES, nside=NSIDE, observer=(BOX / 2,) * 3, periodic=False)
    return nbody.lpt_shells(COSMO, delta, **kw), nbody.lpt_shells(COSMO, delta, ramp=RAMP, **kw)


def limber(ramp):
    c = nbody.ramp_centres(EDGES, ramp)
    chi = np.linspace(c[0], c[-1], 2000)
    a = np.asarray(bg.a_of_chi(jnp.asarray(chi)))
    growth = np.asarray(bg.at(bg.d1, jnp.asarray(a)))
    kernel = 1.5 * COSMO.omega_m * to_dh**2 * chi * (1.0 - chi / CHI_S) / a
    ell = np.arange(LMAX + 1)
    power = np.exp(np.interp(np.log((ell[:, None] + 0.5) / chi), np.log(k), np.log(pk)))
    return np.trapezoid((kernel * growth / chi) ** 2 * power, chi, axis=1)


def painting_window():
    """Power kept by `healpix_interp_weights` at each multipole, from single points."""
    rng = np.random.default_rng(0)
    out = 0.0
    for ct, phi in zip(rng.uniform(-1, 1, 100), rng.uniform(0, 2 * np.pi, 100)):
        pix, w = nbody.healpix_interp_weights(jnp.arccos(jnp.array([ct])), jnp.array([phi]), NSIDE)
        m = np.zeros(12 * NSIDE**2)
        np.add.at(m, np.asarray(pix[0]), np.asarray(w[0]) * m.size / (4 * np.pi))
        out = out + hp.anafast(m, lmax=LMAX, iter=3) * 4 * np.pi / 100
    return out


def band(cl):
    ell = np.arange(LMAX + 1)
    return np.array([np.average(cl[lo:hi], weights=2 * ell[lo:hi] + 1) for lo, hi in BANDS])


window = painting_window()
w = {0.0: weights(0.0), RAMP: weights(RAMP)}
lattice = [float((w[r] @ np.asarray(m)).std()) for r, m in zip(w, shells(jnp.full((N,) * 3, 1e-8)))]
rows, corr, rms = [], [], []
for i in range(int(sys.argv[1]) if len(sys.argv) > 1 else 8):
    kappa = [w[r] @ np.asarray(m) for r, m in zip(w, shells(jax.random.normal(jax.random.key(i), (N,) * 3)))]
    cl = [hp.anafast(m, lmax=LMAX, iter=3) / window for m in kappa]
    rows.append([band(cl[0]) / band(limber(0.0)), band(cl[1]) / band(limber(RAMP)),
                 band(cl[1]) / band(cl[0]) / (band(limber(RAMP)) / band(limber(0.0)))])
    smooth = [hp.alm2map(hp.map2alm(m, lmax=LMAX), NSIDE) for m in kappa]
    corr.append(np.corrcoef(*smooth)[0, 1])
    rms.append(kappa[1].std())
rows = np.array(rows)
mean, err = rows.mean(0), rows.std(0, ddof=1) / np.sqrt(len(rows))
print(json.dumps(dict(
    multipoles=BANDS, fields=len(rows),
    **{name: dict(mean=mean[i].round(4).tolist(), error=err[i].round(4).tolist()) for i, name in
       enumerate(("hard_over_limber", "ramped_over_limber", "ramped_over_hard_per_limber"))},
    correlation_of_convergence=float(np.mean(corr)), convergence_rms=float(np.mean(rms)),
    lattice_rms_without_perturbations=dict(hard=lattice[0], ramped=lattice[1]), window_at_lmax=float(window[-1]),
), indent=1))
