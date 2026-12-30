"""How many radial numbers per angular mode galaxies and shear fix, without a box, to any multipole.

    python validation/study_shear_radial_information.py OUT.json

On a full sky with isotropic noise each multipole of the shells is an independent Gaussian
vector. Its covariance here is the spherical Bessel integral of the linear spectrum, so nothing
depends on a lattice, a box or pixels: a check with separate code of the `linear` run of
`study_shear_and_galaxies_recovery.py`, and its extension to small angles. Linear theory only.
"""

import json
import sys

import study_initial_density_recovery as study  # enables x64

import jax.numpy as jnp
import numpy as np
from scipy.special import spherical_jn

from narcissus.cosmology import theory
from narcissus.fields import nbody

H, ARCMIN2 = study.H, 148510660.5
cosmo, cond, _ = study.survey(32, 8, 16)
bg = nbody.background(cosmo)
to_dh = 100.0 * H / theory.C_KMS


def shells(edges, ramp):
    """Distances, each shell's share of a particle, its lensing weight per source bin, and of the galaxies per lens bin."""
    chi = np.linspace(edges[0], edges[-1], 2401)
    c = nbody.ramp_centres(edges, ramp)
    rise = [study._rise(chi, ci, ramp, np) if ramp else (chi >= ci) * 1.0 for ci in c]
    if not ramp:
        rise[-1] = 0.0 * chi
    share = np.array(rise[:-1]) - np.array(rise[1:])
    a = np.asarray(bg.a_of_chi(jnp.asarray(chi)))
    z_of, chi_of = np.expm1(-np.asarray(bg.ln_a))[::-1], np.asarray(bg.chi)[::-1]
    chi_z = np.interp(cond["z_nz"], z_of, chi_of)
    kappa, lens = [], []
    for nz in cond["nz"]:
        w = nz * np.gradient(cond["z_nz"])
        behind = (w / w.sum()) @ np.clip(1.0 - chi[None] / chi_z[:, None], 0.0, None)
        kernel = 1.5 * cosmo.omega_m * to_dh**2 * chi / a * behind
        kappa.append(np.trapezoid(share * kernel, chi, axis=1))
    for nz in cond["nz_lens"]:
        per_chi = np.interp(chi, chi_z, nz * np.gradient(cond["z_nz"], chi_z))
        got = np.trapezoid(share / np.maximum(share.sum(0), 1e-12) * per_chi, chi, axis=1)
        lens.append(got / got.sum())
    return chi, share, np.asarray(bg.at(bg.d1, jnp.asarray(a))), np.array(kappa), np.array(lens)


def covariance(ell, chi, share, growth):
    k = np.concatenate([np.geomspace(2e-5, 2e-3, 60)[:-1], np.arange(2e-3, 0.15 + ell / chi[0], 1.2e-3)])
    pk = np.asarray(theory.linear_matter_power(cosmo, jnp.asarray(k), 0.0))
    norm = share * chi**2
    norm = norm / np.trapezoid(norm, chi, axis=1)[:, None]
    w = np.array([np.trapezoid(norm * growth * spherical_jn(ell, ki * chi), chi, axis=1) for ki in k])
    return 2 / np.pi * np.trapezoid((k**2 * pk)[:, None, None] * w[:, :, None] * w[:, None, :], k, axis=0)


def fixed(cov, rows):
    """`trace(1 - posterior / prior)` for data `rows @ shells + unit noise`."""
    value = np.linalg.eigvalsh(rows @ cov @ rows.T)
    return float(np.sum(value / (1 + value)))


out = {}
for name, edges, ramp in (("shells of 100, as the box", cond["chi_edges"], study.RAMP), ("shells of 25", np.linspace(300, 1500, 49) / H, 0.0)):
    chi, share, growth, kappa, lens = shells(edges, ramp)
    galaxies = 1.5 * np.sqrt(study.NGAL_LENS * ARCMIN2 / (4 * np.pi)) * lens
    rows = []
    for ell in (2, 3, 4, 6, 8, 10, 13, 16, 24, 40, 70, 120, 200):
        cov = covariance(ell, chi, share, growth)
        spin = (ell + 2) * (ell - 1) / (ell * (ell + 1))
        shear = np.sqrt(study.NGAL_SOURCE * ARCMIN2 / (4 * np.pi) * spin) / study.SIGMA_E * kappa
        rows.append(dict(ell=ell, galaxies=fixed(cov, galaxies), shear=fixed(cov, shear), both=fixed(cov, np.concatenate([galaxies, shear]))))
        print(name, {k: round(v, 3) for k, v in rows[-1].items()}, flush=True)
    out[name] = rows
open(sys.argv[1], "w").write(json.dumps(out, indent=1))
