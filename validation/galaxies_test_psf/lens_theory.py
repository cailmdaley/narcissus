# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["pyccl","numpy","scipy","camb"]
# ///
"""Tangential shear around LSx lens galaxies in five bins: theory, its change with S8 at fixed galaxy bias, and a Gaussian covariance.

usage: uv run lens_theory.py nz_tomo.txt LENS_DIR OUT.npz
Same cosmology and source densities as shear_theory.py on Pando; lens numbers from pando unions/inference/first-3x2pt-chain-run-the."""
import sys

import numpy as np
import pyccl as ccl
from scipy.special import jv

z, *nz = np.loadtxt(sys.argv[1]).T
lens = [np.load(f"{sys.argv[2]}/nz_lens_L{i}.npz") for i in range(1, 6)]
BIAS, AREA = [1.05, 1.19, 1.37, 1.35, 1.53], 4099.0
am = np.pi / 180 / 60
NEFF, SIG = 1.62 * np.array([0.825, 0.866, 0.942, 1.446]), np.array([0.265, 0.262, 0.273, 0.277])
NL = np.full(5, 8.53e6 / 5 / (AREA * 3600))
cosmo = lambda s8: ccl.Cosmology(Omega_c=0.26, Omega_b=0.049, h=0.67, n_s=0.965, sigma8=s8 * np.sqrt(0.3 / 0.309), transfer_function="boltzmann_camb",
                                 matter_power_spectrum="camb", extra_parameters=dict(camb=dict(halofit_version="mead2020")))
ell, L = np.unique(np.round(np.geomspace(2, 30000, 300))), np.arange(2, 30001)
edges = np.exp(np.linspace(0, np.log(250), 25))
lo, hi = edges[:-1], edges[1:]
th = np.sqrt(lo * hi)
K = np.array([sum(jv(2, L * t * am) * t for t in np.linspace(a, b, 9)) / np.linspace(a, b, 9).sum() for a, b in zip(lo, hi)])
full = lambda c: np.exp(np.interp(np.log(L), np.log(ell), np.log(np.maximum(c, 1e-30))))


def spectra(s8):
    c = cosmo(s8)
    S = [ccl.WeakLensingTracer(c, dndz=(z, n)) for n in nz]
    D = [ccl.NumberCountsTracer(c, has_rsd=False, dndz=(l["z_mid"], np.maximum(l["n"], 0)), bias=(l["z_mid"], np.full(len(l["z_mid"]), b))) for l, b in zip(lens, BIAS)]
    gg = [full(ccl.angular_cl(c, d, d, ell)) for d in D]
    ge = [[full(ccl.angular_cl(c, d, s, ell)) for s in S] for d in D]
    ee = [[full(ccl.angular_cl(c, a, b, ell)) for b in S] for a in S]
    return map(np.array, (gg, ge, ee))


gg, ge, ee = spectra(0.80)
real = lambda c: np.einsum("tl,dsl->dst", K, c * L / 2 / np.pi)
up, down = list(spectra(0.82))[1], list(spectra(0.78))[1]
f = AREA / 41253
cov = np.zeros((5, 4, 24, 4, 24))  # one lens bin with itself; lens bins hardly overlap
for d in range(5):
    for a in range(4):
        for b in range(4):
            q = (gg[d] + 1 / (NL[d] / am**2)) * (ee[a, b]) + ge[d, a] * ge[d, b] + (a == b) * gg[d] * SIG[a] ** 2 / (NEFF[a] / am**2)
            cov[d, a, :, b, :] = (K * (q * L / (8 * np.pi**2 * f))) @ K.T
            if a == b:
                cov[d, a, :, b, :] += np.diag(SIG[a] ** 2 / (NL[d] * NEFF[a] * np.pi * (hi**2 - lo**2) * AREA * 3600))
zl = np.array([np.average(l["z_mid"], weights=np.maximum(l["n"], 0)) for l in lens])
chi = ccl.comoving_radial_distance(cosmo(0.8), 1 / (1 + zl))
np.savez(sys.argv[3], theta=th, lo=lo, hi=hi, gammat=real(ge), dgammat=(real(up) - real(down)) / 0.04, cov=cov, rmin=8 / 0.67 / chi / am, zl=zl, nlens=NL, nsource=NEFF, sigma=SIG, area=AREA)
print("mean lens z", zl.round(3), " 8 Mpc/h in arcmin", (8 / 0.67 / chi / am).round(1), " gamma_t of bins 3-4", real(ge)[2, 3, ::4])
