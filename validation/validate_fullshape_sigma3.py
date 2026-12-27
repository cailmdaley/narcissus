"""Check `cosmology.spectra.sigma3_sq`, the kernel of the `b3nl` bias term, against direct quadrature.

sigma_3^2(k) = (105/16) int d^3q/(2pi)^3 P_L(q) [D_2(-q, k) S_2(q, k - q) + 8/63]
(McDonald & Roy 2009 Eqs. 17, 22) is computed here without any code from the package:
the angular kernel I_R(r) by adaptive quadrature over mu, then the ln q integral on a dense grid.
Also compares FAST-PT's `sig3nl` (needs `fastpt` importable) and the k -> 0 limit
sigma_3^2 -> k^2 int dq P_L / (2 pi^2).

    sbatch --account=<account> --cpus-per-task=4 --mem=16G --time=00:30:00 \
        --export=ALL,PYTHONPATH=<dir with fastpt> validation/slurm/run.sh python validation/validate_fullshape_sigma3.py
"""

import json

import jax
import jax.numpy as jnp
import numpy as np
import scipy.integrate
from scipy.integrate import quad

jax.config.update("jax_enable_x64", True)

from narcissus.cosmology import spectra, theory


def mr09_integrand(mu, r):
    s2 = (mu - r) ** 2 / (1.0 + r * r - 2.0 * r * mu) - 1.0 / 3.0  # S_2(q, k - q), r = q/k
    d2 = (2.0 / 7.0) * (mu * mu - 1.0)  # D_2(-q, k)
    return d2 * s2 + 8.0 / 63.0


def I_R(r):
    pts = [r] if 0 < r < 1 else None
    v, _ = quad(mr09_integrand, -1.0, 1.0, args=(r,), epsabs=1e-14, epsrel=1e-12, limit=200, points=pts)
    return (105.0 / 32.0) * v


def I_R_closed(r):
    log = np.log(np.abs((1 + r) / (1 - r)))
    return 5.0 / (128 * r**4) * ((1 + r * r) * (-3 + 14 * r * r - 3 * r**4) + 3 * (r * r - 1) ** 4 / (2 * r) * log)


def fastpt_kernel(r):  # FAST-PT matter_power_spt.Y1_reg_NL, without the factor r of d ln r
    log = np.log(np.abs((1 + r) / (1 - r)))
    return (1 / 126.0) * (-6 / r**2 + 22 + 22 * r**2 - 6 * r**4 + 3 / r**3 * (r * r - 1) ** 4 * log)


res = {}

# Angular kernel: quadrature vs closed form, and FAST-PT's kernel in units of r^2 I_R
r_tab = np.geomspace(1e-3, 1e3, 1201)
ir_tab = np.array([I_R(r) for r in r_tab])
mid = (r_tab > 0.05) & (r_tab < 20) & (np.abs(r_tab - 1) > 1e-6)  # closed form cancels badly outside
res["I_R_closed_form_max_rel_dev"] = float(np.max(np.abs(I_R_closed(r_tab[mid]) / ir_tab[mid] - 1)))
res["fastpt_kernel_over_r2_I_R"] = [float(np.min(fastpt_kernel(r_tab[mid]) / (r_tab[mid] ** 2 * ir_tab[mid]))),
                                    float(np.max(fastpt_kernel(r_tab[mid]) / (r_tab[mid] ** 2 * ir_tab[mid])))]
res["128_over_315"] = 128 / 315

# sigma_3^2(k) for Planck-like cosmology, z = 0, CDM + baryons
cosmo = theory.Cosmology(sigma_8=0.811, A_s=None)
lnq = np.linspace(np.log(1e-6), np.log(1e3), 40001)
q = np.exp(lnq)
pq = np.asarray(theory.linear_matter_power(cosmo, jnp.asarray(q), 0.0, matter_type="cb"))
delta2 = q**3 * pq / (2 * np.pi**2)
ln_r = np.log(r_tab)


def kernel(r):
    # tabulated quadrature inside [1e-3, 1e3]; the exact asymptotes 1 - 3r^2/7 and 1/r^2 - 3/(7 r^4) outside
    return np.where(r < 1e-3, 1 - 3 * r**2 / 7, np.where(r > 1e3, 1 / r**2 - 3 / (7 * r**4), np.interp(np.log(r), ln_r, ir_tab)))


k = np.geomspace(1e-4, 1.0, 41)
sig3_ref = np.array([np.trapezoid(delta2 * kernel(q / kk), lnq) for kk in k])
k_in = jnp.geomspace(1e-5, 50.0, 800)
sig3 = np.asarray(spectra.sigma3_sq(jnp.asarray(k), k_in, theory.linear_matter_power(cosmo, k_in, 0.0, matter_type="cb")))
res["k_per_mpc"] = k.tolist()
res["sigma3sq_quadrature"] = sig3_ref.tolist()
res["sigma3_sq_max_rel_dev"] = float(np.max(np.abs(sig3 / sig3_ref - 1)))
res["lowk_sigma3sq_over_k2_intP_at_1e-4"] = float(sig3_ref[0] / (k[0] ** 2 * np.trapezoid(q * pq, lnq) / (2 * np.pi**2)))

# FAST-PT sig3nl = (64/315) sigma_3^2 P_L
scipy.integrate.trapz = np.trapz = np.trapezoid  # FAST-PT 3.1 uses the removed names
import fastpt

k_fp = np.geomspace(1e-5, 50.0, 3000)
p_fp = np.asarray(theory.linear_matter_power(cosmo, jnp.asarray(k_fp), 0.0, matter_type="cb"))
sig3nl = fastpt.FASTPT(k_fp, to_do=["dd_bias"], low_extrap=-5, high_extrap=3, n_pad=1500).one_loop_dd_bias_b3nl(p_fp, C_window=0.75)[8]
pk_k = np.asarray(theory.linear_matter_power(cosmo, jnp.asarray(k), 0.0, matter_type="cb"))
ratio = np.interp(np.log(k), np.log(k_fp), sig3nl) / (sig3_ref * pk_k)
res["fastpt_sig3nl_over_sigma3sq_Plin"] = [float(ratio.min()), float(ratio.max())]
res["64_over_315"] = 64 / 315

with open("validation/results/fullshape_sigma3.json", "w") as f:
    json.dump(res, f, indent=1)
print(json.dumps({key: v for key, v in res.items() if key not in ("k_per_mpc", "sigma3sq_quadrature")}, indent=1))
