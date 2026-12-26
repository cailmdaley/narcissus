"""S8 shift from the changes of n(z) of `effects.py`, for UNIONS shear with LSx lenses.

Uses the CAMB Fisher code in sp_validation's ``papers/tomographic/3x2pt/joint_forecast/crosscheck`` (branch
feat/joint-3x2pt-forecast-crosscheck): ``python validation/blends/s8.py PATH_TO_CROSSCHECK``. Forecast only; no measured shear."""
from dataclasses import replace
import sys

import numpy as np

sys.path.insert(0, sys.argv[1])
import camb_fisher_crosscheck as fc  # noqa: E402
from local_surveys import Z_GRID, load_all_local  # noqa: E402

S = load_all_local(match_unions_mean_z=True)
OV, BP = S["overlaps"], fc.make_bandpowers()
fid, pert, djac = fc.build_cosmo_cache()
src, lens = S["unions"], S["lsx"]
SPECS = [fc.RegionSpec("in", OV["unions_x_lsx"]["area_deg2"], src, lens, "u", "u_lens"),
         fc.RegionSpec("out", OV["unions_only_no_lsx"]["area_deg2"], src, None, "u", "u_lens")]
REG = [fc.compute_region_fisher_camb(s, *BP, fid, pert, djac) for s in SPECS]
TOT = fc.combine_regions(REG)
KEPT = {p: i for i, p in enumerate(TOT["kept_params"])}
GRAD = np.zeros(len(KEPT))
for c, name in enumerate(fc.COSMO_PARAM_NAMES):
    GRAD[KEPT[name]] = djac["S8"][c]
print("sigma(S8) = %.5f; source mean redshifts" % TOT["sigma_S8"], src.mean_z.round(3), "sigma", src.sigma_dz)


def vector(spec, region, sources, m=None):
    nuis = dict(fc.FIDUCIAL_COSMO)
    if spec.lenses is not None:
        L = spec.lenses
        for i in range(len(L.n_gal)):
            nuis |= {f"bias_{i}": float(L.bias[i]), f"delta_z_G_{i}": 0.0, f"stretch_G_{i}": 1.0, f"mag_slope_{i}": float(L.s_mag[i])}
    for i in range(4):
        nuis |= {f"delta_z_L_{i}": 0.0, f"m_{i}": 0.0 if m is None else m[i]}
    pairs = sorted({(a, b) for a, b, _ in region.pair_meta})
    bp = fc._eval_bandpowers_for_cosmo(fid, BP[0], pairs, sources, spec.lenses, nuis)
    return np.array([bp[pairs.index((a, b)), k] for a, b, k in region.pair_meta])


def shift(sources=src, m=None):
    """Shift of S8 in sigma when the sky has these n(z) and m, and the analysis assumes the fiducial ones."""
    rhs = np.zeros(len(KEPT))
    for spec, reg in zip(SPECS, REG):
        d = vector(spec, reg, sources, m) - reg.cl_fid
        g = reg.jacobian.T @ np.linalg.solve(reg.cov_g + reg.cov_ssc, d)
        for p, v in zip(reg.param_names, g):
            if p in KEPT:
                rhs[KEPT[p]] += v
    return GRAD @ TOT["cov_params"] @ rhs / TOT["sigma_S8"]


def changed(delta, zbins):
    """The fiducial n(z) plus ``delta``, fractions of a bin's galaxies per redshift interval."""
    centers, width = 0.5 * (zbins[1:] + zbins[:-1]), np.diff(zbins)
    nz = np.array([n + np.interp(Z_GRID, centers, d / width, right=0) for n, d in zip(src.nz, delta)])
    return replace(src, nz=nz / np.trapezoid(nz, Z_GRID)[:, None])


assert abs(shift()) < 1e-6
low = src.nz.copy()
bump = np.exp(-0.5 * ((Z_GRID - 0.3) / 0.08) ** 2)
low[3] = 0.99 * low[3] + 0.01 * bump / np.trapezoid(bump, Z_GRID)
print("1%% of bin 4 at z = 0.3: %+.3f sigma" % shift(replace(src, nz=low)))
print("m = +1e-3 in every bin: %+.3f sigma" % shift(m=[1e-3] * 4))
for i in range(4):
    m = [0.0] * 4
    m[i] = 1e-3
    print(f"  in bin {i + 1} alone: {shift(m=m):+.4f}")
t = np.load("logs/nz_changes.npz")
for seeing in ("0.6", "0.7", "0.9"):
    for j, label in enumerate(("light against brightest", "blends missing from the calibration")):
        full = t[seeing][j]
        each = [shift(changed(np.where(np.arange(4)[:, None] == i, full, 0), t["zbins"])) for i in range(4)]
        s = changed(full, t["zbins"])
        boot = [shift(changed(d, t["zbins"])) for d in t[f"{seeing} bootstrap"][:, j]]
        print(f"seeing {seeing}, {label}: {shift(s):+.3f} +- {np.std(boot):.3f} sigma, 16 to 84%", np.round(np.percentile(boot, [16, 84]), 3), "; by bin", np.round(each, 3), "mean z", np.round(s.mean_z - src.mean_z, 4))
        for other in ("same pairs, not merged", "chance pairs"):
            s2, boot2 = shift(changed(t[f"{seeing} {other}"][j], t["zbins"])), [shift(changed(d, t["zbins"])) for d in t[f"{seeing} {other} bootstrap"][:, j]]
            print(f"    {other}: {s2:+.3f} +- {np.std(boot2):.3f} sigma; the first minus this {shift(s) - s2:+.3f} +- {np.std(np.subtract(boot, boot2)):.3f}")
