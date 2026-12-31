"""How well the Gaussian posterior on the UNIONS outline fixes the matter in a sphere, and the tide on the sky plane. Theory only.

    python validation/study_survey_sky_prospects.py

`share` is the part of the variance of the full linear quantity that the lattice holds; the errors count the rest as unknown.
"""

import json

import study_survey_sky_gaussian as gaussian
import study_survey_sky_recovery as run
import survey_sky as sky

import healpy as hp
import jax.numpy as jnp
import numpy as np
import scipy.linalg

OUT = run.FOLDER / "out"


def main(n_centres=40):
    kern = sky.Kernels()
    k = np.geomspace(1e-4, 20, 4000)
    pk = np.asarray(sky.theory.linear_matter_power(kern.cosmo, jnp.asarray(k), 0.0))
    impulse = np.zeros((sky.N,) * 3)
    impulse[0, 0, 0] = 1.0
    grid = jnp.asarray(np.geomspace(np.pi / sky.BOX, 4 * np.pi * sky.MESH / sky.BOX, 1024))
    field = np.array(np.fft.rfftn(np.asarray(sky.nbody.linear_field(jnp.asarray(impulse), sky.BOX, grid, sky.theory.linear_matter_power(kern.cosmo, grid, 0.0)))))
    h = sky.N // 2
    field[h], field[:, h], field[:, :, h] = 0, 0, 0
    f, r = np.fft.fftfreq(sky.N, 1 / sky.N), np.arange(h + 1.0)
    unit = 2 * np.pi / sky.BOX
    q = np.stack(np.meshgrid(f, f, r, indexing="ij")) * unit
    size = np.sqrt((q**2).sum(0))
    hat = q / np.where(size > 0, size, 1.0)
    ball = lambda x: np.where(x > 1e-3, 3 * (np.sin(x) - x * np.cos(x)) / np.maximum(x, 1e-3) ** 3, 1.0)

    pixels, _, _ = sky.unions_pixels()
    d, _ = gaussian.edge_distance(pixels)
    deep = np.flatnonzero(d < -5.5)
    centres = np.stack(hp.pix2vec(sky.NSIDE, deep[:: max(1, len(deep) // n_centres)]), -1)
    rows, names, prior_all, growths = [], [], [], []
    for b, chi in enumerate((640.0 / sky.H, 1030.0 / sky.H)):
        growth = np.interp(chi, kern.chi, kern.d1)
        for v in centres:
            x0 = (chi * v + sky.BOX / 2) / (sky.BOX / sky.N)
            phase = np.exp(-2j * np.pi * (f[:, None, None] * x0[0] + f[None, :, None] * x0[1] + r[None, None] * x0[2]) / sky.N)
            east = np.cross([0, 0, 1.0], v)
            east /= np.linalg.norm(east)
            north = np.cross(v, east)
            e, n = np.tensordot(east, hat, 1), np.tensordot(north, hat, 1)
            for name, w in (("sphere 50", ball(size * 50 / sky.H)), ("sphere 100", ball(size * 100 / sky.H)), ("tide", e * n), ("tide 2", 0.5 * (e**2 - n**2))):
                rows.append((growth * np.fft.irfftn(field * phase * w, s=(sky.N,) * 3)).ravel().astype(np.float32))
                names.append((name.replace(" 2", ""), b))
                growths.append(growth)
    t = np.stack(rows)
    j = np.load(OUT / "rows_base.npy", mmap_mode="r")
    cov = np.load(OUT / "cov_base.npz")["cov"]
    n = len(cov) // 6
    scale = np.where(np.arange(6 * n) < 2 * n, 1 + sky.B1, 1.0)
    c = np.empty_like(cov)
    for a in range(0, 6 * n, 306):
        c[a : a + 306] = np.asarray(j[a : a + 306]) @ j.T
    c = c * np.outer(scale, scale) + cov
    cross = (t @ j.T).astype(np.float64) * scale
    prior = np.sum(t.astype(np.float64) ** 2, 1)
    var = prior - np.sum(cross * scipy.linalg.cho_solve(scipy.linalg.cho_factor(c), cross.T).T, 1)
    dk = np.gradient(np.log(k)) * k**3 * pk / (2 * np.pi**2)
    full = {"sphere 50": np.sum(dk * ball(k * 50 / sky.H) ** 2), "sphere 100": np.sum(dk * ball(k * 100 / sky.H) ** 2), "tide": np.sum(dk * np.exp(-((k * 5 / sky.H) ** 2))) / 15}
    rho = 2.775e11 * sky.H**2 * kern.cosmo.omega_m  # solar masses per Mpc^3
    report = {}
    for key in dict.fromkeys(names):
        s = np.array([x == key for x in names])
        growth = np.array(growths)[s][0]
        total = full[key[0]] * growth**2
        report[f"{key[0]}, lens bin {key[1] + 1}"] = row = dict(
            spread=np.sqrt(total), error=np.sqrt(total - prior[s].mean() + var[s].mean()), share=prior[s].mean() / total,
            r_resolved=np.sqrt(1 - var[s].mean() / prior[s].mean()), r_full=np.sqrt((prior[s] - var[s]).mean() / total))
        if key[0].startswith("sphere"):
            row["mean_mass"] = 4 / 3 * np.pi * (float(key[0].split()[1]) / sky.H) ** 3 * rho
        report[f"{key[0]}, lens bin {key[1] + 1}"] = {a: float(x) for a, x in row.items()}
        print(key, {a: float(f"{x:.3g}") for a, x in row.items()}, flush=True)
    (OUT / "prospects.json").write_text(json.dumps(report, indent=1))


main()
