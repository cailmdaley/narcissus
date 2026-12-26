"""Mean change of quasar magnitudes caused by the light of galaxies that follow a lens's matter.

For each survey we draw galaxies at the lens redshift from `galaxies.population` and offsets from the quasar, run
`observe.neighbor_light` on each pair, and sum with the number of galaxies that a column of matter adds:

    dm_b = L * int dn/(dM dchi dOmega) int d^2 theta  dm_b(galaxy, theta)

with L the excess comoving column in Mpc (57.9 Mpc at 1 Mpc from LSx galaxies above 10^10 solar masses, from the
magnification they cause). Galaxies trace matter with bias `BIAS`. Large color changes count as the clipped mean that
the measurement uses: outliers beyond 3.5 sigma are dropped. Writes `results/quasar_photometry_response.json`.

    python validation/quasar_photometry/response.py [n_pairs]
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import jax
import numpy as np
from scipy.stats import norm

from narcissus.galaxies import population
from narcissus.images.morphology import bulge_disk_parameters
from narcissus.observe import neighbor_light as nl

HERE = Path(__file__).parent
COLUMN, BIAS, M_MAX, D_MIN, D_MAX = 57.9, 1.2, 26.0, 0.05, 25.0
top = lambda a, b: (np.linspace(a, b, 200), np.ones(200))  # noqa: E731
BANDS = {
    "decam2014-g": "g", "decam2014-r": "r", "decam2014-z": "z", "sdss2010-g": "g", "sdss2010-r": "r",
    "sdss2010-i": "i", "sdss2010-z": "z",
}
CUSTOM = [top(3300, 6800), top(6300, 10500), top(28000, 38500)]  # BP, RP, W1: rectangles
SURVEYS = {  # typical seeing and 5 sigma point-source depths; assumed, not fitted
    "Legacy south": (nl.Photometry("model_fit", dict(g=1.3, r=1.2, z=1.1), dict(g=24.7, r=24.1, z=23.2)), [0, 1, 2], "legacy_grzW1", ("g", "z")),
    "Legacy north": (nl.Photometry("model_fit", dict(g=1.9, r=1.7, z=1.2), dict(g=24.2, r=23.7, z=23.3)), [0, 1, 2], "legacy_grzW1", ("g", "z")),
    "SDSS": (nl.Photometry("deblended", dict(g=1.4, r=1.3, i=1.25, z=1.3), dict(g=23.1, r=22.7, i=22.2, z=20.7)), [3, 4, 5, 6], "sdss_griz", ("g", "i")),
    "Gaia": (nl.Photometry("window", dict(bp=0.4, rp=0.4), dict(bp=21, rp=21), "rp"), [7, 8], "gaia_bprpG", ("bp", "rp")),
}
WAVELENGTH = dict(Legacy=dict(g=0.477, r=0.638, z=0.918, W1=3.368), SDSS=dict(g=0.468, r=0.616, i=0.748, z=0.893), Gaia=dict(bp=0.504, rp=0.762, G=0.622))
SIGMA_COLOR = 0.20  # robust scatter of quasar colors at fixed redshift, mag


def color_ratio(survey: str, a: str, b: str, z_lens: float = 0.256) -> float:
    """Color change per unit A_V at the lens, SMC-like."""
    lam = WAVELENGTH[survey.split()[0]]
    return (0.55 * (1 + z_lens) / lam[a]) ** 1.25 - (0.55 * (1 + z_lens) / lam[b]) ** 1.25


def clipped(dc: np.ndarray, sigma: float = SIGMA_COLOR, clip: float = 3.5) -> np.ndarray:
    """Mean color residual of quasars shifted by `dc`, when residuals beyond `clip` sigma are dropped."""
    a, b = -clip - dc / sigma, clip - dc / sigma
    return dc * (norm.cdf(b) - norm.cdf(a)) + sigma * (norm.pdf(a) - norm.pdf(b))


def galaxies(z_lens: float, n: int, rng: np.random.Generator):
    """`n` galaxies at `z_lens`, bright ones drawn more often, with the number per arcsec^2 per comoving Mpc each stands for."""
    tab = population.sed_tables([*BANDS, *CUSTOM], z_max=0.6)
    par = population.default_params().galaxies
    nz = np.asarray(population.galaxy_nz(par, tab, mag_limit=M_MAX, band="decam2014-r"))
    i = int(np.argmin(abs(np.asarray(tab.z) - z_lens)))
    pool = 60000
    pop = (rng.random(pool) < nz[1, i] / nz[:, i].sum()).astype(int)
    g = population.sample_galaxy_properties(par, tab, np.full(pool, z_lens), pop, jax.random.key(int(rng.integers(2**31))), mag_limit=M_MAX, band="decam2014-r")
    flux = np.asarray(g.flux)
    p = flux[:, 1] ** 0.7
    p /= p.sum()
    j = rng.choice(pool, n, p=p)
    dz_dchi = 67.6 * np.sqrt(0.31 * (1 + z_lens) ** 3 + 0.69) / 299792.458
    weight = nz[:, i].sum() / 3600 * dz_dchi / (pool * p[j]) / n
    e = np.hypot(np.asarray(g.e1), np.asarray(g.e2))[j]
    q, pa = (1 - e) / (1 + e), np.degrees(0.5 * np.arctan2(np.asarray(g.e2)[j], np.asarray(g.e1)[j]))
    shape = bulge_disk_parameters(np.asarray(g.hlr)[j], np.asarray(g.sersic_n)[j], q, pa)
    return flux[j], shape, weight


OFFSET = dict(g=0.55, r=0.0, i=-0.20, z=-0.35, bp=0.4, rp=-0.15)  # bulge minus disk color relative to r, mag


def run(name: str, n: int, z_lens: float = 0.256, seed: int = 1, column: float = COLUMN, bias: float = BIAS) -> dict:
    phot, cols, qkey, (a, b) = SURVEYS[name]
    rng = np.random.default_rng(seed)
    flux, s, w = galaxies(z_lens, n, rng)
    mags = np.load(HERE / "quasar_magnitudes.npz")[qkey]
    qm = mags[rng.integers(len(mags), size=n)]
    # Offsets: half uniform on the sky inside D_MAX, half uniform in log distance.
    u = rng.random(n)
    d = np.where(rng.random(n) < 0.3, D_MAX * np.sqrt(u), D_MIN * (D_MAX / D_MIN) ** u)
    pdf = 0.3 * 2 * d / D_MAX**2 + 0.7 / (d * np.log(D_MAX / D_MIN))
    w = w * 2 * np.pi * d / pdf * column * bias
    t = rng.random(n) * 2 * np.pi
    bands = list(phot.fwhm)
    dm, keep = np.zeros((n, len(bands))), np.ones(n, bool)
    raw = np.zeros((n, len(bands)))
    for k in range(n):
        fr = s["bulge_frac_r"][k]
        bt = {x: fr * 10 ** (-0.4 * OFFSET[x]) / (fr * 10 ** (-0.4 * OFFSET[x]) + 1 - fr) for x in bands}
        f = {x: float(flux[k, c]) for x, c in zip(bands, cols)}
        gal = nl.Neighbor({x: f[x] * bt[x] for x in bands}, {x: f[x] * (1 - bt[x]) for x in bands},
                          float(max(s["bulge_hlr"][k], 0.03)), float(max(s["disk_hlr"][k], 0.05)), float(s["bulge_n"][k]), float(s["disk_n"][k]),
                          (float(s["bulge_e1"][k]), float(s["bulge_e2"][k])), (float(s["disk_e1"][k]), float(s["disk_e2"][k])))
        q = {x: 10 ** (0.4 * (22.5 - qm[k, i])) for i, x in enumerate(bands)}
        out, keep[k] = nl.neighbor_flux(q, gal, (d[k] * np.cos(t[k]), d[k] * np.sin(t[k])), phot)
        raw[k] = [out[x] - q[x] for x in bands]
        dm[k] = [-2.5 * np.log10(max(out[x] / q[x], 1e-3)) for x in bands]
    ia, ib = bands.index(a), bands.index(b)
    ratio = color_ratio(name, a, b, z_lens)
    dc = dm[:, ia] - dm[:, ib]
    est = lambda v: (1000 * (w * v).sum(), 1000 * np.sqrt(((w * v) ** 2).sum()))  # noqa: E731
    col, err = est(clipped(dc) * keep)
    return dict(
        z_lens=z_lens, n=n, color=f"{a}-{b}", per_av=ratio, fake_av=col / ratio, fake_av_err=err / ratio,
        fake_av_no_clip=est(dc * keep)[0] / ratio, fake_av_keep_extended=est(clipped(dc))[0] / ratio,
        band_mmag={x: est(np.where(abs(dm[:, i]) < 0.8, dm[:, i], 0) * keep) for i, x in enumerate(bands)},
        band_flux_nmgy={x: est(raw[:, i] * keep)[0] / 1000 for i, x in enumerate(bands)},
        lost_fraction=float((w * ~keep).sum()),
    )


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 4000
    out = {}
    for name in SURVEYS:
        out[name] = [run(name, n)] + [run(name, n // 2, z) for z in (0.15, 0.33)]
        r = out[name][0]
        print(f"{name:13s} fake A_V {r['fake_av']:+.4f} +- {r['fake_av_err']:.4f} mmag; no clip {r['fake_av_no_clip']:+.4f}, extended kept {r['fake_av_keep_extended']:+.4f}; bands "
              + ", ".join(f"{k} {v[0]:+.3f}({v[1]:.3f})" for k, v in r["band_mmag"].items()) + f"; z 0.15/0.33 {out[name][1]['fake_av']:+.3f} {out[name][2]['fake_av']:+.3f}; lost {r['lost_fraction']:.1e}", flush=True)
    (HERE.parent / "results" / "quasar_photometry_response.json").write_text(json.dumps(out, indent=1))
