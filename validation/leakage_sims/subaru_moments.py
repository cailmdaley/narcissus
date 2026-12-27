"""Add the colors inside Subaru g and z of the COSMOS2020 galaxies to the table of `deep_counts.py`.

    subaru_moments.py TABLE.npz FROSTZ.npz TEMPLATES.npz OUT.npz -j 16

FROSTZ is frostz's weights with ``b_ln_hsc_g``. TEMPLATES holds the spectra of the same templates: ``f_nu`` (template,
wavelength), ``wave_um``, and ``z_grid``. Each galaxy's ``b_ln = -<ln(wavelength / reference)>``, weighted by photons, is
the mean over the templates that fit its five colors without noise. OUT is TABLE with ``col_bln_hsc_g`` and
``col_bln_hsc_z``; its other columns stay as they are."""
import argparse
import tempfile
from pathlib import Path

import numpy as np
from shapepipe.modules.frostz_package.frostz import load_bundle

from narcissus.images.psf.chromatic import SUBARU_LAM_REF_NM, load_bandpass


def template_moments(f_nu, wave_um, z_grid, band):
    """``b_ln`` in Subaru ``band`` of every template at every redshift, ``(redshift, template)``."""
    lam, trans = load_bandpass(f"hsc2017-{band}")
    grid = np.linspace(lam[0], lam[-1], 1500)
    weight, x = np.interp(grid, lam, trans) * grid, -np.log(grid / SUBARU_LAM_REF_NM[band])
    out = np.empty((len(z_grid), len(f_nu)), np.float32)
    for i, z in enumerate(z_grid):
        photons = np.stack([np.interp(grid / (1 + z), wave_um * 1e3, s / wave_um**2) for s in f_nu]) * weight
        out[i] = photons @ x / photons.sum(1)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("table"), p.add_argument("frostz"), p.add_argument("templates"), p.add_argument("out")
    p.add_argument("-j", type=int, default=4, help="worker threads for frostz")
    a = p.parse_args()
    table, weights, t = (dict(np.load(f)) for f in (a.table, a.frostz, a.templates))
    own = {b: template_moments(t["f_nu"], t["wave_um"], t["z_grid"], b) for b in "gz"}
    k = t["z_grid"] < 1.5
    print(f"b_ln of the templates in g, z < 1.5, minus the weights': rms {np.std((own['g'] - weights['b_ln_hsc_g'])[k]):.5f}")
    with tempfile.TemporaryDirectory() as d:  # frostz averages b_ln over its templates, whichever band's it is
        np.savez(Path(d) / "z.npz", **weights | {"b_ln": own["z"]})
        frostz = load_bundle(str(Path(d) / "z.npz"))
    r = table["col_r"].astype(float)
    mags = np.column_stack([r + table["col_ur"], r + table["col_gr"], r, r - table["col_ri"], r - table["col_rz"]])
    flux = np.column_stack([10 ** (0.4 * (23.9 - mags)), np.zeros(len(r))])
    used = np.column_stack([np.ones((len(r), 5), bool), np.zeros(len(r), bool)])
    fit = frostz.fit(flux, 0.02 * flux, used, r, n_workers=a.j, backend="numba")
    new = {"col_bln_hsc_g": fit["B_LN_HSC_G"], "col_bln_hsc_z": fit["B_LN"]}
    np.savez(a.out, **table, **{c: np.asarray(v, np.float32) for c, v in new.items()})
    for lo, hi in ((18, 20), (20, 22), (22, 23), (23, 24), (24, 25)):
        q = (r > lo) & (r < hi)
        print(f"r = {lo} to {hi}: " + ", ".join(f"{c} mean {np.nanmean(v[q]):+.4f}, scatter {np.nanstd(v[q]):.4f}" for c, v in new.items()))
    print("without a finite value:", {c: int(np.sum(~np.isfinite(v))) for c, v in new.items()})
