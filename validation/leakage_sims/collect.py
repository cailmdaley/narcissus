"""One file with everything the analysis needs from the four arms of a block.

    collect.py BLOCK.json OUT/every_star -j 64

Reads the runs of one choice of the galaxies' PSF (`shapepipe_runs.py`) and OUT/truepsf, and writes
OUT/every_star/catalog.h5 with three groups per arm:

- `catalog`: ShapePipe's tile catalogs, one after the other, with the columns used here.
- `objects`: one row per object and exposure, with its row in `catalog`, chip, 1-based pixels, and weight.
- `stars`: one row per held-out star, with ShapePipe's moments of the star and of the model.

`objects` and `stars` carry (g1, g2, T) in the sky frame of the PSF the images were drawn with
(`true`), of ShapePipe's fit to every star (`fit`), and of its fit without the held-out stars
(`fit_heldout`); the attribute `galaxies` names the one galaxies got. All three are adaptive moments
of noiseless 51-pixel stamps. An exposure whose PSF model fails ShapePipe's gates is left out, as it is
for the galaxies."""
import argparse
import glob
import json
import os
import tarfile
import tempfile
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import current_process, get_context
from pathlib import Path

os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")

import galsim
import h5py
import numpy as np
import yaml
from astropy.wcs import WCS

from block import K, NX, NY, chip_header
from draw import true_psf
from truth import ARMS

SIDE, BATCH = 51, 128


TYPES = ("NOSHEAR", "1P", "1M", "2P", "2M")
COLUMNS = ["XWIN_WORLD", "YWIN_WORLD", "TILE_ID", "NUMBER", "FLAGS", "MAG_AUTO", "NGMIX_MCAL_FLAGS", "NGMIX_N_EPOCH", "NGMIX_NEIGHBOUR_FLAG",
           "NGMIX_G1_ERR_NOSHEAR", "NGMIX_G2_ERR_NOSHEAR", *(f"NGMIX_{q}_PSF_ORIG_NOSHEAR" for q in ("G1", "G2", "T")),
           *(f"NGMIX_{q}_{t}" for q in ("G1", "G2", "T", "T_PSF_RECONV", "SNR", "FLUX", "FLAGS") for t in TYPES)]


def catalog(out, arm):
    """The arm's tile catalogs, concatenated."""
    parts = []
    for path in sorted(glob.glob(f"{out}/runs/{arm}/products/tiles/*/*/final_cat-*.hdf5")):
        with h5py.File(path) as h:
            found = {}
            h.visititems(lambda n, o: found.__setitem__(n.split("/")[-1], o) if isinstance(o, h5py.Dataset) else None)
            parts.append({k: found[k][:] for k in COLUMNS})
    return {k: np.concatenate([p[k] for p in parts]) for k in COLUMNS}


def true_stamps(psf, ccd, header, x, y):
    """Noiseless stamps of the PSF the images were drawn with, centered, at 1-based pixels."""
    from narcissus.images.fast_jax import psf_basis_coefficients, psf_basis_kspace, render_batch_psf_basis

    middle = galsim.GSFitsWCS(header=header).local(galsim.PositionD(NX / 2, NY / 2)).getMatrix()
    basis = psf["basis"][ccd].astype(np.float32)
    coef = psf_basis_coefficients(basis.sum((1, 2)), *true_psf(psf, ccd, x, y)).astype(np.float32)
    basis_k = psf_basis_kspace(basis, middle, 128)
    one, zero = np.ones(BATCH, np.float32), np.zeros(BATCH, np.float32)
    out = [np.asarray(render_batch_psf_basis(one, zero, zero, coef[np.resize(np.arange(k, min(k + BATCH, len(x))), BATCH)], basis_k,
                                             None, None, nx=SIDE, ny=SIDE, fft_size=128)) for k in range(0, len(x), BATCH)]
    return np.concatenate(out)[: len(x)] if len(x) else np.zeros((0, SIDE, SIDE))


def moments(stamps, wcs, x, y):
    """Adaptive moments (g1, g2, T [arcsec^2]) in the sky frame; NaN where they fail."""
    out = np.full((len(stamps), 3), np.nan)
    for i, s in enumerate(stamps):
        local = wcs.local(galsim.PositionD(float(x[i]), float(y[i])))
        m = galsim.hsm.FindAdaptiveMom(galsim.Image(np.ascontiguousarray(s, dtype=float), wcs=local), strict=False, use_sky_coords=True)
        if not m.error_message:
            out[i] = m.observed_shape.g1, m.observed_shape.g2, 2 * m.moments_sigma**2
    return out


def chip(task):
    """Every arm's objects and held-out stars on one chip."""
    from shapepipe.modules.psfex_interp_package.psfex_interp import evaluate_psfex

    exp, ccd, rms, out = task
    psf = dict(np.load(out.parent / f"truepsf/{exp}.npz"))
    header = chip_header(np.load(f"{K}/kit/exp/{exp}.npz")["heads"][ccd + 1])
    sky, wcs = WCS(header), galsim.GSFitsWCS(header=header)
    corners = sky.all_pix2world([[1, 1], [NX, 1], [1, NY], [NX, NY]], 1)
    lo, hi = corners.min(0) - 0.01, corners.max(0) + 0.01
    rows = {}
    for arm in ARMS:
        world = POSITIONS[arm]
        i = np.flatnonzero((world > lo).all(1) & (world < hi).all(1))
        x, y = sky.all_world2pix(world[i], 1).T
        on = (x > 0.5) & (x < NX + 0.5) & (y > 0.5) & (y < NY + 0.5)
        with h5py.File(glob.glob(f"{out}/runs/{arm}/products/full_starcat_*.hdf5")[0]) as h:
            star = h[f"exposures/{exp}"][:]
        star = star[star["CCD_NB"] == ccd]
        x, y = np.r_[x[on], star["X"]], np.r_[y[on], star["Y"]]
        n = int(on.sum())
        with tarfile.open(glob.glob(f"{out}/runs/{arm}/products/exp/*/{exp}/psf/{exp}.tar")[0]) as tar:
            names = [m for m in tar.getnames() if m.endswith(f"-{exp}-{ccd}.psf")]
            if not names:
                continue
            with tempfile.NamedTemporaryFile(suffix=f"-{exp}-{ccd}.psf") as f:
                f.write(tar.extractfile(names[0]).read())
                f.flush()
                at = np.stack([x, y], 1)
                fit = [evaluate_psfex(f.name, at, star_thresh=22, chi2_thresh=2, reserve_verdict=True, held_out=h, offsets=at - np.round(at))
                       for h in (False, True)]
        if isinstance(fit[0], str):
            continue
        shapes = dict(true=moments(true_stamps(psf, ccd, header, x, y), wcs, x, y), fit=moments(fit[0], wcs, x, y), fit_heldout=moments(fit[1], wcs, x, y))
        common = dict(exposure=np.full(len(x), int(exp)), ccd=np.full(len(x), ccd), x=x, y=y, weight=np.full(len(x), 1 / (rms * header["FSCALE"]) ** 2), **shapes)
        rows[arm, "objects"] = dict({k: v[:n] for k, v in common.items()}, row=i[on])
        names = ("RA", "DEC", "MAG", "SNR", "HSM_FLAG_STAR", "HSM_FLAG_PSF", "HSM_G1_STAR", "HSM_G2_STAR", "HSM_T_STAR", "HSM_G1_PSF", "HSM_G2_PSF", "HSM_T_PSF")
        rows[arm, "stars"] = dict({k: v[n:] for k, v in common.items()}, **{k: star[k] for k in names})
    return rows


def start_worker(positions):
    """Pin a worker to one core, which also keeps XLA from opening a thread per core of the node in each."""
    global POSITIONS
    cores = sorted(os.sched_getaffinity(0))
    os.sched_setaffinity(0, {cores[current_process()._identity[0] % len(cores)]})
    POSITIONS = positions


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("block"), p.add_argument("out", type=Path)
    p.add_argument("-j", type=int, default=os.cpu_count())
    a = p.parse_args()
    cfg = json.load(open(a.block))
    cats = {arm: catalog(a.out, arm) for arm in ARMS}
    where = {arm: np.stack([c["XWIN_WORLD"], c["YWIN_WORLD"]], 1) for arm, c in cats.items()}
    with ProcessPoolExecutor(a.j, mp_context=get_context("spawn"), initializer=start_worker, initargs=(where,)) as pool:
        parts = list(pool.map(chip, [(e, c, cfg["rms"][e][c], a.out) for e in cfg["rms"] for c in range(40)]))
    held_out = yaml.safe_load(open(a.out / "r0p.yaml")).get("psf_galaxies_held_out", False)
    with h5py.File(a.out / "catalog.h5", "w") as h:
        h.attrs["galaxies"] = "fit_heldout" if held_out else "fit"
        for arm in ARMS:
            groups = {"catalog": [cats[arm]], **{kind: [r[arm, kind] for r in parts if (arm, kind) in r] for kind in ("objects", "stars")}}
            for name, group in groups.items():
                for k in group[0]:
                    v = np.concatenate([g[k] for g in group])
                    exact = v.dtype.kind != "f" or k in ("XWIN_WORLD", "YWIN_WORLD", "TILE_ID", "RA", "DEC")
                    h.create_dataset(f"{arm}/{name}/{k}", data=v if exact else v.astype("f4"), compression="lzf", shuffle=True)
            print(arm, len(h[f"{arm}/objects/x"]), "object exposures of", len(where[arm]), "objects;", len(h[f"{arm}/stars/x"]), "held-out stars")
