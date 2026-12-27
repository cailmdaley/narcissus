"""Collect the catalogues of a block drawn one redshift slice at a time, with true redshifts attached.

    slice_catalogues.py BLOCK.json TRUTH.npz OUT CATALOGUES -j 12 [--arms z1p z1m]

Writes CATALOGUES/<tile>/<arm>.parquet. A row is one object ShapePipe detected on one metacalibrated
image (`image`: noshear, 1p, 1m, 2p, 2m), with that image's own position, shape, size, S/N and flags;
nothing is matched across images and nothing is cut. `tile_row` is the object detected on the tile itself
that the row belongs to, and `tile_ra`, `tile_dec`, `tile_flux` and `tile_flux_err` are its position and
brightness: the pipeline takes an object's colors, hence its photometric redshift, from there. Three true redshifts come from the galaxies
within 1 arcsec, at the positions they were drawn at in that arm: `z_brightest`, `z_nearest` and
`z_flux` (weighted by flux). They are NaN where there is none. The same with `_unsheared` use the
positions before any shear. `sep_slice0` to `sep_slice5` are the distances to the nearest galaxy of each
slice, before any shear. `star_sep` is the distance in arcsec
to the nearest true star and `star_mag` its magnitude."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.spatial import cKDTree

from narcissus.images.five_band.draw_r import arms_of
from narcissus.measure.shapepipe import split_images
from sp_validation.zslice_blending import match_truth
from narcissus.images.five_band.truth import N_SLICES, tangent_plane

IMAGES = ("noshear", "1p", "1m", "2p", "2m")
RADIUS = 1.0  # arcsec
PER_IMAGE = dict(ra="RA", dec="DEC", g1="G1", g2="G2", g1_err="G1_ERR", g2_err="G2_ERR", T="T", T_err="T_ERR", T_psf_reconv="T_PSF_RECONV",
                 flux="FLUX", flux_err="FLUX_ERR", s2n="SNR", flags="FLAGS", detection_nu="DET_NU", detection_status="DET_STATUS")
PER_TILE_ROW = dict(psf_g1="NGMIX_G1_PSF_ORIG_NOSHEAR", psf_g2="NGMIX_G2_PSF_ORIG_NOSHEAR", psf_T="NGMIX_T_PSF_ORIG_NOSHEAR", n_epoch="NGMIX_N_EPOCH",
                    slot="NGMIX_SLOT", tile_row="NUMBER", unique="TILE_UNIQUE_ID", flags_tile="FLAGS",
                    tile_ra="XWIN_WORLD", tile_dec="YWIN_WORLD", tile_flux="FLUX_AUTO", tile_flux_err="FLUXERR_AUTO")


def stacked(path):
    """The five images of a ShapePipe catalogue, one after the other, each with the rows it detected."""
    needed = (
        {f"NGMIX_{v}_{img.upper()}" for v in PER_IMAGE.values() for img in IMAGES}
        | {f"NGMIX_DETECTED_{img.upper()}" for img in IMAGES}
        | set(PER_TILE_ROW.values())
        | {"NGMIX_SLOT"}
    )
    with h5py.File(path) as f:
        raw = {k: f[k][:] for k in needed if k in f}
    for alias, col in PER_TILE_ROW.items():
        raw[alias] = raw[col]
    by_image = split_images(raw)
    parts = []
    for number, image in enumerate(IMAGES):
        cat = by_image[image]
        part = {k: cat[f"NGMIX_{v}"] for k, v in PER_IMAGE.items()}
        part |= {k: cat[k] for k in PER_TILE_ROW}
        parts.append(part | dict(image=np.full(len(cat["tile_row"]), number, np.int8)))
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def drawn_positions(truth, arm):
    """Where one arm's galaxies were drawn, in tangent-plane arcsec."""
    layers, arms = arms_of(truth, [arm])
    x, y = truth["gal_X0"].astype(float), truth["gal_Y0"].astype(float)
    for (cx, cy, *_), part in (layers[name] for name in arms[arm][0]):
        on = slice(None) if part is None else truth["gal_SLICE"] == part
        x[on], y[on] = truth[f"gal_{cx}"][on], truth[f"gal_{cy}"][on]
    return np.column_stack([x, y])


def redshifts(det_ra, det_dec, at, plane, xy, mag, z):
    """Redshift of the brightest and the nearest galaxy within `RADIUS` of each point, and the flux-weighted mean."""
    truth_ra, truth_dec = plane.all_pix2world(xy / 3600.0, 0).T
    m = match_truth(det_ra, det_dec, truth_ra, truth_dec, z, 10.0 ** (-0.4 * (mag - 25.0)), max_radius_arcsec=RADIUS)
    b, n = m["brightest_idx"], m["nearest_idx"]
    return dict(
        z_brightest=m["z_brightest"].astype("f4"),
        z_nearest=m["z_nearest"].astype("f4"),
        z_flux=m["z_flux_weighted"].astype("f4"),
        mag_brightest=np.where(b >= 0, mag[b], np.nan).astype("f4"),
        sep_brightest=np.where(b >= 0, np.hypot(*(at - xy[b]).T), np.nan).astype("f4"),
        sep_nearest=np.where(n >= 0, np.hypot(*(at - xy[n]).T), np.nan).astype("f4"),
    )


def collect(task):
    truth_path, out, catalogues, tile, arm = task
    truth = dict(np.load(truth_path))
    cat = stacked(out / f"runs/{arm}/products/tiles/{tile[:2]}/{tile}/final_cat-{tile}.hdf5")
    plane = tangent_plane(*truth["centre"])
    at = plane.all_world2pix(np.column_stack([cat["ra"], cat["dec"]]), 0) * 3600
    cat |= redshifts(cat["ra"], cat["dec"], at, plane, drawn_positions(truth, arm), truth["gal_MAG"], truth["gal_Z"])
    unsheared = np.column_stack([truth["gal_X0"], truth["gal_Y0"]]).astype(float)
    cat |= {f"{k}_unsheared": v for k, v in redshifts(cat["ra"], cat["dec"], at, plane, unsheared, truth["gal_MAG"], truth["gal_Z"]).items() if k[0] == "z"}
    cat |= {f"sep_slice{s}": cKDTree(unsheared[truth["gal_SLICE"] == s]).query(at)[0] for s in range(N_SLICES)}
    sep, k = cKDTree(np.column_stack([truth["star_X"], truth["star_Y"]])).query(at)
    cat |= dict(star_sep=sep.astype("f4"), star_mag=truth["star_MAG"][k].astype("f4"))
    path = catalogues / tile / f"{arm}.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table({k: v if k.endswith(("ra", "dec")) or v.dtype.kind in "iu" else v.astype("f4") for k, v in cat.items()}), tmp := path.with_suffix(".tmp"))
    tmp.rename(path)
    return tile, arm, len(at), float(np.isfinite(cat["z_brightest"]).mean())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("block"), p.add_argument("truth"), p.add_argument("out", type=Path), p.add_argument("catalogues", type=Path)
    p.add_argument("-j", type=int, default=12)
    p.add_argument("--arms", nargs="+", help="only these")
    a = p.parse_args()
    arms = arms_of(np.load(a.truth), a.arms)[1]
    with ProcessPoolExecutor(a.j) as pool:
        for row in pool.map(collect, [(a.truth, a.out, a.catalogues, t, arm) for t in json.load(open(a.block))["tiles"] for arm in arms]):
            print("%s %s: %d rows, %.4f with a true galaxy within 1 arcsec" % row, flush=True)
