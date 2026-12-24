"""Run ShapePipe on tiles Narcissus draws with a known shear, through `narcissus.observe.pixels`.

    validate_shapepipe.py draw OUT IMAGES --shear 0.025 --shapepipe REPO --cores 24   # and with -0.025
    PYTHONPATH=sp_validation/src validate_shapepipe.py shear OUT_PLUS OUT_MINUS

`draw` simulates UNIONS tile 183.277 on Candide: the real headers, sky noise and PSFEx models of its
five exposures, SKiLLS galaxies brighter than r = 25.5 on the tile, and stars on all forty chips. It
calls `observe` with `cond["measure"] = "shapepipe"` and keeps the images in IMAGES. ShapePipe's
products, its `final_cat` among them, are in OUT. The two signs of the shear share galaxies, stars and noise.

Galaxies within 2.5 arcsec of one another are sheared as one group, positions included, about the
group's centre: blends feel the whole shear, and no galaxy moves to other noise.

`shear` compares the calibrated shear of the pair with the input. The galaxies are those the survey uses:
the cuts and weights of sp_validation's `mask_per_image_detection_im_sim.yaml`, through `sp_validation.response`.
It runs in sp_validation's environment, without Narcissus. Its errors are jackknifed over sky patches that the
two simulations share."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time

import numpy as np

KIT = Path(os.environ.get("K", "/n17data/cdaley/scratch/psf-leakage-sims"))
TILE = "183.277"
BAND = "cfis_megacam_r"
R_MAX, HALF_TILE = 25.5, 0.27 * 3600
# ShapePipe's settings: the PSF fitted to stars, detection on each metacalibrated image.
CONFIG = dict(
    machine="candide", psf_model="psfex", tile_detection="sextractor", native_detection_cols=True,
    ngmix_backend="numba", metacal_noise="fusion",
)


def survey():
    """The tile's observing conditions, from the real exposures' headers, sky rms and PSFEx models."""
    from astropy.io import fits
    from astropy.wcs import WCS

    from leakage_sims.block import FAINT_LIGHT
    from narcissus.contracts import ExposureMetadata, ExposureTable, Spin2Convention
    from narcissus.survey.surveys import unions_conditions as uc

    block = json.loads((KIT / "blocks/trial.json").read_text())
    exposures, rows, models = block["tile_exposures"][TILE], [], {}
    for exp in exposures:
        kit = np.load(KIT / f"kit/exp/{exp}.npz")
        for ccd in range(uc.N_CCD):
            raw = fits.Header.fromstring(str(kit["heads"][ccd + 1]))
            hdr = uc.trim_megacam_header(raw)
            ra_min, ra_max, dec_min, dec_max = uc._sky_bbox_from_wcs(WCS(hdr), uc.CCD_NX, uc.CCD_NY)
            rows.append(dict(
                exp_id=int(exp), ccd_id=ccd, band=BAND, ra_min=ra_min, ra_max=ra_max, dec_min=dec_min, dec_max=dec_max,
                wcs_header=hdr.tostring(sep="\n", endcard=False, padding=False), naxis1=uc.CCD_NX, naxis2=uc.CCD_NY,
                pixel_scale=uc._wcs_pixel_scale_arcsec(hdr), trim_offset_x=-float(uc.OVERSCAN_X), trim_offset_y=0.0,
                zeropoint=hdr["PHOTZP"], exptime=hdr["EXPTIME"], sky_bg=0.0, noise_var=(block["rms"][exp][ccd] / FAINT_LIGHT) ** 2,
                gain=uc.GAIN, blank_sky_var_ratio=1.0, saturation_adu=uc.UNIONS_SATURATION_ADU, airmass=hdr["AIRMASS"],
                zenith_pa=0.0, mjd=hdr["MJD-OBS"], mask_flags=0, image_path="", weight_path="", mask_path="",
                noise_corr_path="",
            ))
            if f"psf{ccd}" in kit.files and kit[f"psf{ccd}"].size:
                models[int(exp), ccd] = uc.PsfExModel.from_hdul(fits.HDUList.fromstring(kit[f"psf{ccd}"].tobytes()))
    table = ExposureTable.from_columns(
        {k: [r[k] for r in rows] for k in rows[0]}, metadata=ExposureMetadata(spin2=Spin2Convention.IAU, survey="unions_cfis"),
    )
    # A chip whose model is unusable takes the nearest usable chip's.
    psf = uc.PsfExField(exposures=table, models=models, nearest_usable=True)
    header = fits.Header.fromstring((KIT / f"kit/dark/inputs/tiles/CFIS.{TILE}.r.fits").read_bytes().decode("latin1"))
    return uc.UnionsTileConditions(
        tile_id=TILE, instrument=None, exposures=table, psf_true=psf, psf_model=psf,
        tile_header=header.tostring(sep="\n", endcard=False, padding=False), tile_naxis1=header["NAXIS1"],
        tile_naxis2=header["NAXIS2"], tile_center=(header["CRVAL1"], header["CRVAL2"]), exposure_ids=tuple(map(int, exposures)),
    )


def truth(tile_center, shear: float):
    """Galaxies on the tile with ``gamma1 = shear``, and stars on every exposure."""
    from astropy.wcs import WCS
    import galsim

    from narcissus.contracts import MorphType, ObjectType
    from narcissus.images.pairing import friends_of_friends

    t = dict(np.load(KIT / "kit/trial/truth-trial.npz"))
    plane = WCS(naxis=2)  # x toward West, y toward North, arcsec / 3600
    plane.wcs.ctype, plane.wcs.crval, plane.wcs.crpix, plane.wcs.cdelt = ["RA---TAN", "DEC--TAN"], t["centre"], [1, 1], [-1, 1]
    x0, y0 = plane.all_world2pix([tile_center], 0)[0] * 3600
    g = {k: t[f"gal_{k}"].astype(float) for k in ("X0", "Y0", "MAG", "Z", "HLR", "N", "G1", "G2")}
    keep = (g["MAG"] < R_MAX) & (np.abs(g["X0"] - x0) < HALF_TILE) & (np.abs(g["Y0"] - y0) < HALF_TILE)
    g = {k: v[keep] for k, v in g.items()}

    group = friends_of_friends(g["X0"], g["Y0"], 2.5, anchor=g["MAG"] < 24.5)
    flux = 10 ** (-0.4 * g["MAG"])
    xy = np.stack([g["X0"], g["Y0"]])
    centre = (np.stack([np.bincount(group, flux * v) for v in xy]) / np.bincount(group, flux))[:, group]
    x, y = centre + galsim.Shear(g1=shear, g2=0).getMatrix() / np.sqrt(1 - shear**2) @ (xy - centre)

    n, m = len(x), len(t["star_X"])
    ra, dec = plane.all_pix2world(np.stack([np.append(x, t["star_X"]), np.append(y, t["star_Y"])], 1) / 3600, 0).T
    stars = lambda gal, star: np.append(gal, np.full(m, star))
    return dict(
        ra=ra, dec=dec, mag=np.append(g["MAG"], t["star_MAG"]), z_true=stars(g["Z"], 0.0),
        hlr=stars(g["HLR"], 0.0), sersic_n=stars(np.clip(g["N"], 0.3, 6.2), 1.0),
        e_int=np.stack([stars(g["G1"], 0.0), stars(g["G2"], 0.0)], 1),
        gamma=np.stack([stars(np.full(n, shear), 0.0), np.zeros(n + m)], 1),
        object_type=stars(np.full(n, int(ObjectType.GALAXY)), int(ObjectType.STAR)),
        morph_type=stars(np.full(n, int(MorphType.SERSIC)), int(MorphType.POINT)),
    )


def draw(out: Path, images: Path, shear: float, shapepipe: Path, swarp: str, cores: int):
    from narcissus.observe.pixels import observe

    start = time.time()
    cond = survey()
    c = truth(cond.tile_center, shear)
    print(f"{(c['object_type'] == 0).sum()} galaxies, {len(c['ra'])} objects", flush=True)
    seen = observe(c, dict(
        survey=cond, band=BAND, bg="synthetic", coadd="swarp", swarp_bin=swarp, nthreads=cores, images_dir=images, measure="shapepipe",
        shapepipe=dict(repo=shapepipe, config=CONFIG, outdir=out),
    ), seed=1)
    del seen["measured"]
    np.savez(out / "observed.npz", **seen, **{f"truth_{k}": v for k, v in c.items()})
    print(f"done in {(time.time() - start) / 60:.0f} minutes", flush=True)


def shear(plus: Path, minus: Path, g: float, patches: int = 7):
    import h5py
    from sp_validation import response
    from sp_validation.sample import pipeline
    import yaml

    selection = yaml.safe_load((response.ROOT / "config/calibration/mask_per_image_detection_im_sim.yaml").read_text())
    weighting = response.Weighting.from_config(selection["metacal"])

    def sums(run: Path):
        """One simulation's sums per patch, each image with its own rows, cuts and weights."""
        with h5py.File(run / f"products/tiles/{TILE[:2]}/{TILE}/final_cat-{TILE}.hdf5") as f:
            rows = {k: f[k][:] for k in {*pipeline.source_columns(selection, f), "XWIN_WORLD", "YWIN_WORLD"}}
        # Equal squares fixed on the sky, so that both simulations have the same patches.
        centre = (138.0881853, 48.5)
        i, j = (np.clip(((v / 0.5 + 0.5) * patches).astype(int), 0, patches - 1)
                for v in ((rows["XWIN_WORLD"] - centre[0]) * np.cos(np.radians(centre[1])), rows["YWIN_WORLD"] - centre[1]))
        _, kept = pipeline.preselect(rows, selection, [TILE])
        return weighting.accumulate(rows, preselection=kept[-1], groups=i * patches + j, labels=np.arange(patches**2))

    pair, table = (sums(plus), sums(minus)), weighting.fixed
    for name, s, sign in zip(("plus", "minus"), pair, (1, -1)):
        r, (_, deleted, _) = response.estimate(s, table), response.jackknife(s, table)
        err = np.sqrt((patches**2 - 1) * deleted["c_g"].var(0))
        print(f"{name:5s} selected on each image: {r['counts']}, response {r['R'].round(4).tolist()}")
        print(f"      g1 = {r['c_g'][0]:+.5f} +- {err[0]:.5f} (input {sign * g:+.3f}), g2 = {r['c_g'][1]:+.5f} +- {err[1]:.5f}")
    bias, (_, _, cov) = response.shear_bias({0: pair}, g, table), response.shear_bias_jackknife({0: pair}, g, table)
    print(f"pair  m = {bias['m1']:+.4f} +- {cov[0, 0] ** 0.5:.4f}, c = {bias['c1']:+.5f} +- {cov[1, 1] ** 0.5:.5f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="do", required=True)
    d = sub.add_parser("draw")
    d.add_argument("out", type=Path), d.add_argument("images", type=Path)
    d.add_argument("--shear", type=float, required=True), d.add_argument("--shapepipe", type=Path, required=True)
    d.add_argument("--swarp", default="swarp")
    d.add_argument("--cores", type=int, default=1)
    s = sub.add_parser("shear")
    s.add_argument("plus", type=Path), s.add_argument("minus", type=Path), s.add_argument("--shear", dest="g", type=float, default=0.025)
    a = vars(p.parse_args())
    {"draw": draw, "shear": shear}[a.pop("do")](**a)
