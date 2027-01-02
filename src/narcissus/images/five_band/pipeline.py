"""End-to-end five-band UNIONS block forward model composing truth, bright stars, r, coadds, HSC PSFs, and Gaia."""

from __future__ import annotations

import json
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from astropy.io import fits

from narcissus.images.five_band.bright_stars import build_bright_stars
from narcissus.images.five_band.draw_coadd import draw_coadd_bands
from narcissus.images.five_band.draw_r import draw_r_band
from narcissus.images.five_band.hsc_psf import attach_hsc_psf_in_place, axes
from narcissus.images.five_band.truth import build_truth, sky_centre, resolve_counts_path
from narcissus.survey.surveys.stars import write_gaia_dr4_from_truth, write_gaia_from_truth

# mas, rms per axis, in g, r, z: a chip of an r exposure, a whole coadd in g and z. The PSF of u and i is
# stacked on the donor's stars at their r positions, so it holds that tile's own offset.
# @sc [decision:images_and_psf.position_errors]
POSITION_ERRORS_GRZ = (9.0, 6.0, 28.0)
POSITION_ERRORS = dict(zip("grz", POSITION_ERRORS_GRZ))


def dust_of_donor(dust_map: str | Path, donor: str, centre: Sequence[float], out: str | Path, *, nside: int = 512, reach: float = 4.0) -> Path:
    """The dust around tile ``donor`` moved to ``centre``: a HEALPix map of E(B-V) for ShapePipe, NaN beyond ``reach`` degrees."""
    import hpgeom
    from shapepipe.modules.tractor_package.tile import lookup_ebv

    column, row = map(int, donor.split("."))
    dec = row / 2 - 90
    at = [fits.Header([("CRVAL1", a), ("CRVAL2", d)]) for a, d in ((column / 2 / np.cos(np.radians(dec)), dec), centre)]
    ebv = np.full(12 * nside**2, np.nan, np.float32)
    near = hpgeom.query_circle(nside, *centre, reach, nest=False)
    a, d = np.radians(hpgeom.pixel_to_angle(nside, near, nest=False))
    x, y, z = axes(at[0]) @ axes(at[1]).T @ np.stack([np.cos(d) * np.cos(a), np.cos(d) * np.sin(a), np.sin(d)])
    ebv[near] = lookup_ebv(np.degrees(np.arctan2(y, x)) % 360, np.degrees(np.arcsin(z)), dust_map)
    hdu = fits.BinTableHDU.from_columns([fits.Column(name="EBV", format="E", array=ebv)])
    hdu.header.update(PIXTYPE="HEALPIX", ORDERING="RING", NSIDE=nside, COORDSYS="C")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    hdu.writeto(out, overwrite=True)
    return Path(out)


# @sc [decision:images_and_psf.close_companions]
def draw_five_band_block(
    block_path: str | Path,
    set_dir: str | Path,
    pair: str,
    *,
    prior_path: str | Path,
    dust_map: str | Path,
    real_dir: str | Path,
    donor_catalogue: str | Path | None = None,
    kit_dir: str | Path | None = None,
    counts: str | Path | None = None,
    no_counts: bool = False,
    colors: str | Path | None = None,
    bulge_disk: bool = True,
    binaries: bool = True,
    match_real_morphology: bool = True,
    companions: bool | Any = True,
    mode: str = "shears",
    arms: Sequence[str] | None = None,
    delivered: str | Path = "",
    smooth_wings: bool = True,
    gaia_cat: str | Path | None = None,
    bright_stars: bool = True,
    achromatic: bool = False,
    star_light: bool = True,
    psf_errors: bool = True,
    zp_scatter: bool = True,
    proper_motion: bool = True,
    single_component: bool = False,
    position_errors: dict[str, float] = POSITION_ERRORS,
    color_law_shift: dict[str, tuple[float, float]] | None = None,
    lanczos: bool | int = 7,
    brighter_fatter_slope: float | None = None,
    sky_slope: bool = True,
    satellite_trail_rate: float | None = None,
    serial_cti: bool | None = None,
    untrimmed: bool = False,
    gaia_bprp_noise: bool = True,
    asteroids: bool = False,
    subaru_ghosts: bool = False,
    cirrus_glow: float = 0.0,
    dust_mismatch: bool = False,
    swarp: str = "",
    workers: int | None = None,
    work_dir: str | Path | None = None,
    val_stars_path: str | Path | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Run the full UNIONS five-band forward model for one block pair into ``set_dir``.

    The block says which real tile the pair takes after: its name (``donor``), the ``bands`` that the survey has of it
    besides `r` (``u``, ``g``, ``i``, Subaru ``z``, Pan-STARRS ``z2``), and the ShapePipe commit (``shapepipe``) whose PSF
    model and color terms the images take. A block without one of these stops, and so does another ShapePipe:
    ``$SHAPEPIPE_COMMIT`` names the one that is imported. ``dust_map`` is the survey's map of E(B-V), read around the
    donor. The donor's coadds are in ``real_dir``, and its ``final_cat`` is ``donor_catalogue``.

    Writes:
    - ``<set_dir>/truth/<pair>.npz``
    - ``<set_dir>/bright_stars/<pair>.npz`` (when ``bright_stars=True``)
    - ``<set_dir>/images/<pair>/<arm>[-rays]/images/{SP_exp,SP_tiles}``
    - ``<set_dir>/images/<pair>/<arm>/bands/`` with rotated donor HSC PSF archives for ``g`` and ``z``
    - ``<set_dir>/gaia/<pair>/{gaia_stars,gaia_binaries}.npz``
    - ``<set_dir>/dust/<pair>.fits``

    ``position_errors`` [mas, rms per axis] by band displaces the light from where the headers put it:
    each chip of each exposure in ``r``, each coadd in the other bands. ``{}`` turns it off. ``binaries=False`` leaves every star single.
    ``star_light=False`` leaves out the light that Subaru stars have beyond the coadds' PSF model.
    """
    set_root = Path(set_dir)
    cfg = json.loads(Path(block_path).read_text())
    donor, bands, commit = cfg["donor"], cfg["bands"], cfg["shapepipe"]
    if not os.environ["SHAPEPIPE_COMMIT"].startswith(commit):
        raise ValueError(f"block {pair} takes ShapePipe {commit}, and {os.environ['SHAPEPIPE_COMMIT']} is loaded")

    dust_path = set_root / "dust" / f"{pair}.fits"
    if overwrite or not dust_path.is_file():
        dust_of_donor(dust_map, donor, sky_centre(cfg["tile_centres"]), dust_path)

    truth_path = set_root / "truth" / f"{pair}.npz"
    if overwrite or not truth_path.is_file():
        counts_path = resolve_counts_path(cfg, counts=counts, no_counts=no_counts, kit_dir=kit_dir)
        build_truth(
            cfg,
            truth_path,
            dust_map=dust_path,
            mode=mode,
            counts=counts_path,
            colors=colors,
            bulge_disk=bulge_disk,
            binaries=binaries,
            match_real_morphology=match_real_morphology,
            dust_mismatch=dust_mismatch,
            companions=companions,
        )

    bright_path: Path | str = ""
    if bright_stars:
        bright_path = set_root / "bright_stars" / f"{pair}.npz"
        if overwrite or not bright_path.is_file():
            build_bright_stars(cfg, bright_path, gaia=gaia_cat, kit_dir=kit_dir)

    images_out = Path(work_dir) if work_dir is not None else (set_root / "images" / pair)
    images_out.mkdir(parents=True, exist_ok=True)

    r_extra: dict[str, Any] = {
        "lanczos": lanczos,
        "sky_slope": sky_slope,
        "serial_cti": serial_cti,
        "untrimmed": untrimmed,
        "asteroids": asteroids,
        "cirrus_glow": cirrus_glow,
    }
    if brighter_fatter_slope is not None:
        r_extra["brighter_fatter_slope"] = brighter_fatter_slope
    if satellite_trail_rate is not None:
        r_extra["satellite_trail_rate"] = satellite_trail_rate
    drawn_arms = draw_r_band(
        cfg,
        truth_path,
        prior_path,
        images_out,
        arms=arms,
        delivered=delivered,
        smooth_wings=smooth_wings,
        bright_stars=bright_path,
        achromatic=achromatic,
        single_component=single_component,
        position_errors=position_errors.get("r", 0.0),
        color_law_shift=(color_law_shift or {}).get("r"),
        swarp=swarp,
        workers=workers,
        kit_dir=kit_dir,
        val_stars_path=val_stars_path,
        **r_extra,
    )

    donor_paths: dict[str, str] = {}
    if bands:
        donor_paths = draw_coadd_bands(
            cfg,
            truth_path,
            images_out,
            donor=donor,
            real_dir=real_dir,
            catalogue=donor_catalogue,
            bands=bands,
            arms=arms,
            bright_stars=bright_path,
            single_component=single_component,
            achromatic=achromatic,
            star_light=star_light,
            psf_errors=psf_errors,
            zp_scatter=zp_scatter,
            proper_motion=proper_motion,
            position_errors=position_errors,
            color_law_shift=color_law_shift,
            asteroids=asteroids,
            subaru_ghosts=subaru_ghosts,
            cirrus_glow=cirrus_glow,
            workers=workers,
            kit_dir=kit_dir,
            skills_glob=cfg.get("skills"),
        )
        clean_arms = [a for a in drawn_arms if not a.endswith("-rays")]
        if "g" in donor_paths:
            g_files = sorted(p for a in clean_arms for p in (images_out / a / "bands").glob("calexp-CFIS_*.fits"))
            if g_files:
                attach_hsc_psf_in_place(donor_paths["g"], g_files)
        if "z" in donor_paths:
            z_files = sorted(p for a in clean_arms for p in (images_out / a / "bands").glob("WISHES.*.z.fits"))
            if z_files:
                attach_hsc_psf_in_place(donor_paths["z"], z_files)

    gaia_dir = set_root / "gaia" / pair
    seed = int(pair) if pair.isdigit() else int(cfg.get("seed", 0))
    b_paths = [bright_path] if bright_path else None
    star_cat, bin_cat = write_gaia_from_truth(
        [truth_path], gaia_dir, seed=seed, bright_stars_paths=b_paths, bprp_noise=gaia_bprp_noise
    )
    dr4_cat = write_gaia_dr4_from_truth(
        [truth_path], gaia_dir / "gaia_dr4.h5", seed=seed, bright_stars_paths=b_paths, bprp_noise=gaia_bprp_noise
    )

    return {
        "pair": pair,
        "tiles": list(cfg["tiles"]),
        "arms": drawn_arms,
        "truth": truth_path,
        "bright_stars": bright_path or None,
        "images_dir": images_out,
        "gaia_stars": star_cat,
        "gaia_binaries": bin_cat,
        "gaia_dr4": dr4_cat,
        "dust_map": dust_path,
        "donor_paths": donor_paths,
    }
