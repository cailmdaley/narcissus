"""Offline-first bright stars (`r = 7-17.5`) over a UNIONS block for r exposures, coadds, and star masks.

Gaia's stars of `r = 7` to `17.5` take over where the block's own TRILEGAL stars end. The output
`.npz` holds their positions (`ra`, `dec`, and `star_ra`, `star_dec`), `phot_g_mean_mag`, `bp_rp`,
`star_r`, and for each exposure the wing and halo of its stars' light.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
from astropy.io import fits

from narcissus.images.bright_stars import HALOS, wing_of
from narcissus.images.five_band.draw_r import _resample_basis_to_native
from narcissus.images.five_band.hsc_psf import axes
from narcissus.images.five_band.truth import sky_centre
from narcissus.images.psf.wings import smooth_wings
from narcissus.survey.surveys.stars import (
    fetch_gaia_dr3,
    gaia_r_mag,
    read_gaia_hdf5,
    read_gaia_npz,
    synthetic_bright_stars,
)
from narcissus.survey.surveys.unions_conditions import PsfExModel, unwrap_ra, usable_chips

BRIGHTEST, FAINTEST, BORDER = 7.0, 17.5, 0.1  # r, r, degrees


def _kit_root(kit_dir: str | Path | None = None) -> Path:
    if kit_dir is not None:
        return Path(kit_dir)
    return Path(os.environ.get("K", "/n17data/cdaley/scratch/psf-leakage-sims"))


def psf_wing(exposure: str, *, kit_dir: str | Path | None = None) -> float:
    """Light at 30 pixels of an exposure's smooth PSF, in 1e-8 of the flux: the median of its chips."""
    kit = np.load(_kit_root(kit_dir) / f"kit/exp/{exposure}.npz")
    wings = []
    y, x = np.mgrid[:65, :65] - 32
    ring = abs(np.hypot(x, y) - 30) < 1
    models = {
        c: PsfExModel.from_hdul(fits.HDUList.fromstring(kit[f"psf{c}"].tobytes()))
        for c in range(40)
        if f"psf{c}" in kit.files and kit[f"psf{c}"].size
    }
    for c in usable_chips(models):
        basis = _resample_basis_to_native(models[c].basis, models[c].psf_samp)
        image = smooth_wings(basis)[0]
        wings.append(image[ring].mean() / image.sum() * 1e8)
    return float(np.median(wings))


def default_gaia_paths(*, kit_dir: str | Path | None = None) -> list[Path]:
    """Local offline Gaia HDF5 / NPZ tables available on this host."""
    candidates: list[Path] = []
    for env in ("GAIA_DR3_CAT", "GAIA_CAT"):
        if val := os.environ.get(env):
            candidates.append(Path(val))
    for base in (_kit_root(kit_dir) / "kit", Path("/n23data1/cdaley/unions-pipeline/aux")):
        for name in ("gaia_dr3_unions.h5", "gaia_dr3_colours_unions.h5", "gaia_dr4_unions.h5", "gaia_bright_unions.npz"):
            candidates.append(base / name)
    return [p for p in candidates if p.is_file()]


def _trilegal_feather(cfg: dict[str, Any]) -> Path:
    pops = np.load(cfg["star_magnitudes"])
    pop = min(pops.files, key=lambda k: abs(len(pops[k]) / 10 - cfg["star_density"]))
    return Path(cfg["star_magnitudes"]).parents[1] / "skills/stars" / f"trilegal_9band_{pop}_10deg2_default.feather"


def _donor_center(donor: str) -> tuple[float, float]:
    """Sky centre ``(ra, dec)`` [deg] of a UNIONS tile ID ``column.row``."""
    col, row = map(int, donor.split("."))
    dec = row / 2.0 - 90.0
    ra = (col / 2.0 / np.cos(np.radians(dec))) % 360.0
    return float(ra), float(dec)


def _rotate_sky(
    ra: np.ndarray, dec: np.ndarray, src: tuple[float, float], dst: tuple[float, float]
) -> tuple[np.ndarray, np.ndarray]:
    """Rotate sky coordinates ``(ra, dec)`` [deg] from tangent center ``src`` to ``dst``."""
    h_src = fits.Header([("CRVAL1", src[0]), ("CRVAL2", src[1])])
    h_dst = fits.Header([("CRVAL1", dst[0]), ("CRVAL2", dst[1])])
    rot = axes(h_dst) @ axes(h_src).T
    a, d = np.radians(ra), np.radians(dec)
    x, y, z = rot @ np.stack([np.cos(d) * np.cos(a), np.cos(d) * np.sin(a), np.sin(d)])
    return np.degrees(np.arctan2(y, x)) % 360.0, np.degrees(np.arcsin(np.clip(z, -1.0, 1.0)))


def load_block_stars(
    cfg: dict[str, Any],
    ra0: float,
    ra1: float,
    dec0: float,
    dec1: float,
    rng: np.random.Generator,
    *,
    gaia: str | Path | None = None,
    online: bool = False,
    synthetic: bool = False,
    brightest: float = BRIGHTEST,
    kit_dir: str | Path | None = None,
) -> tuple[dict[str, np.ndarray], str]:
    """Load bright stars in ``[brightest, FAINTEST)`` for a block from local Gaia, TAP, or TRILEGAL."""
    if online:
        table = fetch_gaia_dr3(ra0, ra1, dec0, dec1, 19.0)
        g = {k: table[k].to_numpy().astype(np.float64) for k in ("ra", "dec", "phot_g_mean_mag", "bp_rp")}
        source = "gaia_dr3_tap"
    elif synthetic:
        tri = _trilegal_feather(cfg)
        return (
            synthetic_bright_stars(ra0, ra1, dec0, dec1, cfg["star_density"], tri, rng, r_min=brightest, r_max=FAINTEST),
            f"trilegal:{tri.name}",
        )
    else:
        paths = [Path(gaia)] if gaia else default_gaia_paths(kit_dir=kit_dir)
        g, source = None, ""
        donor = cfg.get("donor")
        dst_centre = tuple(float(v) for v in sky_centre(cfg["tile_centres"])) if "tile_centres" in cfg else None
        half_dec = 0.5 * (dec1 - dec0)
        half_ra_sky = 0.5 * (ra1 - ra0) * np.cos(np.radians(0.5 * (dec0 + dec1)))
        for path in paths:
            if donor and dst_centre is not None and path.suffix in (".h5", ".hdf5"):
                src_centre = _donor_center(donor)
                d_dec0, d_dec1 = max(-89.9, src_centre[1] - half_dec), min(89.9, src_centre[1] + half_dec)
                cos_d = max(float(np.cos(np.radians(max(abs(d_dec0), abs(d_dec1))))), 0.05)
                d_ra0, d_ra1 = src_centre[0] - half_ra_sky / cos_d, src_centre[0] + half_ra_sky / cos_d
                try:
                    gd = read_gaia_hdf5(path, d_ra0, d_ra1, d_dec0, d_dec1, 19.0)
                    rra, rdec = _rotate_sky(gd["ra"], gd["dec"], src_centre, dst_centre)
                    g = gd | {"ra": rra, "dec": rdec}
                    source = f"{path} (donor {donor})"
                    break
                except ValueError:
                    pass
            try:
                if path.suffix in (".h5", ".hdf5"):
                    g = read_gaia_hdf5(path, ra0, ra1, dec0, dec1, 19.0)
                else:
                    g = read_gaia_npz(path, ra0, ra1, dec0, dec1, 19.0)
                source = str(path)
                break
            except ValueError:
                if gaia:
                    raise
        if g is None:
            tri = _trilegal_feather(cfg)
            return (
                synthetic_bright_stars(
                    ra0, ra1, dec0, dec1, cfg["star_density"], tri, rng, r_min=brightest, r_max=FAINTEST
                ),
                f"trilegal:{tri.name}",
            )

    r = gaia_r_mag(g["phot_g_mean_mag"], g["bp_rp"])
    keep = np.isfinite(r) & (r >= brightest) & (r < FAINTEST)
    return {k: v[keep] for k, v in g.items()} | {"star_r": r[keep]}, source


def build_bright_stars(
    cfg: dict[str, Any],
    out: str | Path,
    *,
    gaia: str | Path | None = None,
    measured: dict[str, tuple[float, float]] | None = None,
    online: bool = False,
    synthetic: bool = False,
    brightest: float = BRIGHTEST,
    kit_dir: str | Path | None = None,
) -> Path:
    """Build and write the bright-stars ``.npz`` for one block."""
    measured = measured or {}
    corners = np.concatenate([np.array(c) for c in cfg["exposure_corners"].values()])
    corners[:, 0] = unwrap_ra(corners[:, 0])
    (ra0, dec0), (ra1, dec1) = corners.min(0), corners.max(0)
    pad = BORDER / np.cos(np.radians(dec1))
    rng = np.random.default_rng([cfg["seed"], 3])
    stars, source = load_block_stars(
        cfg,
        ra0 - pad,
        ra1 + pad,
        dec0 - BORDER,
        dec1 + BORDER,
        rng,
        gaia=gaia,
        online=online,
        synthetic=synthetic,
        brightest=brightest,
        kit_dir=kit_dir,
    )
    light = []
    for e in cfg["rms"]:
        halo = float(rng.choice(HALOS))
        light.append(measured.get(e) or (wing_of(psf_wing(e, kit_dir=kit_dir), halo), halo))
        print(e, "wing {:.0f} halo {:.1f}".format(*tuple(light[-1])), "measured" if e in measured else "drawn")

    extra = {k: stars[k] for k in ("star_u", "star_g", "star_i", "star_z") if k in stars}
    out_path = Path(out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_path,
        ra=stars["ra"],
        dec=stars["dec"],
        star_ra=stars["ra"],
        star_dec=stars["dec"],
        phot_g_mean_mag=stars["phot_g_mean_mag"],
        bp_rp=stars["bp_rp"],
        star_r=stars["star_r"],
        exposure=np.array(list(cfg["rms"])),
        light=np.array(light),
        source=source,
        **extra,
    )
    r = stars["star_r"]
    r_lo = f"{r.min():.1f}" if len(r) else "none"
    print(f"{len(r)} stars of r = {r_lo} to {FAINTEST} (source: {source})")
    return out_path
