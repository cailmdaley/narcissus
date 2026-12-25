"""Write the simulated stars as the Gaia files ShapePipe reads: SET/gaia_stars.npz and SET/gaia_binaries.npz.

    gaia.py SET [--seed 0] [--bright-stars DIR]        (after the set is drawn; one pair of files for all its tiles)

A run config names them `gaia_star_cat` (and `gaia_colour_cat` when stars carry `bp_rp`) and `gaia_binary_cat`.
`gaia_stars.npz` holds stars brighter than r = 21 (including any `r = 7-17.5` bright stars in `SET/bright_stars/`
so `MASK_NATIVE` marks star bodies and halos). `gaia_binaries.npz` separates true Gaia DR4 binaries (`ra`, `dec`,
vetoed from both `STAR_FLAG` and PSF fitting) from Gaia-certified single stars (`single_ra`, `single_dec`, used
for PSF fitting), so `STAR_FLAG` and PSFEx star selection both match real UNIONS tiles."""
import argparse
from pathlib import Path

import numpy as np
from astropy.wcs import WCS

from narcissus.survey.surveys.stars import write_gaia_catalogs


def stars(path, mag_limit=21.0):
    truth = np.load(path)
    w = WCS(naxis=2)
    w.wcs.ctype, w.wcs.crval, w.wcs.crpix, w.wcs.cdelt = ["RA---TAN", "DEC--TAN"], truth["centre"], [1, 1], [-1, 1]
    bright = truth["star_MAG"] < mag_limit
    x, y = (truth[k][bright].astype(float) / 3600 for k in ("star_X", "star_Y"))
    ra, dec = w.all_pix2world(np.stack([x, y], 1), 0).T
    out = [ra, dec, truth["star_MAG"][bright]]
    if "star_BP_RP" in truth.files:
        out.append(truth["star_BP_RP"][bright])
    return np.array(out)


def load_bright_stars(paths):
    """Concatenate bright-star `.npz` files into `(ra, dec, g, bp_rp)` arrays, deduplicating exact sky coords."""
    ras, decs, gs, cols = [], [], [], []
    for p in paths:
        with np.load(p) as z:
            ra = np.asarray(z["ra"] if "ra" in z.files else z["star_ra"], dtype=np.float64)
            dec = np.asarray(z["dec"] if "dec" in z.files else z["star_dec"], dtype=np.float64)
            g = np.asarray(z["phot_g_mean_mag"], dtype=np.float64)
            col = np.asarray(z["bp_rp"], dtype=np.float64) if "bp_rp" in z.files else np.full(len(ra), np.nan)
            ras.append(ra), decs.append(dec), gs.append(g), cols.append(col)
    if not ras:
        return None, None, None, None
    ra, dec, g, col = map(np.concatenate, (ras, decs, gs, cols))
    keys = np.round(ra, 6) * 1e9 + np.round(dec + 90.0, 6)
    _, unique = np.unique(keys, return_index=True)
    return ra[unique], dec[unique], g[unique], col[unique]


def write_gaia_files(root, *, seed=0, bright_stars_dir=None):
    root = Path(root)
    paths = sorted((root / "truth").glob("*.npz"))
    all_stars = np.concatenate([stars(f, mag_limit=22.5) for f in paths], 1)
    bp_rp = all_stars[3] if all_stars.shape[0] > 3 else None

    bdir = Path(bright_stars_dir) if bright_stars_dir is not None else (root / "bright_stars")
    bpaths = sorted(bdir.glob("*.npz")) if bdir.is_dir() else ([bdir] if bdir.is_file() else [])
    bra, bdec, bg, bcol = load_bright_stars(bpaths)

    star_path, bin_path = write_gaia_catalogs(
        root,
        all_stars[0],
        all_stars[1],
        all_stars[2],
        bp_rp=bp_rp,
        bright_ra=bra,
        bright_dec=bdec,
        bright_g=bg,
        bright_bp_rp=bcol,
        seed=seed,
    )
    return np.load(star_path), np.load(bin_path)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--bright-stars", type=Path, default=None, help="directory or file of bright_stars.py outputs (default: SET/bright_stars)")
    a = p.parse_args()
    gaia, binaries = write_gaia_files(a.root, seed=a.seed, bright_stars_dir=a.bright_stars)
    g = gaia["phot_g_mean_mag"]
    has_col = f", with bp_rp [{np.nanmin(gaia['bp_rp']):.2f}, {np.nanmax(gaia['bp_rp']):.2f}]" if "bp_rp" in gaia.files else ""
    print(
        f"{len(g)} stars brighter than 21 ({(g <= 17.5).sum()} with G <= 17.5, from {g.min():.1f}{has_col}); "
        f"{len(binaries['ra'])} binaries and {len(binaries['single_ra'])} certified singles (<22.5)"
    )
