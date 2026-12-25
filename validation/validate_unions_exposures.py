"""UNIONS (CFIS) exposure-level property maps from public CADC metadata, checked against UNIONS itself.

The exposure list, TAP metadata, MegaCam focal plane, primary headers and
Maunakea seeing all come through `narcissus.survey.surveys.site_metadata`
(fetched once on a login node by `staging/unions_site/fetch_site.py`, cached under
/scratch/cdaley/narcissus-campaign/survey-maps/data/site).

1. Focal plane: the `FocalPlaneLayout` built from one exposure's headers,
   placed at 22 other exposures' pointings (2017-2024, u and r), against those
   exposures' own per-CCD WCS.
2. Air mass from the CAOM elevation against the header `AIRMASS` (all r exposures).
3. Maps of exposure count, total exposure time, mean air mass, mean SkyProbe
   absorption and site seeing (nside 1024, rendered at 16384, streamed by region);
   areas and exposure times against Gwyn et al. (2025, arXiv:2503.13783).
4. Site seeing scaled to the r band and the exposure's air mass against the
   published UNIONS r image quality, and against the stellar size in the
   UNIONS DR6 catalogue (199 deg^2 patch).
5. Footprint against the 19,672-tile UNIONS DR6 five-band tile list.
6. Exposure time against the empirical depth of the DR6 catalogue.

Run: sbatch --account=<account> --cpus-per-task=4 --mem=48G --time=01:30:00 \
       validation/slurm/run.sh python validation/validate_unions_exposures.py
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import fitsio
import hpgeom as hpg
import jax
import numpy as np

from narcissus.survey import skymaps
from narcissus.survey.surveys import site_metadata as sm

jax.config.update("jax_enable_x64", True)

CADC = Path("/scratch/cdaley/narcissus-campaign/survey-maps/data/cadc")
SITE = Path("/scratch/cdaley/narcissus-campaign/survey-maps/data/site")
R_EFF, DIMM_WAVELENGTH = {"r": 6425.0, "u": 3682.0}, 5000.0
UNIONS = Path("/scratch/cdaley/unions-nz")
OUT = Path("/scratch/cdaley/narcissus-campaign/survey-maps/unions")
REFERENCE = "2074312"
NSIDE, NSIDE_RENDER = 1024, 16384


def pct(x, q=(1, 10, 50, 90, 99)):
    return [float(v) for v in np.percentile(x, q)]


def _headers(path):
    from astropy.io import fits

    blocks, cards = [], []
    for line in Path(path).read_text().splitlines():
        if line.startswith("END") and line[3:].strip() == "":
            blocks.append(fits.Header.fromstring("\n".join(cards), sep="\n"))
            cards = []
        else:
            cards.append(line)
    return blocks


def layout_check(layout, tap):
    """Corner offsets between the layout placed at each sampled exposure's pointing and its own WCS, arcsec."""
    from astropy.wcs import WCS

    index = {int(e): (band, i) for band in tap for i, e in enumerate(tap[band]["exp_id"])}
    offsets, residuals, shifts = [], [], []
    for path in sorted((CADC / "headers").glob("*p.hdr")):
        exp = int(path.name[:-5])
        if exp not in index:
            continue
        band, i = index[exp]
        one = {k: v[i : i + 1] for k, v in tap[band].items()}
        _, model_ra, model_dec = sm.cadc_exposure_table(one, layout, band=band)
        dxy = []
        for k, hk in enumerate(_headers(path)[1:]):
            (x0, x1), (y0, y1) = (tuple(int(v) for v in p.split(":")) for p in hk["DATASEC"].strip("[]").split(","))
            ra, dec = WCS(hk, naxis=2).all_pix2world(
                np.array([x0 - 0.5, x1 + 0.5, x1 + 0.5, x0 - 0.5]), np.array([y0 - 0.5, y0 - 0.5, y1 + 0.5, y1 + 0.5]), 1)
            dxy.append(np.stack([(model_ra[k] - ra) * np.cos(np.radians(dec)), model_dec[k] - dec], axis=-1) * 3600.0)
        dxy = np.concatenate(dxy)
        offsets.append(np.hypot(*dxy.T))
        # A rigid shift of the whole focal plane is a pointing offset; what remains is the layout.
        shift = dxy.mean(axis=0)
        shifts.append(np.hypot(*shift))
        residuals.append(np.hypot(*(dxy - shift).T))
    offsets, residuals = np.concatenate(offsets), np.concatenate(residuals)
    return {"n_exposures": len(shifts), "corner_offset_arcsec": pct(offsets),
            "pointing_shift_arcsec": pct(np.array(shifts)),
            "corner_offset_after_shift_arcsec": pct(residuals),
            "corner_offset_after_shift_max_arcsec": float(residuals.max())}


def site_seeing_r(table, band):
    """Site DIMM seeing (500 nm, zenith) scaled to the band and the exposure's air mass, arcsec."""
    dimm = np.asarray(table["dimm_seeing_arcsec"], dtype=float)
    return dimm * (R_EFF[band] / DIMM_WAVELENGTH) ** -0.2 * np.asarray(table["airmass"], dtype=float) ** 0.6


def band_maps(band, tap, layout, seeing, headers):
    table, ra, dec = sm.cadc_exposure_table(tap, layout, band=f"cfis_megacam_{band}")
    table = sm.attach_site_metadata(table, seeing=seeing, cadc_headers=headers,
                                    header_columns=("AIRMASS", "SPOZPMED"))
    exptime = np.asarray(table["exptime"], dtype=float)
    airmass = np.asarray(table["airmass"], dtype=float)
    seeing_b = site_seeing_r(table, band)
    has_seeing = np.isfinite(seeing_b)
    spoz = np.asarray(table["hdr_spozpmed"], dtype=float) if "hdr_spozpmed" in table.column_names else np.full(len(table), np.nan)
    has_spoz = np.isfinite(spoz)
    t0 = time.perf_counter()
    parts = []
    for cov in skymaps.ccd_coverage_by_region(ra, dec, nside=NSIDE, nside_render=NSIDE_RENDER, nside_region=8):
        seen = np.asarray(skymaps.coverage_sum(cov, has_seeing.astype(float)))
        parts.append({
            "pixels": cov.pixels,
            "fracarea": cov.fracarea.astype(np.float32),
            "nexp": np.asarray(skymaps.coverage_sum(cov, np.ones_like(exptime)), dtype=np.float32),
            "exptime": np.asarray(skymaps.coverage_sum(cov, exptime), dtype=np.float32),
            "airmass": np.asarray(skymaps.coverage_mean(cov, airmass), dtype=np.float32),
            "site_seeing": np.asarray(skymaps.coverage_mean(cov, np.nan_to_num(seeing_b), weights=has_seeing.astype(float)),
                                      dtype=np.float32),
            "site_seeing_fraction": (seen / np.asarray(skymaps.coverage_sum(cov, np.ones_like(exptime)))).astype(np.float32),
            "skyprobe_absorption": np.asarray(skymaps.coverage_mean(cov, np.nan_to_num(spoz), weights=has_spoz.astype(float)),
                                              dtype=np.float32),
        })
    maps = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    seconds = time.perf_counter() - t0
    np.savez_compressed(OUT / f"cfis_{band}_nside{NSIDE}.npz", **maps)
    # A 4 x 2 deg window at nside 8192 to show the dither pattern and the chip gaps.
    centre = np.c_[ra.mean(axis=1), dec.mean(axis=1)]
    near = (np.abs(centre[:, 0] - 185.0) < 3.0) & (np.abs(centre[:, 1] - 40.0) < 2.0)
    zoom = skymaps.ccd_coverage(ra[near], dec[near], nside=8192, nside_render=65536)
    np.savez_compressed(OUT / f"cfis_{band}_zoom_nside8192.npz", pixels=zoom.pixels,
                        nexp=np.asarray(skymaps.coverage_sum(zoom, np.ones(int(near.sum()))), dtype=np.float32))
    pix_area = hpg.nside_to_pixel_area(NSIDE, degrees=True)
    covered = maps["fracarea"] * pix_area
    t = np.asarray(tap["exptime"], dtype=float)
    per_exp = slice(None, None, layout.n_ccd)
    np.savez_compressed(OUT / f"site_seeing_exposures_{band}.npz", seeing=seeing_b[per_exp])
    res = {
        "n_exposures": int(t.size), "n_ccd_rows": int(len(table)), "maps_seconds": seconds,
        "mjd_range": [float(np.nanmin(tap["mjd_start"])), float(np.nanmax(tap["mjd_start"]))],
        "exptime_s": {"mean": float(np.nanmean(t)), "percentiles": pct(t[np.isfinite(t)]),
                      "most_common": [[float(v), int(c)] for v, c in zip(*np.unique(np.round(t[np.isfinite(t)]), return_counts=True))
                                      if c > 0.03 * t.size]},
        "area_deg2_covered": float(covered.sum()),
        "area_deg2_nexp_ge": {str(n): float(covered[maps["nexp"] >= n - 1e-3].sum()) for n in (1, 2, 3)},
        "nexp_percentiles_in_covered": pct(maps["nexp"][maps["fracarea"] > 0.99]),
        "airmass_percentiles": pct(maps["airmass"]),
        "fraction_exposures_with_site_seeing": float(np.mean(has_seeing[per_exp])),
        "site_seeing_band_percentiles_per_exposure": pct(seeing_b[per_exp][has_seeing[per_exp]]),
    }
    if "hdr_airmass" in table.column_names:
        hdr_am = np.asarray(table["hdr_airmass"], dtype=float)[per_exp]
        ok = np.isfinite(hdr_am)
        res["airmass_header_minus_caom"] = pct(hdr_am[ok] - airmass[per_exp][ok])
        res["n_headers"] = int(ok.sum())
        res["skyprobe_absorption_percentiles"] = pct(spoz[per_exp][has_spoz[per_exp]])
    return maps, res


def footprint_check(maps):
    from shapepipe.utilities.cfis import get_tile_coord_from_nixy

    names = [Path(line.strip()).parent.name.replace("UNIONS.", "") for line in
             (UNIONS / "meta" / "dr6_ugriz_tiles.txt").read_text().splitlines() if line.strip()]
    nix, niy = zip(*(name.split(".") for name in names))
    ra_ang, dec_ang = get_tile_coord_from_nixy(nix, niy)
    ra, dec = ra_ang.deg, dec_ang.deg
    res = {"n_tiles": len(names)}
    for band, m in maps.items():
        pix = hpg.angle_to_pixel(NSIDE, ra, dec, nest=True)
        pos = np.clip(np.searchsorted(m["pixels"], pix), 0, m["pixels"].size - 1)
        hit = m["pixels"][pos] == pix
        nexp = np.where(hit, m["nexp"][pos], 0.0)
        missing = nexp < 1 - 1e-3
        res[band] = {"missing_tiles_ra_percentiles": pct(ra[missing]) if missing.any() else None,
                     "missing_tiles_dec_percentiles": pct(dec[missing]) if missing.any() else None,
                     "fraction_tiles_nexp_ge1": float(np.mean(nexp >= 1 - 1e-3)),
                     "fraction_tiles_nexp_ge2": float(np.mean(nexp >= 2 - 1e-3)),
                     "fraction_tiles_nexp_ge3": float(np.mean(nexp >= 3 - 1e-3)),
                     "tile_centre_nexp_percentiles": pct(nexp)}
    return res


def depth_check(maps):
    """Empirical 5-sigma GAaP depth per nside-256 pixel of the DR6 patch against total exposure time."""
    import pyarrow.parquet as pq

    cols = ["ALPHA_J2000", "DELTA_J2000", "Flag"] + [f"{k}_GAAP_{b}" for b in "ur" for k in ("MAG", "FLUX", "FLUXERR")]
    table = pq.read_table(UNIONS / "staged" / "unions_dr6_patch.parquet", columns=cols)
    keep = table.column("Flag").to_numpy() == 0
    t = {c: table.column(c).to_numpy()[keep] for c in cols}
    nside = 256
    pix = hpg.angle_to_pixel(nside, t["ALPHA_J2000"], t["DELTA_J2000"], nest=True)
    res = {}
    for band, m in maps.items():
        f, fe, mag = (t[f"{k}_GAAP_{band}"] for k in ("FLUX", "FLUXERR", "MAG"))
        ok = (f > 0) & (fe > 0) & np.isfinite(mag) & (mag < 50)
        zp = float(np.median(mag[ok] + 2.5 * np.log10(f[ok])))
        depth_obj = zp - 2.5 * np.log10(5.0 * fe[ok])
        p = pix[ok]
        order = np.argsort(p)
        p, d = p[order], depth_obj[order]
        starts = np.flatnonzero(np.r_[True, p[1:] != p[:-1]])
        counts = np.diff(np.r_[starts, p.size])
        med = np.array([np.median(d[s:s + c]) for s, c in zip(starts, counts)])
        upix = p[starts]
        # Exposure time at nside 256: mean of the nside-1024 map over each parent.
        parent = m["pixels"] >> 4
        w = m["fracarea"]
        inside = np.isin(parent, upix)
        num = np.bincount(np.searchsorted(upix, parent[inside]), weights=(w * m["exptime"])[inside], minlength=upix.size)
        den = np.bincount(np.searchsorted(upix, parent[inside]), weights=w[inside], minlength=upix.size)
        good = (counts >= 200) & (den > 15.5)
        texp = num[good] / den[good]
        x = 1.25 * np.log10(texp)
        y = med[good]
        slope, icpt = np.polyfit(x, y, 1)
        res[band] = {"zeropoint_gaap": zp, "n_pixels": int(good.sum()),
                     "depth5_percentiles": pct(y), "exptime_percentiles": pct(texp),
                     "slope_depth_vs_1.25log10T": float(slope), "pearson_r": float(np.corrcoef(x, y)[0, 1]),
                     "depth_scatter_mag": float(np.std(y))}
        np.savez_compressed(OUT / f"depth_vs_exptime_{band}.npz", texp=texp, depth=y)
    return res


def stellar_size_check(maps):
    """Site-seeing map against the median half-light radius of point sources in the DR6 patch."""
    import pyarrow.parquet as pq

    cols = ["ALPHA_J2000", "DELTA_J2000", "Flag", "MAG_AUTO", "MU_MAX", "FLUX_RADIUS"]
    table = pq.read_table(UNIONS / "staged" / "unions_dr6_patch.parquet", columns=cols)
    t = {c: table.column(c).to_numpy() for c in cols}
    star = (t["Flag"] == 0) & (t["MAG_AUTO"] > 18.0) & (t["MAG_AUTO"] < 21.0) & (t["MU_MAX"] - t["MAG_AUTO"] < -0.9)
    nside = 256
    pix = hpg.angle_to_pixel(nside, t["ALPHA_J2000"][star], t["DELTA_J2000"][star], nest=True)
    rad = t["FLUX_RADIUS"][star]
    order = np.argsort(pix)
    pix, rad = pix[order], rad[order]
    starts = np.flatnonzero(np.r_[True, pix[1:] != pix[:-1]])
    counts = np.diff(np.r_[starts, pix.size])
    med = np.array([np.median(rad[a:a + n]) for a, n in zip(starts, counts)])
    upix = pix[starts]
    m = maps["r"]
    parent = m["pixels"] >> 4
    inside = np.isin(parent, upix)
    w = (m["fracarea"] * m["site_seeing_fraction"])[inside]
    idx = np.searchsorted(upix, parent[inside])
    num = np.bincount(idx, weights=w * m["site_seeing"][inside], minlength=upix.size)
    den = np.bincount(idx, weights=w, minlength=upix.size)
    good = (counts >= 30) & (den > 8.0)
    fwhm_cat = 2.0 * 0.187 * med[good]  # Gaussian FWHM = 2 x half-light radius; DR6 pixels 0.187 arcsec
    site = num[good] / den[good]
    np.savez_compressed(OUT / "seeing_vs_stars_r.npz", site=site, stars=fwhm_cat)
    return {"n_pixels": int(good.sum()), "stellar_fwhm_percentiles": pct(fwhm_cat),
            "site_seeing_percentiles": pct(site), "pearson_r": float(np.corrcoef(site, fwhm_cat)[0, 1]),
            "median_ratio_stars_over_site": float(np.median(fwhm_cat / site))}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    layout = sm.megacam_focal_plane(SITE / f"{REFERENCE}p.hdr")
    tap = {b: sm.load_cadc_tap_metadata(SITE / f"cfis_{b}_meta.csv") for b in ("r", "u")}
    seeing = sm.load_maunakea_seeing(SITE / "mkwc.npz")
    headers_path = SITE / "cadc_headers_r.csv"
    headers = {"r": sm.load_cadc_headers(headers_path) if headers_path.exists() else None, "u": None}
    res = {"layout": {"n_ccd": layout.n_ccd, "ccd_shape_px": list(layout.ccd_shape_px)},
           "layout_check": layout_check(layout, tap)}
    maps = {}
    for band in ("r", "u"):
        maps[band], res[band] = band_maps(band, tap[band], layout, seeing, headers[band])
        print(band, json.dumps(res[band]), flush=True)
    res["published_r_image_quality"] = {"p10": 0.60, "median": 0.71, "p90": 0.82, "source": "Gwyn et al. 2025, Table 4"}
    res["stellar_size_vs_site_seeing_r"] = stellar_size_check(maps)
    res["footprint_dr6_tiles"] = footprint_check(maps)
    res["depth_vs_exptime_dr6_patch"] = depth_check(maps)
    Path("validation/results").mkdir(exist_ok=True)
    Path("validation/results/unions_exposures_validation.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
