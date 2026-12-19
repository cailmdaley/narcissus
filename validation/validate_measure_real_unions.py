"""Validate `narcissus.measure` adapters (`metadetect`, `genshear`, `tractor`) on real UNIONS MegaCam tiles.

Subcommands (invoked in each adapter's Nibi environment by a single Slurm job):
  prep        Extract a clean 512x512 real MegaCam tile cutout + empirical star PSF + SExtractor reference.
  metadetect  Run `run_metadetect_cell` (standard + `recon_cap=1.4`) and check parity with SExtractor.
  genshear    Run `psf_matched_detect` and `run_genshear` on real cutouts and check parity with SExtractor & metadetect.
  tractor     Run `run_tractor_stamp` on a 128x128 real MegaCam sub-cutout and check parity with SExtractor & metadetect.
  summarize   Merge per-adapter JSON reports into `validation/results/measure_real_unions_validation.json`.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from scipy.spatial import cKDTree

TILE_SCI = Path("/project/6001537/unions-wl/tiles/CFIS.181.308.r.fits")
TILE_WGT = Path("/project/6001537/unions-wl/tiles/CFIS.181.308.r.weight.fits.fz")
TILE_CAT = Path("/project/6001537/unions-wl/catalogues/CFIS.181.308.r.cat")
OUT_JSON = Path(__file__).resolve().parent / "results" / "measure_real_unions_validation.json"


def _load_sextractor_cat(path: Path) -> dict[str, np.ndarray]:
    """Read ASCII SExtractor catalogue `CFIS.*.r.cat` (columns 1..21)."""
    data = np.loadtxt(path, comments="#")
    return {
        "number": data[:, 0].astype(np.int64),
        "x": data[:, 1],  # 1-based FITS pixel
        "y": data[:, 2],
        "ra": data[:, 3],
        "dec": data[:, 4],
        "mag_auto": data[:, 5],
        "magerr_auto": data[:, 6],
        "flux_radius": data[:, 19],
        "flags": data[:, 20].astype(np.int32),
    }


def _match_sky(ra1, dec1, ra2, dec2, max_arcsec: float = 0.75):
    """Nearest-neighbor sky match in small-angle tangent approximation."""
    cos_d = np.cos(np.deg2rad(np.median(dec1)))
    p1 = np.column_stack([ra1 * cos_d * 3600.0, dec1 * 3600.0])
    p2 = np.column_stack([ra2 * cos_d * 3600.0, dec2 * 3600.0])
    tree = cKDTree(p2)
    dist, idx = tree.query(p1, k=1)
    ok = dist <= max_arcsec
    return np.flatnonzero(ok), idx[ok], dist[ok]


def cmd_prep(workdir: Path) -> None:
    """Extract a clean 512x512 real MegaCam cutout and empirical star PSF from CFIS.181.308.r."""
    t0 = time.time()
    workdir.mkdir(parents=True, exist_ok=True)
    cat = _load_sextractor_cat(TILE_CAT)

    import fitsio

    wgt = fitsio.read(str(TILE_WGT))
    with fits.open(TILE_SCI) as hs:
        hdr = hs[0].header.copy()
        sci = hs[0].data
        wcs_full = WCS(hdr)

        # Build empirical 33x33 star PSF from bright unsaturated isolated stars across the tile.
        star_sel = (
            (cat["flags"] == 0)
            & (cat["mag_auto"] > 18.0)
            & (cat["mag_auto"] < 20.5)
            & (cat["x"] > 100)
            & (cat["x"] < sci.shape[1] - 100)
            & (cat["y"] > 100)
            & (cat["y"] < sci.shape[0] - 100)
        )
        fr_med = float(np.median(cat["flux_radius"][star_sel]))
        star_sel &= np.abs(cat["flux_radius"] - fr_med) < 0.25
        sx = cat["x"][star_sel] - 1.0
        sy = cat["y"][star_sel] - 1.0

        psf_size = 33
        ph = psf_size // 2
        stamps = []
        for xi, yi in zip(sx[:120], sy[:120]):
            ix, iy = int(np.rint(xi)), int(np.rint(yi))
            cut = sci[iy - ph : iy + ph + 1, ix - ph : ix + ph + 1].astype(np.float64)
            wcut = wgt[iy - ph : iy + ph + 1, ix - ph : ix + ph + 1]
            if not np.all(np.isfinite(cut)) or np.any(wcut <= 0) or cut.max() > 8000.0:
                continue
            # Local border sky subtraction
            border = np.concatenate([cut[0, :], cut[-1, :], cut[:, 0], cut[:, -1]])
            cut = cut - np.median(border)
            s = float(cut.sum())
            if s > 0:
                stamps.append(cut / s)
        psf_emp = np.median(stamps, axis=0)
        psf_emp = np.maximum(psf_emp, 0.0)
        psf_emp /= psf_emp.sum()

        # Pick a clean 512x512 cutout near the center with all weight > 0 and no saturated stars.
        size = 512
        best_xy = None
        for y0 in range(3000, 7000, 512):
            for x0 in range(3000, 7000, 512):
                sub_s = sci[y0 : y0 + size, x0 : x0 + size]
                sub_w = wgt[y0 : y0 + size, x0 : x0 + size]
                if np.all(np.isfinite(sub_s)) and np.all(sub_w > 0) and float(sub_s.max()) < 5000.0:
                    best_xy = (x0, y0)
                    break
            if best_xy is not None:
                break
        if best_xy is None:
            raise RuntimeError("Could not find a clean 512x512 cutout in CFIS.181.308.r.fits")

        x0, y0 = best_xy
        cut_sci = sci[y0 : y0 + size, x0 : x0 + size].astype(np.float64)
        cut_wgt = wgt[y0 : y0 + size, x0 : x0 + size].astype(np.float64)

        # Robust background subtraction and sky RMS.
        sky_med = float(np.median(cut_sci))
        sky_mad = float(1.4826 * np.median(np.abs(cut_sci - sky_med)))
        wgt_sigma = float(np.median(1.0 / np.sqrt(cut_wgt)))
        cut_sci = cut_sci - sky_med

        # Sub-WCS for the cutout (0-based pixel offset x0, y0).
        sub_hdr = hdr.copy()
        sub_hdr["NAXIS1"] = size
        sub_hdr["NAXIS2"] = size
        sub_hdr["CRPIX1"] = float(hdr["CRPIX1"]) - x0
        sub_hdr["CRPIX2"] = float(hdr["CRPIX2"]) - y0

        # Pixel scale [arcsec/px] from CD matrix.
        cd = np.array(
            [
                [float(hdr["CD1_1"]), float(hdr.get("CD1_2", 0.0))],
                [float(hdr.get("CD2_1", 0.0)), float(hdr["CD2_2"])],
            ],
            dtype=np.float64,
        )
        pixel_scale = float(np.sqrt(abs(np.linalg.det(cd))) * 3600.0)

        # Reference SExtractor sources inside the cutout (with 16-px margin).
        rx = cat["x"] - 1.0 - x0
        ry = cat["y"] - 1.0 - y0
        in_box = (rx >= 16) & (rx < size - 16) & (ry >= 16) & (ry < size - 16)

    np.savez(
        workdir / "cutout_181_308.npz",
        image=cut_sci,
        weight=cut_wgt,
        psf=psf_emp,
        pixel_scale=pixel_scale,
        sky_mad=sky_mad,
        wgt_sigma=wgt_sigma,
        x0=x0,
        y0=y0,
        cd=cd,
        header_str=sub_hdr.tostring(),
        ref_x=rx[in_box],
        ref_y=ry[in_box],
        ref_ra=cat["ra"][in_box],
        ref_dec=cat["dec"][in_box],
        ref_mag=cat["mag_auto"][in_box],
        ref_magerr=cat["magerr_auto"][in_box],
        ref_flux_radius=cat["flux_radius"][in_box],
        ref_flags=cat["flags"][in_box],
        n_psf_stars=len(stamps),
    )
    info = {
        "tile": "CFIS.181.308.r",
        "origin_xy": [x0, y0],
        "size_px": size,
        "pixel_scale_arcsec": pixel_scale,
        "sky_mad": sky_mad,
        "wgt_sigma": wgt_sigma,
        "n_psf_stars": len(stamps),
        "n_ref_sextractor_sources": int(in_box.sum()),
        "elapsed_s": float(time.time() - t0),
    }
    (workdir / "prep.json").write_text(json.dumps(info, indent=2))
    print("PREP:", json.dumps(info, indent=2))


def cmd_metadetect(workdir: Path) -> None:
    """Validate narcissus.measure.metadetect on the real MegaCam cutout."""
    from narcissus.contracts import MeasuredCatalog
    from narcissus.measure.metadetect import MetadetectConfig, run_metadetect_cell

    t0 = time.time()
    d = np.load(workdir / "cutout_181_308.npz")
    img = d["image"]
    psf = d["psf"]
    pixel_scale = float(d["pixel_scale"])
    noise_sigma = float(d["wgt_sigma"])
    wcs = WCS(fits.Header.fromstring(str(d["header_str"])))
    rng = np.random.default_rng(77)
    noise = rng.normal(0.0, noise_sigma, size=img.shape)

    # 1) Default fitgauss run.
    cfg_std = MetadetectConfig(band="cfis_megacam_r", zeropoint=30.0, fitter="wmom")
    cat_std = run_metadetect_cell(
        img, noise, psf, pixel_scale=pixel_scale, noise_sigma=noise_sigma, config=cfg_std, seed=11, wcs=wcs
    )
    assert isinstance(cat_std, MeasuredCatalog)
    assert cat_std["ra"].dtype == np.float64 and cat_std["ra_noshear"].dtype == np.float64
    steps_std = sorted(set(cat_std["mdet_step"]))
    assert set(steps_std) == {"noshear", "1p", "1m", "2p", "2m"}

    # 2) Capped reconvolution PSF run (`recon_cap=1.4`).
    cfg_cap = MetadetectConfig(band="cfis_megacam_r", zeropoint=30.0, fitter="wmom", recon_cap=1.4)
    cat_cap = run_metadetect_cell(
        img, noise, psf, pixel_scale=pixel_scale, noise_sigma=noise_sigma, config=cfg_cap, seed=11, wcs=wcs
    )
    assert isinstance(cat_cap, MeasuredCatalog)

    # Compute metadetect shear response R11, R22 on clean detections (flags==0, snr>10).
    def _mean_e(cat, step, comp):
        m = (cat["mdet_step"] == step) & (cat["flags"] == 0) & (cat["snr"] > 10.0) & np.isfinite(cat[comp])
        return float(np.mean(cat[comp][m])) if m.any() else float("nan"), int(m.sum())

    e1_1p, n1p = _mean_e(cat_std, "1p", "e1")
    e1_1m, n1m = _mean_e(cat_std, "1m", "e1")
    e2_2p, n2p = _mean_e(cat_std, "2p", "e2")
    e2_2m, n2m = _mean_e(cat_std, "2m", "e2")
    r11 = (e1_1p - e1_1m) / 0.02
    r22 = (e2_2p - e2_2m) / 0.02

    # Match noshear detections to real SExtractor catalogue.
    ns = (cat_std["mdet_step"] == "noshear") & (cat_std["flags"] == 0)
    ra_ns = cat_std["ra"][ns]
    dec_ns = cat_std["dec"][ns]
    snr_ns = cat_std["snr"][ns]
    flux_ns = cat_std["flux_cfis_megacam_r"][ns]
    e1_ns = cat_std["e1"][ns]
    e2_ns = cat_std["e2"][ns]
    T_ns = cat_std["T"][ns]
    psf_T_ns = cat_std["psf_T"][ns]

    ref_ra, ref_dec, ref_mag, ref_magerr = d["ref_ra"], d["ref_dec"], d["ref_mag"], d["ref_magerr"]
    ref_snr = 1.0857 / np.maximum(ref_magerr, 1e-4)
    im, ir, dist = _match_sky(ra_ns, dec_ns, ref_ra, ref_dec, max_arcsec=0.75)

    # Save noshear matched catalogue for cross-check with genshear and tractor.
    np.savez(
        workdir / "mdet_noshear.npz",
        ra=ra_ns,
        dec=dec_ns,
        snr=snr_ns,
        flux_nmgy=flux_ns,
        e1=e1_ns,
        e2=e2_ns,
        T=T_ns,
        psf_T=psf_T_ns,
    )

    # Magnitude comparison on matched positive-flux objects (ZP_nmgy = 22.5).
    ok_f = flux_ns[im] > 0
    mdet_mag = 22.5 - 2.5 * np.log10(flux_ns[im][ok_f])
    dmag = mdet_mag - ref_mag[ir][ok_f]
    snr_corr = float(np.corrcoef(np.log10(np.maximum(snr_ns[im], 1.0)), np.log10(np.maximum(ref_snr[ir], 1.0)))[0, 1])

    out = {
        "n_total_rows_5steps": int(len(cat_std)),
        "n_noshear_clean": int(ns.sum()),
        "n_noshear_capped_clean": int(((cat_cap["mdet_step"] == "noshear") & (cat_cap["flags"] == 0)).sum()),
        "n_matched_to_sextractor": int(len(im)),
        "match_fraction_of_mdet": float(len(im) / max(int(ns.sum()), 1)),
        "median_astrom_offset_arcsec": float(np.median(dist)) if len(dist) else float("nan"),
        "median_mag_diff_mdet_minus_sex": float(np.median(dmag)) if len(dmag) else float("nan"),
        "log_snr_corr_with_sextractor": snr_corr,
        "median_psf_T_arcsec2": float(np.nanmedian(psf_T_ns)),
        "ensemble_R11_snr10": float(r11),
        "ensemble_R22_snr10": float(r22),
        "n_snr10_1p_1m": [n1p, n1m],
        "elapsed_s": float(time.time() - t0),
    }
    (workdir / "metadetect.json").write_text(json.dumps(out, indent=2))
    print("METADETECT:", json.dumps(out, indent=2))


def cmd_genshear(workdir: Path) -> None:
    """Validate narcissus.measure.genshear (`psf_matched_detect` + `run_genshear`) on the real MegaCam cutout."""
    from genshear.interface import StampBatch

    from narcissus.contracts import MeasuredCatalog
    from narcissus.measure.genshear import (
        GenshearConfig,
        psf_matched_detect,
        run_genshear,
    )

    t0 = time.time()
    d = np.load(workdir / "cutout_181_308.npz")
    img = d["image"]
    psf = d["psf"]
    pixel_scale = float(d["pixel_scale"])
    noise_sigma = float(d["wgt_sigma"])
    wcs = WCS(fits.Header.fromstring(str(d["header_str"])))

    # 1) psf_matched_detect on the real 512x512 MegaCam cutout.
    det = psf_matched_detect(img, psf, noise_var=noise_sigma**2, threshold_sigma=5.0, min_sep_px=4, edge_margin_px=16)
    det_ra, det_dec = wcs.all_pix2world(det["x"], det["y"], 0)
    im_s, ir_s, dist_s = _match_sky(det_ra, det_dec, d["ref_ra"], d["ref_dec"], max_arcsec=0.75)
    ref_snr = 1.0857 / np.maximum(d["ref_magerr"], 1e-4)
    det_snr_corr = float(
        np.corrcoef(np.log10(np.maximum(det["snr"][im_s], 1.0)), np.log10(np.maximum(ref_snr[ir_s], 1.0)))[0, 1]
    )

    # 2) run_genshear on 75x75 real MegaCam cutouts (default genshear margin=12 requires >= 75 px).
    ss = 75
    half = ss // 2
    ny, nx = img.shape
    keep = (
        (det["x"] >= half + 2)
        & (det["x"] < nx - half - 2)
        & (det["y"] >= half + 2)
        & (det["y"] < ny - half - 2)
        & (det["snr"] >= 10.0)
    )
    kx, ky = det["x"][keep], det["y"][keep]
    kra, kdec = det_ra[keep], det_dec[keep]
    n_obj = len(kx)

    psf33 = (psf / psf.sum()).astype(np.float32)

    stamps = np.zeros((n_obj, ss, ss), dtype=np.float32)
    masks = np.zeros((n_obj, ss, ss), dtype=bool)
    psfs = np.repeat(psf33[None, :, :], n_obj, axis=0)
    jacs = np.repeat(np.array([[pixel_scale, 0.0], [0.0, pixel_scale]], dtype=np.float32)[None, :, :], n_obj, axis=0)
    centres = np.zeros((n_obj, 2), dtype=np.float32)
    for i, (xi, yi) in enumerate(zip(kx, ky)):
        ix, iy = int(np.rint(xi)), int(np.rint(yi))
        stamps[i] = img[iy - half : iy + half + 1, ix - half : ix + half + 1].astype(np.float32)
        centres[i] = [half + (yi - iy), half + (xi - ix)]

    batch = StampBatch(
        images=stamps,
        masks=masks,
        psfs=psfs,
        jacobians=jacs,
        centres=centres,
        sigma=np.full(n_obj, noise_sigma, dtype=np.float32),
        obj_start=np.arange(n_obj + 1, dtype=np.int32),
        seed=np.arange(1, n_obj + 1, dtype=np.uint32),
        object_id=np.arange(n_obj, dtype=np.int64),
    )

    cat_mom = run_genshear(
        batch,
        ra_deg=kra,
        dec_deg=kdec,
        config=GenshearConfig(estimator="moments", band="cfis_megacam_r"),
    )
    assert isinstance(cat_mom, MeasuredCatalog)
    cat_gf = run_genshear(
        batch,
        ra_deg=kra,
        dec_deg=kdec,
        config=GenshearConfig(estimator="gaussfit", band="cfis_megacam_r"),
    )
    assert isinstance(cat_gf, MeasuredCatalog)

    # Compare against metadetect on the exact same real MegaCam objects.
    md = np.load(workdir / "mdet_noshear.npz")
    ig, imd, _ = _match_sky(kra, kdec, md["ra"], md["dec"], max_arcsec=0.75)
    ok_g = (cat_mom["flags"][ig] == 0) & np.isfinite(cat_mom["e1"][ig]) & np.isfinite(md["e1"][imd])
    ok_gf = (cat_gf["flags"][ig] == 0) & np.isfinite(cat_gf["e1"][ig]) & np.isfinite(md["e1"][imd])

    def _shape_parity(cat, ok_mask):
        e1_g = cat["e1"][ig][ok_mask]
        e2_g = cat["e2"][ig][ok_mask]
        e1_m = md["e1"][imd][ok_mask]
        e2_m = md["e2"][imd][ok_mask]
        r11 = cat["r11"][ig][ok_mask]
        r22 = cat["r22"][ig][ok_mask]
        w = cat["weight"][ig][ok_mask]
        sel_w = w > 0.5
        return {
            "n_matched": int(ok_mask.sum()),
            "n_selected_w05": int(sel_w.sum()),
            "corr_e1_vs_mdet": float(np.corrcoef(e1_g, e1_m)[0, 1]) if ok_mask.sum() > 5 else float("nan"),
            "corr_e2_vs_mdet": float(np.corrcoef(e2_g, e2_m)[0, 1]) if ok_mask.sum() > 5 else float("nan"),
            "median_r11_selected": float(np.nanmedian(r11[sel_w])) if sel_w.any() else float("nan"),
            "median_r22_selected": float(np.nanmedian(r22[sel_w])) if sel_w.any() else float("nan"),
            "corr_log_snr_vs_mdet": float(
                np.corrcoef(
                    np.log10(np.maximum(cat["snr"][ig][ok_mask], 1.0)),
                    np.log10(np.maximum(md["snr"][imd][ok_mask], 1.0)),
                )[0, 1]
            )
            if ok_mask.sum() > 5
            else float("nan"),
        }

    out = {
        "psf_matched_detect": {
            "n_detected": int(len(det["x"])),
            "n_matched_to_sextractor": int(len(im_s)),
            "match_fraction": float(len(im_s) / max(len(det["x"]), 1)),
            "median_astrom_offset_arcsec": float(np.median(dist_s)) if len(dist_s) else float("nan"),
            "log_snr_corr_with_sextractor": det_snr_corr,
        },
        "genshear_moments": {
            "n_input_objects": n_obj,
            "n_unflagged": int((cat_mom["flags"] == 0).sum()),
            **_shape_parity(cat_mom, ok_g),
        },
        "genshear_gaussfit": {
            "n_input_objects": n_obj,
            "n_unflagged": int((cat_gf["flags"] == 0).sum()),
            **_shape_parity(cat_gf, ok_gf),
        },
        "elapsed_s": float(time.time() - t0),
    }
    (workdir / "genshear.json").write_text(json.dumps(out, indent=2))
    print("GENSHEAR:", json.dumps(out, indent=2))


def cmd_tractor(workdir: Path) -> None:
    """Validate narcissus.measure.tractor (`fit_tractor_stamp`) on a 128x128 real MegaCam sub-cutout."""
    from tractor import PixelizedPSF

    from narcissus.measure.tractor import (
        TractorConfig,
        TractorExposure,
        fit_tractor_stamp,
    )

    t0 = time.time()
    d = np.load(workdir / "cutout_181_308.npz")
    # Use a 128x128 sub-cutout centered in the 512x512 patch so Tractor one_blob runs in seconds.
    s0, s1 = 192, 320
    sub_img = d["image"][s0:s1, s0:s1].astype(np.float32)
    psf = d["psf"].astype(np.float32)
    cd = d["cd"]
    wgt_sigma = float(d["wgt_sigma"])
    # Convert ADU (ZP=30.0) to nanomaggies (ZP=22.5): factor = 10^(-0.4*(30-22.5)) = 1e-3.
    adu_to_nmgy = 10.0 ** (-0.4 * (30.0 - 22.5))
    img_nmgy = sub_img * adu_to_nmgy
    sig1_nmgy = wgt_sigma * adu_to_nmgy

    wcs = WCS(fits.Header.fromstring(str(d["header_str"])))
    ra0, dec0 = wcs.all_pix2world(0.5 * (s0 + s1), 0.5 * (s0 + s1), 0)

    # Estimate FWHM [px] from empirical PSF second moments.
    yy, xx = np.mgrid[: psf.shape[0], : psf.shape[1]]
    cx = float((psf * xx).sum())
    cy = float((psf * yy).sum())
    r2 = float((psf * ((xx - cx) ** 2 + (yy - cy) ** 2)).sum())
    fwhm_px = float(2.355 * np.sqrt(0.5 * r2))

    exp = TractorExposure(
        image=img_nmgy,
        sig1_nmgy=sig1_nmgy,
        psf=PixelizedPSF(psf),
        fwhm_px=fwhm_px,
        band="r",
        cd_matrix=cd,
        name="CFIS.181.308.r",
    )
    cfg = TractorConfig(bands=("r",), apodize=4)
    raw_sources = fit_tractor_stamp(
        [exp],
        ra0_deg=float(ra0),
        dec0_deg=float(dec0),
        stamp_size=128,
        target_cd_matrix=cd,
        config=cfg,
    )
    (workdir / "tractor_raw.json").write_text(
        json.dumps({"fwhm_px": fwhm_px, "elapsed_s": float(time.time() - t0), "sources": raw_sources}, indent=2)
    )
    print(f"TRACTOR FIT: {len(raw_sources)} sources in {time.time() - t0:.1f}s")


def cmd_summarize(workdir: Path) -> None:
    from narcissus.contracts import MeasuredCatalog
    from narcissus.measure.tractor import tractor_sources_to_measured_catalog

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    # Convert raw Tractor container output into validated MeasuredCatalog and score vs SExtractor.
    tr_raw_path = workdir / "tractor_raw.json"
    if tr_raw_path.exists():
        tr_raw = json.loads(tr_raw_path.read_text())
        cat = tractor_sources_to_measured_catalog(tr_raw["sources"], bands=("r",))
        assert isinstance(cat, MeasuredCatalog)
        d = np.load(workdir / "cutout_181_308.npz")
        im_s, ir_s, dist_s = _match_sky(cat["ra"], cat["dec"], d["ref_ra"], d["ref_dec"], max_arcsec=0.75)
        ok_f = cat["flux_r"][im_s] > 0
        tr_mag = 22.5 - 2.5 * np.log10(cat["flux_r"][im_s][ok_f])
        dmag = tr_mag - d["ref_mag"][ir_s][ok_f]
        tr_out = {
            "stamp_size_px": 128,
            "fwhm_px": tr_raw["fwhm_px"],
            "n_tractor_sources": int(len(cat)),
            "model_types": {str(k): int(v) for k, v in zip(*np.unique(cat["tractor_type"], return_counts=True))}
            if len(cat)
            else {},
            "n_matched_to_sextractor": int(len(im_s)),
            "match_fraction": float(len(im_s) / max(len(cat), 1)),
            "median_astrom_offset_arcsec": float(np.median(dist_s)) if len(dist_s) else float("nan"),
            "median_mag_diff_tractor_minus_sex": float(np.median(dmag)) if len(dmag) else float("nan"),
            "elapsed_s": tr_raw["elapsed_s"],
        }
        (workdir / "tractor.json").write_text(json.dumps(tr_out, indent=2))
        print("TRACTOR SUMMARY:", json.dumps(tr_out, indent=2))

    merged = {}
    for name in ("prep", "metadetect", "genshear", "tractor"):
        p = workdir / f"{name}.json"
        if p.exists():
            merged[name] = json.loads(p.read_text())
        else:
            merged[name] = {"status": "missing"}
    OUT_JSON.write_text(json.dumps(merged, indent=2))
    print(f"Wrote {OUT_JSON}")
    print(json.dumps(merged, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prep", "metadetect", "genshear", "tractor", "summarize"])
    ap.add_argument("--workdir", type=Path, default=Path("/scratch/cmurray/narcissus_measure_val"))
    args = ap.parse_args()
    {
        "prep": cmd_prep,
        "metadetect": cmd_metadetect,
        "genshear": cmd_genshear,
        "tractor": cmd_tractor,
        "summarize": cmd_summarize,
    }[args.cmd](args.workdir)


if __name__ == "__main__":
    main()
