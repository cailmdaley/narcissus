"""Train and check `narcissus.observe.transfer` on the public DES Y6 Balrog injection catalogues.

Subcommands (run in order, each through Slurm from the repository root):

  prepare   join injections, metadetect measurements, sheared arms, MagLim++ labels,
            survey-property maps and real-sky neighbours into train/test tables
  fit       fit detection, measured-quantity, shape and shear-response layers
            (plus one selection layer per MagLim++ tomographic bin)
  check     held-out calibration of P_det, joint measured-given-true distributions,
            shapes and responses; writes validation/results/transfer_validation.json and figures
  sp        apply the emulator to a uniform deep-field population over the DES Y6
            footprint and compare predicted MagLim++ density trends against survey
            properties with the trends of the real MagLim++ catalogue

Inputs are staged by `validation/staging/desy6/stage_transfer.py` under
``$SCRATCH/narcissus-campaign/transfer/staged``.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time

import numpy as np

ROOT = Path(os.environ.get("SCRATCH", "/scratch/cdaley")) / "narcissus-campaign" / "transfer"
STAGED = ROOT / "staged"
WORK = ROOT / "work"
RESULTS = Path("validation/results")
FIGURES = Path("docs/figures")
BANDS = "griz"
NSIDE_SP = 1024
NSIDE_HOLDOUT = 16
TEST_FRACTION = 0.2
ZP = 30.0
SOFT_TRUE = 1.0      # luptitude softening for true fluxes (counts at zero point 30, i.e. mag 30)
SOFT_MEAS = 10.0     # luptitude softening for measured fluxes (mag 27.5)
STEP = 0.01          # metadetect applied shear per arm
LIMITS = {"log_s2n": 10.0, "log_T_ratio": 0.5}  # the DES catalogue keeps s2n and T_ratio above these
LIMIT_MARGIN = 0.3  # the shift under shear is fitted this far above the limits, where 98% of galaxies are in both arms of a pair
MASK_FILE = "maglim_joint_lss-shear_mask_nside16384_NEST_v4.1.hsp"

SP_NAMES = {
    **{f"depth_{b}": f"y6_MAGLIM_decasu_WMEAN_{b}" for b in BANDS},
    **{f"fwhm_{b}": f"y6_FWHM_decasu_WMEAN_{b}" for b in BANDS},
    **{f"sky_{b}": f"y6_SKYSIGMA_decasu_WMEAN_{b}" for b in BANDS},
    "airmass": "y6_AIRMASS_decasu_WMEAN_i",
    "ebv": "EBV_CSFD",
    "stars": "GAIA_DR3_STELLAR_DENS_20",
}
TRUTH_INPUTS = [f"mag_{b}" for b in BANDS] + ["size", "fracdev", "e_abs"]
# Extinction enters only through the depth margins (depth minus extincted magnitude), the way it acts on the
# images. As a separate input, Balrog's tile-averaged extinction acts as a tile label the network can exploit,
# and swapping it for the extinction map at application time then produces spurious density trends.
COND_INPUTS = [f"depth_{b}" for b in BANDS] + [f"fwhm_{b}" for b in BANDS] + [f"sky_{b}" for b in BANDS] + ["airmass", "stars"]
DERIVED_INPUTS = [f"margin_{b}" for b in BANDS]
BLEND_INPUTS = ["blend_flux", "blend_dmag", "blend_dist"]
INPUTS = TRUTH_INPUTS + COND_INPUTS + DERIVED_INPUTS + BLEND_INPUTS
OUTPUTS = [f"dmag_{b}" for b in BANDS] + [f"log_flux_err_{b}" for b in BANDS] + ["log_s2n", "log_T_ratio"]
# Measured quantities the shape and response layers see: those the selection study cuts and weights on.
SHAPE_MEASURED = ("dmag_i", "log_s2n", "log_T_ratio")


def luptitude(flux, soft):
    """Asinh magnitude at zero point 30 (equal to 30 - 2.5 log10 f for f >> soft)."""
    return ZP - 2.5 * np.log10(soft) - 2.5 / np.log(10) * np.arcsinh(flux / (2 * soft))


def flux_from_luptitude(mag, soft):
    return 2 * soft * np.sinh((ZP - 2.5 * np.log10(soft) - mag) * np.log(10) / 2.5)


def _mm(name):
    d = STAGED / name
    return {p.stem: np.load(p, mmap_mode="r") for p in d.glob("*.npy")}


def _key(ra, dec):
    """64-bit hash of exact float64 positions, for joining catalogues row by row."""
    a = np.ascontiguousarray(ra, np.float64).view(np.uint64)
    b = np.ascontiguousarray(dec, np.float64).view(np.uint64)
    return a * np.uint64(0x9E3779B97F4A7C15) ^ (b + np.uint64(0x632BE59BD9B4E019))


def _index(key):
    """Sorted keys and their row order, for repeated joins against one table."""
    order = np.argsort(key)
    return key[order], order


def _join(key_left, index):
    """Row of the indexed table for each left key (-1 where absent)."""
    ks, order = index
    pos = np.clip(np.searchsorted(ks, key_left), 0, len(ks) - 1)
    return np.where(ks[pos] == key_left, order[pos], -1)


def load_sp_maps():
    from astropy.io import fits
    import healpy as hp

    maps = {}
    for name, fn in SP_NAMES.items():
        with fits.open(STAGED / "sp_maps" / f"{fn}_{NSIDE_SP}_RING.fits.gz") as h:
            m = np.full(hp.nside2npix(NSIDE_SP), np.nan, np.float32)
            m[h[1].data["PIXEL"]] = h[1].data["SIGNAL"]
            maps[name] = m
    return maps


def conditions(ra, dec, maps):
    import healpy as hp

    pix = hp.ang2pix(NSIDE_SP, ra, dec, lonlat=True)
    out = {k: m[pix] for k, m in maps.items()}
    out["stars"] = np.log10(1 + out["stars"])
    return out


def truth_columns(flux, ext, T, fracdev, g):
    cols = {f"mag_{b}": luptitude(flux[:, i], SOFT_TRUE) for i, b in enumerate(BANDS)}
    cols.update({f"ext_{b}": ext[:, i] for i, b in enumerate(BANDS)})
    cols["size"] = np.arcsinh(T / 0.1)
    cols["fracdev"] = fracdev
    cols["e_abs"] = np.hypot(g[:, 0], g[:, 1])
    return cols


def add_margins(cols):
    for b in BANDS:
        cols[f"margin_{b}"] = cols[f"depth_{b}"] - (cols[f"mag_{b}"] + cols[f"ext_{b}"])
    return cols


def in_mask(ra, dec):
    """Inside the DES Y6 joint LSS-shear mask (MagLim++ footprint, bright-star and foreground holes removed).

    Training only on unmasked injections makes the label the selection *given* an unmasked position, the
    quantity a mock drawn inside the mask needs; masked holes are the mask's job, not the emulator's.
    """
    import healsparse as hsp

    mask = hsp.HealSparseMap.read(str(STAGED / "maglim_data" / MASK_FILE))
    out = np.zeros(len(ra), bool)
    for s in range(0, len(ra), 20_000_000):
        out[s:s + 20_000_000] = mask.get_values_pos(ra[s:s + 20_000_000], dec[s:s + 20_000_000], lonlat=True) > 0
    return out


def rotate(e, angle_rad):
    c, s = np.cos(2 * angle_rad), np.sin(2 * angle_rad)
    return np.stack([c * e[:, 0] - s * e[:, 1], s * e[:, 0] + c * e[:, 1]], -1)


def holdout(ra, dec):
    import healpy as hp

    pix = hp.ang2pix(NSIDE_HOLDOUT, ra, dec, lonlat=True)
    rng = np.random.default_rng(2026)
    is_test = rng.random(hp.nside2npix(NSIDE_HOLDOUT)) < TEST_FRACTION
    return is_test[pix]


# ---------------------------------------------------------------------------
# prepare
# ---------------------------------------------------------------------------


def prepare(n_train: int, n_test: int) -> None:
    t0 = time.time()
    WORK.mkdir(parents=True, exist_ok=True)
    inj = _mm("fiducial_injections")
    n = inj["ra"].shape[0]
    ra, dec = np.asarray(inj["ra"]), np.asarray(inj["dec"])
    good = ~np.asarray(inj["bad_zp"]) & np.all(np.isfinite(np.asarray(inj["flux"])), axis=1) & in_mask(ra, dec)
    maps = load_sp_maps()
    import healpy as hp
    pix = hp.ang2pix(NSIDE_SP, ra, dec, lonlat=True)
    for m in maps.values():
        good &= np.isfinite(m[pix])
    del pix
    is_test = holdout(ra, dec)
    print(f"injections {n:,}; usable {good.sum():,}; test fraction {is_test[good].mean():.3f} ({time.time()-t0:.0f} s)", flush=True)

    rng = np.random.default_rng(1)
    train_rows = np.sort(rng.choice(np.nonzero(good & ~is_test)[0], n_train, replace=False))
    test_rows = np.sort(rng.choice(np.nonzero(good & is_test)[0], n_test, replace=False))

    inj_key = _key(ra, dec)
    meas = _mm("fiducial_measured")
    meas_key = _index(_key(np.asarray(meas["ra"]), np.asarray(meas["dec"])))
    maglim = _mm("fiducial_maglim")
    mag_key = _index(_key(np.asarray(maglim["ra"]), np.asarray(maglim["dec"])))
    arms = {a: _mm(f"fiducial_arm_{a}") for a in ("1p", "1m", "2p", "2m")}
    arm_keys = {a: _index(_key(np.asarray(d["ra"]), np.asarray(d["dec"]))) for a, d in arms.items()}
    print(f"keys built ({time.time()-t0:.0f} s)", flush=True)

    gold = _gold_index()

    for split, rows in (("train", train_rows), ("test", test_rows)):
        table = _table(rows, inj, inj_key, meas, meas_key, maglim, mag_key, arms, arm_keys, maps, gold)
        np.savez(WORK / f"{split}.npz", **table)
        print(f"{split}: {len(rows):,} rows, {table['detected'].sum():,} detected, "
              f"{(table['maglim_bin'] >= 0).sum():,} in MagLim++ ({time.time()-t0:.0f} s)", flush=True)

    _response_summary(meas, meas_key, arms, arm_keys)
    print(f"done ({time.time()-t0:.0f} s)", flush=True)


def _table(rows, inj, inj_key, meas, meas_key, maglim, mag_key, arms, arm_keys, maps, gold):
    ra, dec = np.asarray(inj["ra"][rows]), np.asarray(inj["dec"][rows])
    flux = np.asarray(inj["flux"][rows], np.float64)
    cols = truth_columns(flux, np.asarray(inj["ext"][rows]), np.asarray(inj["T"][rows], np.float64),
                         np.asarray(inj["fracdev"][rows]), np.asarray(inj["g"][rows]))
    cols.update(conditions(ra, dec, maps))
    add_margins(cols)
    if gold is not None:
        cols.update(_blend(ra, dec, cols["mag_i"], gold))

    out = {k: np.asarray(v, np.float32) for k, v in cols.items()}
    out["ra"], out["dec"] = ra, dec
    out["tier"] = np.asarray(inj["tier"][rows])
    out["detected"] = np.asarray(inj["detected"][rows])
    key = inj_key[rows]

    j = _join(key, mag_key)
    out["maglim_bin"] = np.where(j >= 0, np.asarray(maglim["tomo_bin"])[np.maximum(j, 0)], -1).astype(np.int8)

    jm = _join(key, meas_key)
    assert np.all((jm >= 0) == out["detected"]), "detection label and measured join disagree"
    det = jm >= 0
    idx = jm[det]
    take = lambda name: _gather(meas[name], idx)
    mflux = take("flux").astype(np.float64)
    mferr = take("flux_err").astype(np.float64)
    o = {}
    for i, b in enumerate(BANDS):
        o[f"dmag_{b}"] = luptitude(mflux[:, i], SOFT_MEAS) - luptitude(flux[det, i], SOFT_MEAS)
        o[f"log_flux_err_{b}"] = np.log10(mferr[:, i])
    # Metadetect keeps S/N > 10 and T/T_PSF > 0.5; float32 storage puts a few values on the cut itself.
    o["log_s2n"] = np.log10(np.maximum(take("s2n") - 10.0, 1e-3))
    o["log_T_ratio"] = np.log10(np.maximum(take("T_ratio") - 0.5, 1e-4))
    for k, v in o.items():
        out[f"out_{k}"] = np.asarray(v, np.float32)
    out["meas_flux"] = mflux.astype(np.float32)
    out["meas_s2n"] = take("s2n")
    out["meas_T_ratio"] = take("T_ratio")
    out["e_obs"] = take("g")
    out["e_psf"] = take("psf_g")
    g_true = np.asarray(inj["g"][rows])[det]
    # The injected position angle is the deep-field one plus twice the catalogue `rotation` (degrees):
    # measured on bright, resolved injections, 93% of position-angle differences fall within 10 deg.
    theta = np.radians(2.0 * np.asarray(inj["rotation"][rows])[det].astype(np.float64))
    out["e_int"] = rotate(g_true, theta).astype(np.float32)

    r = np.full((det.sum(), 4), np.nan, np.float32)
    for c, arm in enumerate(("1p", "1m", "2p", "2m")):
        ja = _join(key[det], arm_keys[arm])
        ok = ja >= 0
        comp = 0 if arm[0] == "1" else 1
        r[ok, c] = _gather(arms[arm]["g"], ja[ok])[:, comp]
    out["e_arms"] = r
    return out


def _gather(mm, idx):
    """``mm[idx]`` for a memory map, reading rows in sorted order."""
    order = np.argsort(idx)
    vals = np.asarray(mm[idx[order]])
    out = np.empty_like(vals)
    out[order] = vals
    return out


def _response_summary(meas, meas_key, arms, arm_keys):
    """Catalogue-level metadetect responses: total, per-object mean, and selection part."""
    summary = {}
    g0 = np.asarray(meas["g"])
    for comp, (p, m) in enumerate((("1p", "1m"), ("2p", "2m"))):
        gp, gm = np.asarray(arms[p]["g"][:, comp], np.float64), np.asarray(arms[m]["g"][:, comp], np.float64)
        r_total = (gp.mean() - gm.mean()) / (2 * STEP)
        meas_rows = meas_key[0]
        jp, jm = _join(meas_rows, arm_keys[p]), _join(meas_rows, arm_keys[m])
        both = (jp >= 0) & (jm >= 0)
        r_gamma = np.mean(gp[jp[both]] - gm[jm[both]]) / (2 * STEP)
        summary[f"R{comp+1}{comp+1}"] = {"total": r_total, "shear": r_gamma, "selection": r_total - r_gamma,
                                         "n_plus": len(gp), "n_minus": len(gm), "n_both": int(both.sum())}
    summary["noshear_mean_e"] = g0.mean(axis=0).tolist()
    (WORK / "response_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


def _gold_index():
    """Gold i-band neighbours grouped by HEALPix pixel (nside 64, NEST) for blocked neighbour searches."""
    gold = _mm("gold")
    if not gold:
        return None
    import healpy as hp

    ra, dec, mag = np.asarray(gold["ra"]), np.asarray(gold["dec"]), np.asarray(gold["mag_i"])
    keep = np.isfinite(mag) & (mag > 10) & (mag < 30)
    ra, dec, mag = ra[keep], dec[keep], mag[keep]
    pix = hp.ang2pix(64, ra, dec, lonlat=True, nest=True)
    order = np.argsort(pix, kind="stable")
    bounds = np.searchsorted(pix[order], np.arange(hp.nside2npix(64) + 1))
    return {"ra": ra[order], "dec": dec[order], "mag": mag[order], "bounds": bounds}


_GOLD = {}


def _blend_pixel(task):
    import healpy as hp

    from narcissus.observe.transfer import neighbour_features

    p, ra, dec, mag = task
    gold = _GOLD
    nbr = np.concatenate([[p], hp.get_all_neighbours(64, p, nest=True)])
    idx = np.concatenate([np.arange(gold["bounds"][q], gold["bounds"][q + 1]) for q in nbr[nbr >= 0]])
    return neighbour_features(ra, dec, mag, gold["ra"][idx], gold["dec"][idx], gold["mag"][idx], radius_arcsec=5.0)


def _blend(ra, dec, mag, gold):
    """Real-sky blending features of each object from Y6 Gold neighbours, in parallel over HEALPix pixels."""
    import multiprocessing as mp

    import healpy as hp

    _GOLD.update(gold)
    pix = hp.ang2pix(64, ra, dec, lonlat=True, nest=True)
    order = np.argsort(pix, kind="stable")
    bounds = np.searchsorted(pix[order], np.unique(pix))
    groups = np.split(order, bounds[1:])
    tasks = [(int(pix[g[0]]), ra[g], dec[g], mag[g]) for g in groups]
    out = {k: np.empty(len(ra)) for k in BLEND_INPUTS}
    n_proc = int(os.environ.get("SLURM_CPUS_PER_TASK", 1))
    with mp.get_context("fork").Pool(n_proc) as pool:
        for g, f in zip(groups, pool.imap(_blend_pixel, tasks, chunksize=4)):
            for k in BLEND_INPUTS:
                out[k][g] = f[k]
    return out


# ---------------------------------------------------------------------------
# fit
# ---------------------------------------------------------------------------

MODEL_PATH = WORK / "des_y6_metadetect{}.npz"
MAGLIM_PATH = WORK / "des_y6_maglim_bin{}.npz"


def input_names(blend: bool) -> list[str]:
    """Emulator inputs, with or without the real-sky blending features."""
    return INPUTS if blend else [k for k in INPUTS if k not in BLEND_INPUTS]


def model_path(blend: bool) -> Path:
    return Path(str(MODEL_PATH).format("" if blend else "_noblend"))
N_MAGLIM_BINS = 6


def _jax():
    import jax

    jax.config.update("jax_enable_x64", True)
    return jax


def _columns(d, names, rows=slice(None)):
    return {k: np.asarray(d[k][rows], np.float32) for k in names}


def _inv_ninj_weights(ra: np.ndarray, dec: np.ndarray, cache_path: Path | None = None) -> np.ndarray:
    """Inverse injection count ``1 / N_inj`` per row, matching Balrog's unweighted sky population."""
    if cache_path is not None and cache_path.exists():
        w = np.load(cache_path)
        if len(w) == len(ra):
            return np.asarray(w, dtype=np.float32)
    inj = _mm("fiducial_injections")
    inj_id = np.asarray(inj["id"]).astype(np.int64)
    uid, cnt = np.unique(inj_id, return_counts=True)
    inj_idx = _index(_key(np.asarray(inj["ra"]), np.asarray(inj["dec"])))
    out = np.empty(len(ra), dtype=np.float32)
    for s in range(0, len(ra), 2_000_000):
        e = min(s + 2_000_000, len(ra))
        j = _join(_key(ra[s:e], dec[s:e]), inj_idx)
        ids = np.where(j >= 0, inj_id[np.maximum(j, 0)], -1)
        pu = np.clip(np.searchsorted(uid, ids), 0, len(uid) - 1)
        ninj = np.where(uid[pu] == ids, cnt[pu], 1).astype(np.float64)
        out[s:e] = (1.0 / ninj).astype(np.float32)
    if cache_path is not None:
        np.save(cache_path, out)
    return out


def _match_arm_observables(ra: np.ndarray, dec: np.ndarray) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """The `SHAPE_MEASURED` quantities in the plus and minus sheared arms, matched to unsheared rows.

    ``dmag_i`` comes without the true magnitude subtracted: it is the same in both arms.
    """
    kt = _key(ra, dec)
    n = len(kt)
    y = {k: np.full((n, 4), np.nan, dtype=np.float32) for k in SHAPE_MEASURED}
    for c, arm in enumerate(("1p", "1m", "2p", "2m")):
        ad = _mm(f"fiducial_arm_{arm}")
        j = _join(kt, _index(_key(np.asarray(ad["ra"]), np.asarray(ad["dec"]))))
        ok = j >= 0
        idx = j[ok]
        y["dmag_i"][ok, c] = luptitude(_gather(ad["flux_i"], idx).astype(np.float64), SOFT_MEAS)
        y["log_s2n"][ok, c] = np.log10(np.maximum(_gather(ad["s2n"], idx).astype(np.float64) - 10.0, 1e-3))
        y["log_T_ratio"][ok, c] = np.log10(np.maximum(_gather(ad["T_ratio"], idx).astype(np.float64) - 0.5, 1e-4))
    return {k: v[:, [0, 2]] for k, v in y.items()}, {k: v[:, [1, 3]] for k, v in y.items()}


def _fit_response_and_coupling(
    d,
    det: np.ndarray,
    inp_det: dict[str, np.ndarray],
    y_det: dict[str, np.ndarray],
    r_sel: float,
    key_resp,
    key_coup,
    steps: int,
    n_coupling: int = 10_000_000,
):
    """Fit ``1 / N_inj``-weighted `ShearResponse` (given ``y_det`` too) and `ShearCoupling` on training-sky detections."""
    from narcissus.observe import transfer

    w_det = _inv_ninj_weights(d["ra"][det], d["dec"][det], WORK / "train_det_pop_weight.npy")
    arms = d["e_arms"]
    has_pair = (np.isfinite(arms[:, 0]) & np.isfinite(arms[:, 1])) | (np.isfinite(arms[:, 2]) & np.isfinite(arms[:, 3]))
    response = transfer.fit_shear_response(
        {k: v[has_pair] for k, v in {**inp_det, **y_det}.items()},
        arms[has_pair][:, [0, 2]],
        arms[has_pair][:, [1, 3]],
        step=STEP,
        selection=r_sel,
        weight=w_det[has_pair],
        hidden=(64, 64),
        weight_decay=3e-4,
        key=key_resp,
        steps=steps,
    )

    # Fit how far the measured quantities move under shear along the measured ellipticity.
    rng = np.random.default_rng(17)
    pair_idx = np.flatnonzero(has_pair)
    if len(pair_idx) > n_coupling:
        sub = np.sort(rng.choice(pair_idx, n_coupling, replace=False))
    else:
        sub = pair_idx
    det_rows = np.flatnonzero(det)[sub]
    y_plus, y_minus = _match_arm_observables(d["ra"][det_rows], d["dec"][det_rows])
    clear = np.all([lim + 10.0 ** y_det[k][sub] > (1 + LIMIT_MARGIN) * lim for k, lim in LIMITS.items()], axis=0)
    coupling = transfer.fit_shear_coupling(
        # The shift is smooth, and its noise per galaxy is large: conditions, colors and blending as inputs only add scatter between seeds.
        {k: v[sub] for k, v in {"mag_i": inp_det["mag_i"], "size": inp_det["size"], **y_det}.items()},
        e_plus=arms[sub][:, [0, 2]],
        e_minus=arms[sub][:, [1, 3]],
        y_plus=y_plus,
        y_minus=y_minus,
        step=STEP,
        weight=np.where(clear, w_det[sub], 0.0),
        hidden=(32, 32),
        steps=min(steps, 25_000),
        batch_size=65_536,  # the shift of one galaxy is far below its noise
        limits=LIMITS,
        key=key_coup,
    )
    return response, coupling, int(has_pair.sum())


def fit(steps: int, blend: bool) -> None:
    jax = _jax()
    from narcissus.observe import transfer

    d = np.load(WORK / "train.npz")
    inputs = _columns(d, input_names(blend))
    det = d["detected"]
    keys = jax.random.split(jax.random.key(0), 5 + N_MAGLIM_BINS)
    timing = {}

    t = time.time()
    detection = transfer.fit_detection(inputs, det, key=keys[0], steps=steps)
    jax.block_until_ready(detection.params)
    timing["detection_s"] = time.time() - t

    inp_det = {k: v[det] for k, v in inputs.items()}
    outputs = {k: d[f"out_{k}"] for k in OUTPUTS}
    t = time.time()
    # A larger mixture than the default: 16 components and 256-wide layers, trained 4x longer, halve the
    # faint-end (i > 23.5) median offsets of the default model (validation/results/transfer_mdn_capacity.json).
    measurement = transfer.fit_measurement(inp_det, outputs, key=keys[1], n_components=16, hidden=(256, 256, 256),
                                           steps=4 * steps)
    jax.block_until_ready(measurement.params)
    timing["measurement_s"] = time.time() - t

    t = time.time()
    y_det = {k: outputs[k] for k in SHAPE_MEASURED}
    shapes = transfer.fit_shapes({**inp_det, **y_det}, d["e_int"], d["e_psf"], d["e_obs"], key=keys[2], steps=steps)
    timing["shapes_s"] = time.time() - t

    summary = json.loads((WORK / "response_summary.json").read_text())
    r_sel = 0.5 * (summary["R11"]["selection"] + summary["R22"]["selection"])
    t = time.time()
    response, coupling, n_resp = _fit_response_and_coupling(
        d, det, inp_det, y_det, r_sel, keys[3], keys[4], steps
    )
    jax.block_until_ready(response.params)
    timing["response_and_coupling_s"] = time.time() - t
    transfer.save(transfer.TransferModel(detection, measurement, shapes, response, coupling), model_path(blend))
    suffix = "" if blend else "_noblend"

    for b in range(N_MAGLIM_BINS if blend else 0):
        t = time.time()
        sel = transfer.fit_detection(inputs, d["maglim_bin"] == b, key=keys[5 + b], steps=steps)
        transfer.save(transfer.TransferModel(sel), str(MAGLIM_PATH).format(b))
        timing[f"maglim_bin{b}_s"] = time.time() - t

    timing.update(n_train=int(len(det)), n_train_detected=int(det.sum()), n_response=n_resp,
                  steps=steps,
                  devices=str(jax.devices()))
    (WORK / f"fit_summary{suffix}.json").write_text(json.dumps(timing, indent=2))
    print(json.dumps(timing, indent=2), flush=True)


def fit_response(steps: int, blend: bool) -> None:
    """Refit only ``response`` and ``coupling`` with ``1 / N_inj`` weights onto the existing emulator."""
    jax = _jax()
    from narcissus.observe import transfer

    mpath = model_path(blend)
    backup = mpath.with_name(mpath.stem + "_unweighted_backup.npz")
    if mpath.exists() and not backup.exists():
        import shutil

        shutil.copy2(mpath, backup)
        print(f"Backed up existing model to {backup}", flush=True)

    model = transfer.load(mpath)
    d = np.load(WORK / "train.npz")
    det = d["detected"]
    inp_det = _columns(d, input_names(blend), rows=det)
    summary = json.loads((WORK / "response_summary.json").read_text())
    r_sel = 0.5 * (summary["R11"]["selection"] + summary["R22"]["selection"])
    k_resp, k_coup = jax.random.split(jax.random.key(3), 2)
    t0 = time.time()
    response, coupling, n_resp = _fit_response_and_coupling(
        d, det, inp_det, {k: d[f"out_{k}"] for k in SHAPE_MEASURED}, r_sel, k_resp, k_coup, steps
    )
    jax.block_until_ready(response.params)
    updated = transfer.TransferModel(model.detection, model.measurement, model.shapes, response, coupling)
    transfer.save(updated, mpath)
    print(f"Refitted response + coupling on {n_resp:,} paired detections in {time.time() - t0:.1f}s -> {mpath}", flush=True)


# ---------------------------------------------------------------------------
# check
# ---------------------------------------------------------------------------


def _chunked(fn, n, size=250_000):
    parts = [fn(slice(s, min(s + size, n))) for s in range(0, n, size)]
    if isinstance(parts[0], dict):
        return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    return np.concatenate(parts)


def _auc(p, y):
    ranks = np.empty(len(p))
    ranks[np.argsort(p)] = np.arange(1, len(p) + 1)
    n1 = y.sum()
    return float((ranks[y].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1)))


def _reliability(p, y, n_bins=20):
    edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, n_bins - 1)
    n = np.bincount(idx, minlength=n_bins)
    mp = np.bincount(idx, p, minlength=n_bins) / np.maximum(n, 1)
    fy = np.bincount(idx, y, minlength=n_bins) / np.maximum(n, 1)
    return mp, fy, n


def detection_metrics(p, y):
    mp, fy, n = _reliability(p, y)
    ece = float(np.sum(n * np.abs(mp - fy)) / n.sum())
    eps = 1e-7
    return {
        "brier": float(np.mean((p - y) ** 2)),
        "log_loss": float(-np.mean(y * np.log(p + eps) + (1 - y) * np.log(1 - p + eps))),
        "auc": _auc(p, y),
        "ece": ece,
        "max_reliability_offset": float(np.max(np.abs(mp - fy)[n > 1000])),
        "mean_p": float(p.mean()),
        "detected_fraction": float(y.mean()),
        "reliability": {"mean_p": mp.tolist(), "frequency": fy.tolist(), "count": n.tolist()},
    }


def completeness_curves(p, y, mag, depth, edges):
    terciles = np.quantile(depth, [0, 1 / 3, 2 / 3, 1])
    out = {"edges": edges.tolist(), "depth_terciles": terciles.tolist(), "observed": [], "predicted": [], "count": []}
    for lo, hi in zip(terciles[:-1], terciles[1:]):
        sel = (depth >= lo) & (depth <= hi)
        idx = np.digitize(mag[sel], edges) - 1
        ok = (idx >= 0) & (idx < len(edges) - 1)
        n = np.bincount(idx[ok], minlength=len(edges) - 1)
        out["observed"].append((np.bincount(idx[ok], y[sel][ok], minlength=len(edges) - 1) / np.maximum(n, 1)).tolist())
        out["predicted"].append((np.bincount(idx[ok], p[sel][ok], minlength=len(edges) - 1) / np.maximum(n, 1)).tolist())
        out["count"].append(n.tolist())
    return out


def conditional_quantiles(x, y, edges, q=(0.16, 0.5, 0.84)):
    idx = np.digitize(x, edges) - 1
    res = np.full((len(edges) - 1, len(q)), np.nan)
    for i in range(len(edges) - 1):
        v = y[idx == i]
        if len(v) > 200:
            res[i] = np.quantile(v, q)
    return res


def source_cuts(mag, s2n, t_ratio):
    """DES Y6 source magnitude and colour cuts (Yin et al. 2025, Eq. 1) on measured magnitudes."""
    g, r, i, z = mag.T
    ok = (g > 15.2) & (r > 15.2) & (z > 15.2) & (i > 18.2) & (i < 24.7)
    for c in (g - r, r - i, i - z):
        ok &= (c > -1.5) & (c < 4)
    return ok & (s2n > 10) & (t_ratio > 0.5)


def check(blend: bool) -> None:
    jax = _jax()
    from narcissus.observe import transfer

    d = np.load(WORK / "test.npz")
    model = transfer.load(model_path(blend))
    suffix = "" if blend else "_noblend"
    n = len(d["detected"])
    y = d["detected"]
    inputs = _columns(d, input_names(blend))
    res = {"n_test": int(n), "n_test_detected": int(y.sum())}

    p_fn = jax.jit(lambda inp: transfer.detection_probability(model.detection, inp))
    p = _chunked(lambda s: np.asarray(p_fn({k: v[s] for k, v in inputs.items()})), n)
    res["detection"] = detection_metrics(p, y)
    mag_edges = np.arange(18.0, 27.01, 0.25)
    res["completeness"] = completeness_curves(p, y, d["mag_i"], d["depth_i"], mag_edges)

    # Measured quantities: probability integral transform and conditional quantiles on detected objects.
    inp_det = {k: v[y] for k, v in inputs.items()}
    outputs = {k: d[f"out_{k}"] for k in OUTPUTS}
    nd = int(y.sum())
    pit_fn = jax.jit(lambda inp, out: transfer.measurement_marginal_cdf(model.measurement, inp, out))
    pit = _chunked(lambda s: {k: np.asarray(v) for k, v in pit_fn({k: v[s] for k, v in inp_det.items()},
                                                                   {k: v[s] for k, v in outputs.items()}).items()}, nd)
    samp_fn = jax.jit(lambda inp, u, z: transfer.sample_measurement(model.measurement, inp, u, z))
    def _samp_chunk(s):
        n_s = s.stop - s.start
        k_u, k_z = jax.random.split(jax.random.key(s.start))
        u = jax.random.uniform(k_u, (n_s,))
        z = jax.random.normal(k_z, (n_s, len(OUTPUTS)))
        return {k: np.asarray(v) for k, v in samp_fn({k: v[s] for k, v in inp_det.items()}, u, z).items()}
    samp = _chunked(_samp_chunk, nd)
    res["pit"] = {}
    for k in OUTPUTS:
        h = np.histogram(pit[k], bins=20, range=(0, 1))[0] / nd * 20
        ks = float(np.max(np.abs(np.sort(pit[k]) - (np.arange(nd) + 0.5) / nd)))
        res["pit"][k] = {"hist": h.tolist(), "ks": ks, "max_hist_dev": float(np.max(np.abs(h - 1)))}
    res["conditional"] = {}
    mag_i_det = d["mag_i"][y]
    q_edges = np.arange(18.0, 25.51, 0.5)
    for k in OUTPUTS:
        res["conditional"][k] = {
            "edges": q_edges.tolist(),
            "observed": conditional_quantiles(mag_i_det, outputs[k], q_edges).tolist(),
            "emulated": conditional_quantiles(mag_i_det, samp[k], q_edges).tolist(),
        }
    def ranks(x):
        r = np.empty(len(x))
        r[np.argsort(x)] = np.arange(len(x))
        return r

    obs_mat = np.stack([ranks(outputs[k]) for k in OUTPUTS])
    emu_mat = np.stack([ranks(samp[k]) for k in OUTPUTS])
    res["output_rank_correlation"] = {"observed": np.corrcoef(obs_mat).tolist(), "emulated": np.corrcoef(emu_mat).tolist()}
    tail_q = [1e-5, 1e-4, 1e-3, 0.999, 0.9999, 0.99999]
    res["tails"] = {k: {"q": tail_q, "observed": np.quantile(outputs[k], tail_q).tolist(),
                        "emulated": np.quantile(samp[k], tail_q).tolist(),
                        "max_abs_standardised_emulated": float(np.max(np.abs(samp[k] - outputs[k].mean())) / outputs[k].std()),
                        "max_abs_standardised_observed": float(np.max(np.abs(outputs[k] - outputs[k].mean())) / outputs[k].std())}
                    for k in OUTPUTS}

    # Shapes and response.
    e_int, e_psf, e_obs = d["e_int"], d["e_psf"], d["e_obs"]
    e_fn = jax.jit(lambda inp, ei, ep, z_s: transfer.sample_shapes(model.shapes, inp, ei, ep, z_s))
    drawn = {**inp_det, **{k: samp[k] for k in SHAPE_MEASURED}}
    e_emu = _chunked(lambda s: np.asarray(e_fn({k: v[s] for k, v in drawn.items()}, e_int[s], e_psf[s],
                                                jax.random.normal(jax.random.key(7 + s.start), (s.stop - s.start, 2)))), nd)
    def leakage(e):
        return [float(np.polyfit(e_psf[:, c], e[:, c], 1)[0]) for c in (0, 1)]
    def slope_int(e):
        return [float(np.sum(e[:, c] * e_int[:, c]) / np.sum(e_int[:, c] ** 2)) for c in (0, 1)]
    res["shapes"] = {
        "std_observed": e_obs.std(axis=0).tolist(), "std_emulated": e_emu.std(axis=0).tolist(),
        "leakage_observed": leakage(e_obs), "leakage_emulated": leakage(e_emu),
        "slope_on_intrinsic_observed": slope_int(e_obs), "slope_on_intrinsic_emulated": slope_int(e_emu),
        "abs_e_quantiles_observed": np.quantile(np.hypot(*e_obs.T), [0.1, 0.5, 0.9]).tolist(),
        "abs_e_quantiles_emulated": np.quantile(np.hypot(*e_emu.T), [0.1, 0.5, 0.9]).tolist(),
    }
    arms = d["e_arms"]
    ok = np.all(np.isfinite(arms), axis=1)
    r_obj = (arms[ok][:, 0] - arms[ok][:, 1] + arms[ok][:, 2] - arms[ok][:, 3]) / (4 * STEP)
    r_fn = jax.jit(lambda inp: transfer._evaluate(model.response, inp)[:, 0])
    inp_y = {**inp_det, **{k: outputs[k] for k in SHAPE_MEASURED}}
    inp_ok = {k: v[ok] for k, v in inp_y.items()}
    r_emu = _chunked(lambda s: np.asarray(r_fn({k: v[s] for k, v in inp_ok.items()})), int(ok.sum()))
    s2n_edges = np.array([10, 15, 20, 30, 50, 100, 300, 1e5])
    sb = np.digitize(d["meas_s2n"][ok], s2n_edges) - 1

    # Also evaluate 1/N_inj-weighted 2-arm paired response (matching the unweighted sky population).
    w_test_det = _inv_ninj_weights(d["ra"][y], d["dec"][y], WORK / "test_det_pop_weight.npy").astype(np.float64)
    ok1 = np.isfinite(arms[:, 0]) & np.isfinite(arms[:, 1])
    ok2 = np.isfinite(arms[:, 2]) & np.isfinite(arms[:, 3])
    cnt_p = ok1.astype(np.float64) + ok2.astype(np.float64)
    has_p = cnt_p > 0
    r_pair = (
        np.where(ok1, (arms[:, 0] - arms[:, 1]) / (2 * STEP), 0.0)
        + np.where(ok2, (arms[:, 2] - arms[:, 3]) / (2 * STEP), 0.0)
    )[has_p] / cnt_p[has_p]
    w_pair = w_test_det[has_p] * (0.5 * cnt_p[has_p])
    inp_hp = {k: v[has_p] for k, v in inp_y.items()}
    r_emu_hp = _chunked(lambda s: np.asarray(r_fn({k: v[s] for k, v in inp_hp.items()})), int(has_p.sum()))
    sb_hp = np.digitize(d["meas_s2n"][has_p], s2n_edges) - 1
    w_obs_mean = float(np.average(r_pair, weights=w_pair))
    w_obs_err = float(np.sqrt(np.sum((w_pair * (r_pair - w_obs_mean)) ** 2)) / np.sum(w_pair))
    w_emu_mean = float(np.average(r_emu_hp, weights=w_pair))
    w_by_s2n_obs, w_by_s2n_err, w_by_s2n_emu = [], [], []
    for i in range(len(s2n_edges) - 1):
        mi = sb_hp == i
        wi = w_pair[mi]
        m_o = float(np.average(r_pair[mi], weights=wi))
        w_by_s2n_obs.append(m_o)
        w_by_s2n_err.append(float(np.sqrt(np.sum((wi * (r_pair[mi] - m_o)) ** 2)) / np.sum(wi)))
        w_by_s2n_emu.append(float(np.average(r_emu_hp[mi], weights=wi)))

    res["response"] = {
        "mean_observed": float(r_obj.mean()), "mean_observed_err": float(r_obj.std() / np.sqrt(len(r_obj))),
        "mean_emulated": float(r_emu.mean()), "s2n_edges": s2n_edges.tolist(),
        "by_s2n_observed": [float(r_obj[sb == i].mean()) for i in range(len(s2n_edges) - 1)],
        "by_s2n_observed_err": [float(r_obj[sb == i].std() / np.sqrt(max((sb == i).sum(), 1))) for i in range(len(s2n_edges) - 1)],
        "by_s2n_emulated": [float(r_emu[sb == i].mean()) for i in range(len(s2n_edges) - 1)],
        "weighted_mean_observed": w_obs_mean, "weighted_mean_observed_err": w_obs_err,
        "weighted_mean_emulated": w_emu_mean,
        "weighted_by_s2n_observed": w_by_s2n_obs, "weighted_by_s2n_observed_err": w_by_s2n_err,
        "weighted_by_s2n_emulated": w_by_s2n_emu,
        "has_coupling": model.coupling is not None,
        "selection": float(model.response.selection),
    }

    # Source-sample density against survey properties on the held-out footprint: Balrog against emulator.
    photometry = transfer.TransferModel(model.detection, model.measurement)
    apply_fn = jax.jit(lambda inp, lat: transfer.apply(photometry, inp, lat, selection="expected"))
    emu = _chunked(lambda s: {k: np.asarray(v) for k, v in apply_fn(
        {k: v[s] for k, v in inputs.items()},
        transfer.draw_latents(jax.random.key(11 + s.start), photometry, s.stop - s.start),
    ).items()}, n)
    true_flux = np.stack([flux_from_luptitude(d[f"mag_{b}"], SOFT_TRUE) for b in BANDS], -1)
    emu_mag = np.stack([luptitude(flux_from_luptitude(luptitude(true_flux[:, i], SOFT_MEAS) + emu[f"dmag_{b}"],
                                                       SOFT_MEAS), SOFT_TRUE) for i, b in enumerate(BANDS)], -1)
    emu_sel = emu["weight"] * source_cuts(emu_mag, 10 + 10 ** np.minimum(emu["log_s2n"], 10),
                                          0.5 + 10 ** np.minimum(emu["log_T_ratio"], 10))
    obs_mag = np.full((n, 4), np.nan)
    obs_mag[y] = luptitude(d["meas_flux"].astype(np.float64), SOFT_TRUE)
    obs_sel = np.zeros(n)
    obs_sel[y] = source_cuts(obs_mag[y], d["meas_s2n"], d["meas_T_ratio"])
    res["source_density_vs_sp"] = {}
    for sp_name in ("depth_i", "depth_g", "fwhm_i", "fwhm_r", "sky_i", "airmass", "ext_r", "stars", "blend_flux"):
        if sp_name not in d.files:
            continue
        v = d[sp_name]
        edges = np.unique(np.quantile(v, np.linspace(0, 1, 11)))
        nb = len(edges) - 1
        idx = np.clip(np.digitize(v, edges) - 1, 0, nb - 1)
        cnt = np.bincount(idx, minlength=nb)
        o = np.bincount(idx, obs_sel, minlength=nb) / cnt
        e = np.bincount(idx, emu_sel, minlength=nb) / cnt
        res["source_density_vs_sp"][sp_name] = {
            "centers": [float(np.median(v[idx == i])) for i in range(nb)],
            "observed": (o / (obs_sel.sum() / n)).tolist(), "emulated": (e / (emu_sel.sum() / n)).tolist(),
            "observed_err": (np.sqrt(np.bincount(idx, obs_sel, minlength=nb)) / cnt / (obs_sel.sum() / n)).tolist(),
        }
    res["source_fraction"] = {"observed": float(obs_sel.mean()), "emulated": float(emu_sel.mean())}

    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"transfer_validation{suffix}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k in ("detection", "source_fraction", "response", "shapes")},
                     indent=1, default=str)[:6000], flush=True)


# ---------------------------------------------------------------------------
# sp: predicted MagLim++ density trends against survey properties
# ---------------------------------------------------------------------------

NSIDE_TREND = 512
NSIDE_JK = 8
N_DRAWS = 6          # deep-field objects drawn per random position
BLEND_REF_MAG = 22.0
SP_TRENDS = ("depth_i", "depth_g", "depth_r", "depth_z", "fwhm_i", "fwhm_g", "sky_i", "sky_g", "airmass", "ebv", "stars")


def _uniform_randoms(n, rng):
    import healsparse as hsp

    mask = hsp.HealSparseMap.read(str(STAGED / "maglim_data" / MASK_FILE))
    ra, dec = hsp.make_uniform_randoms_fast(mask, n, rng=np.random.RandomState(int(rng.integers(2**31))))
    frac = mask.get_values_pos(ra, dec, lonlat=True)
    keep = rng.random(len(ra)) < frac
    return ra[keep], dec[keep], mask


def _rescale_blend(ref, mag):
    """Blending features for objects of magnitude ``mag`` from those computed at ``BLEND_REF_MAG``."""
    ratio = (10 ** ref["blend_flux"] - 1) * 10 ** (0.4 * (mag - BLEND_REF_MAG))
    none = ref["blend_dmag"] >= 10
    return {"blend_flux": np.log10(1 + ratio), "blend_dist": ref["blend_dist"],
            "blend_dmag": np.where(none, 10.0, ref["blend_dmag"] + BLEND_REF_MAG - mag)}


def _reddening_coefficients(d):
    """Least-squares ``A_b = R_b E(B-V)`` between Balrog's applied extinction and the CSFD map."""
    return {b: float(np.sum(d[f"ext_{b}"] * d["ebv"]) / np.sum(d["ebv"] ** 2)) for b in BANDS}


def _balrog_direct(mask_pix_ok):
    """Balrog's own MagLim++ selection per trend pixel and bin, for all injections and the unweighted tier."""
    import healpy as hp

    inj = _mm("fiducial_injections")
    maglim = _mm("fiducial_maglim")
    ra, dec = np.asarray(inj["ra"]), np.asarray(inj["dec"])
    good = ~np.asarray(inj["bad_zp"]) & in_mask(ra, dec)
    pix = hp.ang2pix(NSIDE_TREND, ra, dec, lonlat=True)
    good &= mask_pix_ok[pix]
    j = _join(_key(ra, dec), _index(_key(np.asarray(maglim["ra"]), np.asarray(maglim["dec"]))))
    tb = np.where(j >= 0, np.asarray(maglim["tomo_bin"])[np.maximum(j, 0)], -1)
    npix = hp.nside2npix(NSIDE_TREND)
    tier0 = np.asarray(inj["tier"]) == 0
    out = {}
    for name, rows in (("all", good), ("tier0", good & tier0)):
        n_inj = np.bincount(pix[rows], minlength=npix).astype(float)
        sel = {b: np.bincount(pix[rows & (tb == b)], minlength=npix).astype(float) for b in range(N_MAGLIM_BINS)}
        out[name] = (n_inj, sel)
    return out


def _trend(sp_pix, weight_pix, num_pix, den_pix, regions, n_bins=10):
    """``n/<n>`` in quantile bins of a survey property, with delete-one-region jackknife errors."""
    ok = (weight_pix > 0) & np.isfinite(sp_pix)
    edges = np.quantile(sp_pix[ok], np.linspace(0, 1, n_bins + 1), weights=weight_pix[ok], method="inverted_cdf")
    idx = np.clip(np.digitize(sp_pix, edges) - 1, 0, n_bins - 1)
    idx[~ok] = n_bins

    def ratio(mask):
        num = np.bincount(idx[mask], num_pix[mask], minlength=n_bins + 1)[:n_bins]
        den = np.bincount(idx[mask], den_pix[mask], minlength=n_bins + 1)[:n_bins]
        return (num / den) / (num.sum() / den.sum())

    full = ratio(ok)
    reg = np.unique(regions[ok])
    jk = np.array([ratio(ok & (regions != r)) for r in reg])
    err = np.sqrt((len(reg) - 1) / len(reg) * np.sum((jk - jk.mean(0)) ** 2, axis=0))
    centers = np.array([np.average(sp_pix[idx == i], weights=weight_pix[idx == i]) for i in range(n_bins)])
    return centers, full, err


def sp(n_random: int) -> None:
    import healpy as hp

    t0 = time.time()
    rng = np.random.default_rng(3)
    ra, dec, mask = _uniform_randoms(n_random, rng)
    maps = load_sp_maps()
    cond = conditions(ra, dec, maps)
    ok = np.all([np.isfinite(v) for v in cond.values()], axis=0)
    ra, dec = ra[ok], dec[ok]
    cond = {k: v[ok] for k, v in cond.items()}
    print(f"{len(ra):,} uniform randoms in the MagLim++ mask ({time.time()-t0:.0f} s)", flush=True)

    tr = np.load(WORK / "train.npz")
    r_b = _reddening_coefficients({k: tr[k] for k in [f"ext_{b}" for b in BANDS] + ["ebv"]})
    # Neighbour summaries depend only on position: compute them once for a reference magnitude and
    # rescale to each drawn object (blend_flux through the flux ratio, blend_dmag through the offset).
    ref = _blend(ra, dec, np.full(len(ra), BLEND_REF_MAG), _gold_index())
    populations = {"tier0": np.nonzero(tr["tier"] == 0)[0], "all": np.arange(len(tr["tier"]))}
    print(f"neighbour summaries; populations of {len(populations['tier0']):,} unweighted and "
          f"{len(populations['all']):,} weighted-tier deep-field injections; R_b = {r_b} ({time.time()-t0:.0f} s)",
          flush=True)

    jax = _jax()
    from narcissus.observe import transfer

    pix = hp.ang2pix(NSIDE_TREND, ra, dec, lonlat=True)
    npix = hp.nside2npix(NSIDE_TREND)
    n_rand = np.bincount(pix, minlength=npix).astype(float)
    selectors = [transfer.load(str(MAGLIM_PATH).format(b)).detection for b in range(N_MAGLIM_BINS)]
    fns = [jax.jit(lambda inp, sel=sel: transfer.detection_probability(sel, inp)) for sel in selectors]
    pred = {name: {b: np.zeros((N_DRAWS, npix)) for b in range(N_MAGLIM_BINS)} for name in populations}
    for name, pop in populations.items():
        for k in range(N_DRAWS):
            draw = pop[rng.integers(0, len(pop), len(ra))]
            cols = {c: tr[c][draw] for c in TRUTH_INPUTS}
            cols.update(cond)
            cols.update({f"ext_{b}": r_b[b] * cond["ebv"] for b in BANDS})
            add_margins(cols)
            cols.update(_rescale_blend(ref, cols["mag_i"]))
            inp = {c: np.asarray(cols[c], np.float32) for c in INPUTS}
            for b, fn in enumerate(fns):
                p = _chunked(lambda s: np.asarray(fn({c: v[s] for c, v in inp.items()})), len(ra))
                pred[name][b][k] = np.bincount(pix, p, minlength=npix)
    sp_pix = {k: np.bincount(pix, cond[k], minlength=npix) / np.maximum(n_rand, 1) for k in SP_TRENDS}
    print(f"emulated selection probabilities ({time.time()-t0:.0f} s)", flush=True)

    data = np.load(STAGED / "maglim_data" / "maglim.npz")
    in_mask = mask.get_values_pos(data["ra"], data["dec"], lonlat=True) > 0
    dpix = hp.ang2pix(NSIDE_TREND, data["ra"][in_mask], data["dec"][in_mask], lonlat=True)
    dbin = data["tomo_bin"][in_mask]
    dw = data["weight"][in_mask].astype(float)
    counts = {b: np.bincount(dpix[dbin == b], minlength=npix).astype(float) for b in range(N_MAGLIM_BINS)}
    wsum = {b: np.bincount(dpix[dbin == b], dw[dbin == b], minlength=npix) for b in range(N_MAGLIM_BINS)}
    balrog = _balrog_direct(n_rand > 0)
    print(f"data and Balrog per-pixel counts ({time.time()-t0:.0f} s)", flush=True)

    theta, phi = hp.pix2ang(NSIDE_TREND, np.arange(npix))
    regions = hp.ang2pix(NSIDE_JK, theta, phi)
    samples = {f"bin{b}": [b] for b in range(N_MAGLIM_BINS)}
    samples["all"] = list(range(N_MAGLIM_BINS))
    res = {"n_random": int(len(ra)), "reddening_coefficients": r_b, "n_regions": int(len(np.unique(regions[n_rand > 0]))),
           "trends": {}, "chi2": {}}
    for name, bins in samples.items():
        cnt = sum(counts[b] for b in bins)
        ws = sum(wsum[b] for b in bins)
        res["trends"][name] = {}
        res["chi2"][name] = {}
        for k in SP_TRENDS:
            c, data_r, err = _trend(sp_pix[k], n_rand, cnt, n_rand, regions)
            _, weighted_r, _ = _trend(sp_pix[k], n_rand, ws, n_rand, regions)
            tr_k = {"center": c.tolist(), "data": data_r.tolist(), "data_err": err.tolist(),
                    "data_weighted": weighted_r.tolist(), "des_weight_model": (data_r / weighted_r).tolist()}
            chi = {"data_vs_flat": float(np.sum(((data_r - 1) / err) ** 2))}
            for pop in pred:
                draws = np.array([_trend(sp_pix[k], n_rand, sum(pred[pop][b][i] for b in bins), n_rand, regions)[1]
                                  for i in range(N_DRAWS)])
                _, emu_r, _ = _trend(sp_pix[k], n_rand, sum(pred[pop][b].sum(0) for b in bins), n_rand, regions)
                emu_err = draws.std(0, ddof=1) / np.sqrt(N_DRAWS)
                n_inj, bal = balrog[pop]
                _, bal_r, bal_err = _trend(sp_pix[k], n_rand, sum(bal[b] for b in bins), n_inj, regions)
                tr_k.update({f"emulator_{pop}": emu_r.tolist(), f"emulator_{pop}_err": emu_err.tolist(),
                             f"balrog_{pop}": bal_r.tolist(), f"balrog_{pop}_err": bal_err.tolist()})
                chi[f"data_vs_emulator_{pop}"] = float(np.sum(((data_r - emu_r) / np.hypot(err, emu_err)) ** 2))
                chi[f"data_vs_balrog_{pop}"] = float(np.sum(((data_r - bal_r) / np.hypot(err, bal_err)) ** 2))
                chi[f"balrog_vs_emulator_{pop}"] = float(np.sum(((bal_r - emu_r) / np.hypot(bal_err, emu_err)) ** 2))
            res["trends"][name][k] = tr_k
            res["chi2"][name][k] = chi
    tot = {m: float(np.sum([res["chi2"]["all"][k][m] for k in SP_TRENDS])) for m in res["chi2"]["all"][SP_TRENDS[0]]}
    res["chi2_all_sum"] = tot
    res["n_dof_all"] = 10 * len(SP_TRENDS)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "transfer_sp_trends.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(tot, indent=1), f"({time.time()-t0:.0f} s)", flush=True)


# ---------------------------------------------------------------------------
# magnification: number-count response to a +2% magnification
# ---------------------------------------------------------------------------

DKAPPA = 0.01  # Balrog's magnification run scales flux and area by 1 + 2 dkappa


def _features(inj, rows, maps, gold):
    ra, dec = np.asarray(inj["ra"][rows]), np.asarray(inj["dec"][rows])
    cols = truth_columns(np.asarray(inj["flux"][rows], np.float64), np.asarray(inj["ext"][rows]),
                         np.asarray(inj["T"][rows], np.float64), np.asarray(inj["fracdev"][rows]),
                         np.asarray(inj["g"][rows]))
    cols.update(conditions(ra, dec, maps))
    add_margins(cols)
    cols.update(_blend(ra, dec, cols["mag_i"], gold))
    return cols, np.asarray(inj["T"][rows], np.float64)


def magnification() -> None:
    """Compare ``C = (N_mag - N) / (N dkappa)`` from Balrog's paired run with the emulator's response."""
    t0 = time.time()
    fid, mag = _mm("fiducial_injections"), _mm("magnification_injections")
    mra, mdec = np.asarray(mag["ra"]), np.asarray(mag["dec"])
    jf = _join(_key(mra, mdec), _index(_key(np.asarray(fid["ra"]), np.asarray(fid["dec"]))))
    maps = load_sp_maps()
    import healpy as hp

    pix = hp.ang2pix(NSIDE_SP, mra, mdec, lonlat=True)
    ok = (jf >= 0) & ~np.asarray(mag["bad_zp"]) & holdout(mra, mdec) & in_mask(mra, mdec)
    for m in maps.values():
        ok &= np.isfinite(m[pix])
    rows = np.nonzero(ok)[0]
    labels = {"metadetect": (np.asarray(fid["detected"])[jf[rows]], np.asarray(mag["detected"])[rows])}
    for prefix, src, index_rows in (("fiducial", fid, jf[rows]), ("magnification", mag, rows)):
        ml = _mm(f"{prefix}_maglim")
        j = _join(_key(np.asarray(src["ra"])[index_rows], np.asarray(src["dec"])[index_rows]),
                  _index(_key(np.asarray(ml["ra"]), np.asarray(ml["dec"]))))
        tb = np.where(j >= 0, np.asarray(ml["tomo_bin"])[np.maximum(j, 0)], -1)
        for b in range(N_MAGLIM_BINS):
            labels.setdefault(f"maglim_bin{b}", [None, None])
            labels[f"maglim_bin{b}"][0 if prefix == "fiducial" else 1] = tb == b
    tier0 = np.asarray(mag["tier"])[rows] == 0
    print(f"{len(rows):,} paired held-out injections ({time.time()-t0:.0f} s)", flush=True)

    cache = WORK / "magnification_pairs.npz"
    if cache.exists():
        c = np.load(cache)
        cols, T = {k: c[k] for k in INPUTS}, c["T"]
    else:
        cols, T = _features(mag, rows, maps, _gold_index())
        np.savez(cache, T=T, tier0=tier0, **{k: np.asarray(cols[k], np.float32) for k in INPUTS},
                 **{f"label_{k}_{i}": v[i] for k, v in labels.items() for i in (0, 1)})
    print(f"features ({time.time()-t0:.0f} s)", flush=True)

    jax = _jax()
    import jax.numpy as jnp
    from narcissus.observe import transfer

    base = {k: jnp.asarray(np.asarray(cols[k], np.float32)) for k in INPUTS}
    T = jnp.asarray(T, jnp.float32)

    def magnified(inp, kappa, T):
        """Inputs after magnifying the object's flux and area by 1 + 2 kappa (its real-sky neighbours unchanged)."""
        mu = 1 + 2 * kappa
        dm = -2.5 * jnp.log10(mu)
        out = dict(inp)
        for b in BANDS:
            out[f"mag_{b}"] = inp[f"mag_{b}"] + dm
            out[f"margin_{b}"] = inp[f"margin_{b}"] - dm
        out["size"] = jnp.arcsinh(T * mu / 0.1)
        out["blend_flux"] = jnp.log10(1 + (10 ** inp["blend_flux"] - 1) / mu)
        out["blend_dmag"] = jnp.where(inp["blend_dmag"] < 10, inp["blend_dmag"] - dm, inp["blend_dmag"])
        return out

    models = {"metadetect": transfer.load(model_path(True)).detection}
    models.update({f"maglim_bin{b}": transfer.load(str(MAGLIM_PATH).format(b)).detection for b in range(N_MAGLIM_BINS)})
    res = {"dkappa": DKAPPA, "n_pairs": int(len(rows)), "n_pairs_tier0": int(tier0.sum()), "samples": {}}
    n = len(rows)
    for name, det in models.items():
        def total(kappa, inp, T, det=det):
            return jnp.sum(transfer.detection_probability(det, magnified(inp, kappa, T)))

        val_grad = jax.jit(jax.value_and_grad(total))
        tot_fn = jax.jit(total)
        out = {}
        for sel_name, sel in (("all", np.ones(n, bool)), ("tier0", tier0)):
            idx = np.nonzero(sel)[0]
            n0, dn_dk, n1 = 0.0, 0.0, 0.0
            for s in range(0, len(idx), 1_000_000):
                part = idx[s:s + 1_000_000]
                inp = {k: v[part] for k, v in base.items()}
                v, g = val_grad(0.0, inp, T[part])
                n0 += float(v)
                dn_dk += float(g)
                n1 += float(tot_fn(DKAPPA, inp, T[part]))
            lf, lm = labels[name][0][sel], labels[name][1][sel]
            nf, nm = float(lf.sum()), float(lm.sum())
            gain, loss = float((lm & ~lf).sum()), float((lf & ~lm).sum())
            out[sel_name] = {
                "balrog_N": nf, "balrog_C": (nm - nf) / (nf * DKAPPA),
                "balrog_C_err": np.sqrt(gain + loss) / (nf * DKAPPA),
                "emulator_N": n0, "emulator_C_autodiff": dn_dk / n0, "emulator_C_finite": (n1 - n0) / (n0 * DKAPPA),
            }
        res["samples"][name] = out
        print(name, json.dumps(out), flush=True)
    (RESULTS / "transfer_magnification.json").write_text(json.dumps(res, indent=1))
    print(f"done ({time.time()-t0:.0f} s)", flush=True)


# ---------------------------------------------------------------------------
# selection: the emulator as the observation model of narcissus.observe.selection
# ---------------------------------------------------------------------------

NSIDE_SEL = 128
N_NEIGHBOUR_SAMPLES = 256  # random positions per pixel whose neighbour summaries the population cycles through
Z_EDGES_SEL = np.arange(0.0, 2.01, 0.05)
SEL_PATH = WORK / "selection_inputs.npz"
LENS_BIAS = (1.5, 1.7, 1.7, 1.9, 2.0, 2.1)   # assumed linear bias of the six MagLim++ bins
N_LENS_POPULATION = 32_768                  # population subsamples: cost is population x pixels x draws
N_SOURCE_POPULATION = 16_384


def selection_prepare(n_random: int) -> None:
    """Per-pixel conditions on the DES footprint and a deep-field population with redshifts."""
    import healpy as hp

    t0 = time.time()
    rng = np.random.default_rng(11)
    ra, dec, _ = _uniform_randoms(n_random, rng)
    maps = load_sp_maps()
    cond = conditions(ra, dec, maps)
    ok = np.all([np.isfinite(v) for v in cond.values()], axis=0)
    ra, dec, cond = ra[ok], dec[ok], {k: v[ok] for k, v in cond.items()}
    pix = hp.ang2pix(NSIDE_SEL, ra, dec, lonlat=True)
    npix = hp.nside2npix(NSIDE_SEL)
    n_r = np.bincount(pix, minlength=npix).astype(float)
    frac = n_r / np.median(n_r[n_r > 0])
    keep = np.nonzero(frac > 0.5)[0]
    cols = {k: (np.bincount(pix, v, minlength=npix) / np.maximum(n_r, 1))[keep] for k, v in cond.items()}
    print(f"{len(keep):,} pixels at nside {NSIDE_SEL} with more than half their area unmasked ({time.time()-t0:.0f} s)",
          flush=True)

    # Neighbour summaries at N_NEIGHBOUR_SAMPLES random positions inside each kept pixel.
    order = np.argsort(pix, kind="stable")
    start = np.searchsorted(pix[order], keep)
    pick = order[start[:, None] + rng.integers(0, n_r[keep][:, None].astype(int), (len(keep), N_NEIGHBOUR_SAMPLES))]
    ref = _blend(ra[pick.ravel()], dec[pick.ravel()], np.full(pick.size, BLEND_REF_MAG), _gold_index())
    for k, v in ref.items():
        cols[f"{k}_ref"] = v.reshape(len(keep), N_NEIGHBOUR_SAMPLES)
    print(f"neighbour summaries ({time.time()-t0:.0f} s)", flush=True)

    # Population: COSMOS deep-field objects with COSMOS2020 redshifts, truth from their Balrog injections.
    deep = np.load(Path("/scratch/cdaley/desy6/staged/deep_y3.npz"))
    cz = np.load(Path("/scratch/cdaley/desy6/staged/cosmos2020_matched.npz"))
    ids = deep["id"][cz["deep_idx"]]
    inj = _mm("fiducial_injections")
    inj_id = np.asarray(inj["id"]).astype(np.int64)
    uid, first = np.unique(inj_id, return_index=True)
    pos = np.clip(np.searchsorted(uid, ids), 0, len(uid) - 1)
    has = uid[pos] == ids
    rows = np.sort(first[pos[has]])
    z_of = dict(zip(ids[has].tolist(), cz["z_best"][has].tolist()))
    z = np.array([z_of[int(i)] for i in inj_id[rows]])
    truth = truth_columns(np.asarray(inj["flux"][rows], np.float64), np.asarray(inj["ext"][rows]),
                          np.asarray(inj["T"][rows], np.float64), np.asarray(inj["fracdev"][rows]),
                          np.asarray(inj["g"][rows]))
    good = np.isfinite(z) & (z > 0)
    tr = np.load(WORK / "train.npz")
    r_b = _reddening_coefficients({k: tr[k] for k in [f"ext_{b}" for b in BANDS] + ["ebv"]})
    np.savez(SEL_PATH, pixels=keep, fracdet=frac[keep], z=z[good],
             r_b=np.array([r_b[b] for b in BANDS]),
             **{f"truth_{k}": np.asarray(truth[k], np.float32)[good] for k in TRUTH_INPUTS},
             **{f"cond_{k}": np.asarray(v, np.float32) for k, v in cols.items()})
    print(f"population of {good.sum():,} COSMOS deep-field objects with redshifts ({time.time()-t0:.0f} s)", flush=True)


def _features(r_b):
    """`features(truth, conditions)`: the model's inputs, in JAX, for one pixel's conditions."""
    import jax.numpy as jnp

    def features(truth, cond):
        n = truth["mag_i"].shape[0]
        out = {k: truth[k] for k in TRUTH_INPUTS}
        for k in COND_INPUTS:
            out[k] = jnp.broadcast_to(cond[k], (n,))
        for j, b in enumerate(BANDS):
            out[f"margin_{b}"] = cond[f"depth_{b}"] - (truth[f"mag_{b}"] + r_b[j] * cond["ebv"])
        idx = jnp.arange(n) % N_NEIGHBOUR_SAMPLES
        bf, dm, dist = cond["blend_flux_ref"][idx], cond["blend_dmag_ref"][idx], cond["blend_dist_ref"][idx]
        mag = truth["mag_i"]
        out["blend_flux"] = jnp.log10(1 + (10 ** bf - 1) * 10 ** (0.4 * (mag - BLEND_REF_MAG)))
        out["blend_dmag"] = jnp.where(dm >= 10, 10.0, dm + BLEND_REF_MAG - mag)
        out["blend_dist"] = dist
        return out

    return features


def _source_cut(measured):
    """DES Y6 source magnitude and colour cuts on emulated measured magnitudes (smooth only through P_det)."""
    import jax.numpy as jnp

    def meas_mag(b):
        lup = ZP - 2.5 * jnp.log10(SOFT_MEAS) - 2.5 / jnp.log(10.0) * jnp.arcsinh(
            2 * SOFT_TRUE * jnp.sinh((ZP - 2.5 * jnp.log10(SOFT_TRUE) - measured[f"mag_{b}"]) * jnp.log(10.0) / 2.5)
            / (2 * SOFT_MEAS))
        return lup + measured[f"dmag_{b}"]

    g, r, i, z = (meas_mag(b) for b in BANDS)
    ok = (g > 15.2) & (r > 15.2) & (z > 15.2) & (i > 18.2) & (i < 24.7)
    for c in (g - r, r - i, i - z):
        ok &= (c > -1.5) & (c < 4)
    return measured["weight"] * ok


def selection_run() -> None:
    """Per-pixel selected fraction and n(z) of the six MagLim++ bins and the metadetect source sample."""
    jax = _jax()
    import jax.numpy as jnp
    from narcissus.observe import selection, transfer

    d = np.load(SEL_PATH)
    truth = {k: jnp.asarray(d[f"truth_{k}"]) for k in TRUTH_INPUTS}
    cond = {k[5:]: jnp.asarray(d[k]) for k in d.files if k.startswith("cond_")}
    z = jnp.asarray(d["z"])
    features = _features(jnp.asarray(d["r_b"]))
    out, timing = {}, {}
    samples = {f"maglim_bin{b}": (transfer.load(str(MAGLIM_PATH).format(b)), lambda m: m["weight"], 1, 32)
               for b in range(N_MAGLIM_BINS)}
    samples["sources"] = (transfer.load(model_path(True)), _source_cut, 2, 8)
    # The same bins with the stellar-density input held at its footprint mean (blending still sees real stars).
    for b in (2, 5):
        samples[f"maglim_bin{b}_mean_stars"] = samples[f"maglim_bin{b}"]
    mean_stars = {**cond, "stars": jnp.full_like(cond["stars"], jnp.mean(cond["stars"]))}
    perm = np.random.default_rng(2).permutation(len(z))
    for name, (model, cut, n_draws, batch) in samples.items():
        t = time.time()
        rows = perm[:N_SOURCE_POPULATION] if name == "sources" else perm[:N_LENS_POPULATION]
        phot_model = transfer.TransferModel(model.detection, model.measurement)

        def observe(truth, conditions, latents, phot_model=phot_model):
            inputs = features(truth, conditions)
            return {**inputs, **transfer.apply(phot_model, inputs, latents, selection="expected")}

        if phot_model.measurement is not None:
            keys_d = jax.random.split(jax.random.key(5), n_draws)
            lat_d = jax.vmap(lambda k: transfer.draw_latents(k, phot_model, len(rows)))(keys_d)
        else:
            lat_d = {}
        frac, nz = selection.selection_function(cut, {k: v[rows] for k, v in truth.items()}, z[rows], lat_d,
                                                z_edges=jnp.asarray(Z_EDGES_SEL),
                                                conditions=mean_stars if name.endswith("mean_stars") else cond,
                                                observe=observe,
                                                batch_size=batch)
        out[f"fraction_{name}"], out[f"nz_{name}"] = np.asarray(frac), np.asarray(nz)
        timing[name] = time.time() - t
        print(f"{name}: mean fraction {float(frac.mean()):.4f}, rms {float(frac.std() / frac.mean()):.4f} "
              f"({timing[name]:.0f} s)", flush=True)
    np.savez(WORK / "selection_outputs.npz", **out)
    (WORK / "selection_timing.json").write_text(json.dumps({"seconds": timing, "n_population": N_LENS_POPULATION,
                                                            "n_population_sources": N_SOURCE_POPULATION,
                                                            "n_pixels": int(len(d["pixels"])),
                                                            "devices": str(jax.devices())}, indent=1))


def selection_compare() -> None:
    """Selected fraction, n(z|pixel) and expected clustering contamination against the real MagLim++ sample."""
    import camb
    import h5py
    import healpy as hp
    import healsparse as hsp
    import jax.numpy as jnp

    _jax()
    from narcissus.fields import lensing
    from narcissus.observe import selection

    d = np.load(SEL_PATH)
    o = np.load(WORK / "selection_outputs.npz")
    pixels, fracdet = d["pixels"], d["fracdet"]
    npix = hp.nside2npix(NSIDE_SEL)
    zc = 0.5 * (Z_EDGES_SEL[1:] + Z_EDGES_SEL[:-1])
    mask = np.zeros(npix)
    mask[pixels] = fracdet
    lmax = 2 * NSIDE_SEL

    data = np.load(STAGED / "maglim_data" / "maglim.npz")
    hmask = hsp.HealSparseMap.read(str(STAGED / "maglim_data" / MASK_FILE))
    inside = hmask.get_values_pos(data["ra"], data["dec"], lonlat=True) > 0
    dpix = hp.ang2pix(NSIDE_SEL, data["ra"][inside], data["dec"][inside], lonlat=True)
    dbin, dw = data["tomo_bin"][inside], data["weight"][inside].astype(float)
    with h5py.File(STAGED / "maglim_data" / "desy6_lens_redshift.h5", "r") as h:
        des_z = h["Z_MID"][:]
        des_nz = [h[f"NZ_BIN{b + 1}"][:].mean(axis=0) for b in range(N_MAGLIM_BINS)]

    pars = camb.CAMBparams()
    pars.set_cosmology(H0=67.66, ombh2=0.02242, omch2=0.11933, mnu=0.06)
    pars.InitPower.set_params(As=2.105e-9, ns=0.9665)
    pars.NonLinear = camb.model.NonLinear_both

    res = {"nside": NSIDE_SEL, "n_pixels": int(len(pixels)), "lens_bias": LENS_BIAS, "bins": {}}
    maps = {"pixels": pixels.astype(np.int32), "fracdet": fracdet.astype(np.float32)}
    for b in range(N_MAGLIM_BINS):
        name = f"maglim_bin{b}"
        frac, nz = o[f"fraction_{name}"], o[f"nz_{name}"]
        nz_mean = nz.mean(axis=0) / np.sum(nz.mean(axis=0) * np.diff(Z_EDGES_SEL))
        zmean_pix = (nz * zc).sum(1) / nz.sum(1)
        des = np.interp(zc, des_z, des_nz[b])
        des /= np.sum(des * np.diff(Z_EDGES_SEL))

        s_map = np.zeros(npix)
        s_map[pixels] = frac / np.average(frac, weights=fracdet)
        counts = np.bincount(dpix[dbin == b], minlength=npix).astype(float)
        wsum = np.bincount(dpix[dbin == b], dw[dbin == b], minlength=npix)
        nbar = counts[pixels].sum() / fracdet.sum()
        delta_data = np.zeros(npix)
        delta_data[pixels] = counts[pixels] / (nbar * fracdet) - 1
        model_w = np.zeros(npix)
        model_w[pixels] = (counts[pixels] / np.maximum(wsum[pixels], 1e-9)) / (counts[pixels].sum() / wsum[pixels].sum())
        good = counts[pixels] > 0
        corr = lambda a, c: float(np.corrcoef(a[pixels][good], c[pixels][good])[0, 1])

        zz = np.linspace(0.0, 2.0, 81)
        window = (zz, np.interp(zz, zc, nz_mean))
        cl = np.asarray(lensing.camb_matter_shell_cls(pars, lmax, [window], target="delta_tot"))
        w_sel, c_sel = selection.overdensity_weights(jnp.asarray(s_map[None]), jnp.asarray(mask),
                                                     bias=jnp.asarray([LENS_BIAS[b]]))
        w_flat, _ = selection.overdensity_weights(jnp.asarray(mask[None] > 0, dtype=float), jnp.asarray(mask),
                                                  bias=jnp.asarray([LENS_BIAS[b]]))
        cl_sel = np.asarray(selection.expected_cls(jnp.asarray(cl), w_sel, lmax=lmax, offset_a=c_sel))
        cl_clean = np.asarray(selection.expected_cls(jnp.asarray(cl), w_flat, lmax=lmax))
        cl_offset = np.asarray(hp.anafast(np.asarray(c_sel), lmax=lmax))

        wmap = np.zeros(npix)
        wmap[pixels] = (wsum[pixels] / np.maximum(counts[pixels], 1)) * (counts[pixels].sum() / wsum[pixels].sum())
        delta_w = np.zeros(npix)
        delta_w[pixels] = wsum[pixels] / (nbar * fracdet * wsum[pixels].sum() / counts[pixels].sum()) - 1
        cl_data = hp.anafast(mask * delta_data, lmax=lmax)
        cl_data_w = hp.anafast(mask * delta_w, lmax=lmax)
        des_c = np.where(mask > 0, mask * (model_w - 1), 0.0)
        cl_des = hp.anafast(des_c, lmax=lmax)
        cl_cross_data = hp.anafast(np.asarray(c_sel), mask * delta_data, lmax=lmax)
        cl_cross_des = hp.anafast(np.asarray(c_sel), des_c, lmax=lmax)
        extra = {}
        if f"fraction_{name}_mean_stars" in o.files:
            f2 = o[f"fraction_{name}_mean_stars"]
            s2 = np.zeros(npix)
            s2[pixels] = f2 / np.average(f2, weights=fracdet)
            _, c2 = selection.overdensity_weights(jnp.asarray(s2[None]), jnp.asarray(mask), bias=jnp.asarray([LENS_BIAS[b]]))
            extra["cl_offset_mean_stars"] = hp.anafast(np.asarray(c2), lmax=lmax)
        edges = np.unique(np.geomspace(2, lmax, 12).astype(int))
        binned = lambda x: [float(np.mean(x[lo:hi])) for lo, hi in zip(edges[:-1], edges[1:])]
        res["bins"][name] = {
            "mean_fraction": float(np.average(frac, weights=fracdet)),
            "rms_fraction": float(np.sqrt(np.average((frac / np.average(frac, weights=fracdet) - 1) ** 2,
                                                       weights=fracdet))),
            "corr_emulator_data": corr(s_map, delta_data),
            "corr_emulator_des_weight_model": corr(s_map, model_w),
            "corr_des_weight_model_data": corr(model_w, delta_data),
            "zmean_emulator": float(np.sum(zc * nz_mean * np.diff(Z_EDGES_SEL))),
            "zmean_des": float(np.sum(zc * des * np.diff(Z_EDGES_SEL))),
            "zmean_pixel_rms": float(np.sqrt(np.average((zmean_pix - np.average(zmean_pix, weights=fracdet)) ** 2,
                                                        weights=fracdet))),
            "zmean_pixel_corr_depth_i": float(np.corrcoef(zmean_pix, d["cond_depth_i"])[0, 1]),
            "nz_emulator": nz_mean.tolist(), "nz_des": des.tolist(), "z": zc.tolist(),
            "ell_edges": edges.tolist(),
            "cl_clean": binned(cl_clean), "cl_contaminated": binned(cl_sel), "cl_offset": binned(cl_offset),
            "cl_data_unweighted": binned(cl_data), "cl_data_weighted": binned(cl_data_w),
            "cl_des_weight_model": binned(cl_des), "cl_cross_emulator_data": binned(cl_cross_data),
            "cl_cross_emulator_des_model": binned(cl_cross_des),
            **{k: binned(v) for k, v in extra.items()},
        }
        maps[f"emulator_{name}"] = s_map[pixels].astype(np.float32)
        maps[f"des_weight_model_{name}"] = model_w[pixels].astype(np.float32)
        maps[f"data_{name}"] = (1 + delta_data[pixels]).astype(np.float32)
        maps[f"zmean_{name}"] = zmean_pix.astype(np.float32)
        r = res["bins"][name]
        print(f"{name}: <S> {r['mean_fraction']:.4f} rms {r['rms_fraction']:.4f}; corr(emu, data) {r['corr_emulator_data']:.3f}, "
              f"corr(emu, DES 1/w) {r['corr_emulator_des_weight_model']:.3f}, corr(DES 1/w, data) "
              f"{r['corr_des_weight_model_data']:.3f}; <z> {r['zmean_emulator']:.3f} vs DES {r['zmean_des']:.3f}; "
              f"<z>(pixel) rms {r['zmean_pixel_rms']:.4f}", flush=True)
    src = o["fraction_sources"]
    res["sources"] = {"mean_fraction": float(np.average(src, weights=fracdet)),
                      "rms_fraction": float(np.sqrt(np.average((src / np.average(src, weights=fracdet) - 1) ** 2,
                                                                 weights=fracdet)))}
    (RESULTS / "transfer_selection.json").write_text(json.dumps(res, indent=1))
    np.savez_compressed(RESULTS / "transfer_selection_maps.npz", **maps)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("prepare")
    s.add_argument("--n-train", type=int, default=20_000_000)
    s.add_argument("--n-test", type=int, default=5_000_000)
    s = sub.add_parser("fit")
    s.add_argument("--steps", type=int, default=40_000)
    s.add_argument("--no-blend", dest="blend", action="store_false", help="ablation without blending inputs")
    s = sub.add_parser("fit-response")
    s.add_argument("--steps", type=int, default=40_000)
    s.add_argument("--no-blend", dest="blend", action="store_false", help="ablation without blending inputs")
    s = sub.add_parser("check")
    s.add_argument("--no-blend", dest="blend", action="store_false")
    sub.add_parser("magnification")
    s = sub.add_parser("sp")
    s.add_argument("--n-random", type=int, default=20_000_000)
    s = sub.add_parser("selection-prepare")
    s.add_argument("--n-random", type=int, default=10_000_000)
    sub.add_parser("selection")
    sub.add_parser("selection-compare")
    a = p.parse_args()
    if a.cmd == "selection-prepare":
        selection_prepare(a.n_random)
    elif a.cmd == "selection":
        selection_run()
    elif a.cmd == "selection-compare":
        selection_compare()
    elif a.cmd == "prepare":
        prepare(a.n_train, a.n_test)
    elif a.cmd == "fit":
        fit(a.steps, a.blend)
    elif a.cmd == "fit-response":
        fit_response(a.steps, a.blend)
    elif a.cmd == "check":
        check(a.blend)
    elif a.cmd == "magnification":
        magnification()
    else:
        sp(a.n_random)
