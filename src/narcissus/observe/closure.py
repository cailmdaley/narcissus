"""Closure checks licensing an observation emulator against its pixel oracle.

`closure(oracle_table, emulated_table, *, bins=...)` evaluates completeness
against true magnitude, calibration of detection probability, weighted medians
and 16–84% half-widths of measured-minus-true residuals, mean shear response
(paired sheared arms when supplied, or weighted regression on the reduced shear),
selected density against survey conditions, and the curved-sky HEALPix angular
power spectrum ratio through `fields.sht`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from typing import Any

import ducc0
import jax.numpy as jnp
from jaxtyping import ArrayLike
import numpy as np
from scipy.stats import rankdata

from narcissus.fields import sht
from narcissus.observe import transfer

__all__ = ["closure"]

_RESERVED = frozenset({"ra", "dec", "p_det", "weight", "e", "e_int", "gamma", "kappa"})


def _wquantiles(v: np.ndarray, w: np.ndarray, qs: Sequence[float]) -> np.ndarray:
    ok = np.isfinite(v) & np.isfinite(w) & (w > 0.0)
    if not np.any(ok):
        return np.full(len(qs), np.nan, dtype=np.float64)
    v, w = v[ok], w[ok]
    order = np.argsort(v, kind="mergesort")
    v, w = v[order], w[order]
    return np.interp(np.asarray(qs, dtype=np.float64), (np.cumsum(w) - 0.5 * w) / float(w.sum()), v)


def _completeness(mag: np.ndarray, w_ora: np.ndarray, w_emu: np.ndarray, edges: np.ndarray) -> dict[str, Any]:
    nb = len(edges) - 1
    idx = np.where(np.isfinite(mag) & (mag == edges[-1]), nb - 1, np.digitize(mag, edges) - 1)
    ok = np.isfinite(mag) & (idx >= 0) & (idx < nb)
    cnt = np.bincount(idx[ok], minlength=nb)
    ora = np.where(cnt > 0, np.bincount(idx[ok], w_ora[ok], minlength=nb) / np.maximum(cnt, 1), np.nan)
    emu = np.where(cnt > 0, np.bincount(idx[ok], w_emu[ok], minlength=nb) / np.maximum(cnt, 1), np.nan)
    pop = cnt >= 5 if np.any(cnt >= 5) else cnt > 0
    return {
        "edges": edges.tolist(), "count": cnt.tolist(), "oracle": ora.tolist(), "emulated": emu.tolist(),
        "max_abs_diff": float(np.nanmax(np.abs((emu - ora)[pop]))) if np.any(pop) else float("nan"),
        "oracle_fraction": float(np.mean(w_ora)), "emulated_fraction": float(np.mean(w_emu)),
    }


def _calibration(p_ora: np.ndarray, p_emu: np.ndarray, n_bins: int) -> dict[str, Any]:
    y = (p_ora > 0.5).astype(np.float64)
    p = np.clip(p_emu, 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, n_bins - 1)
    cnt = np.bincount(idx, minlength=n_bins)
    mp = np.where(cnt > 0, np.bincount(idx, p, minlength=n_bins) / np.maximum(cnt, 1), np.nan)
    fy = np.where(cnt > 0, np.bincount(idx, y, minlength=n_bins) / np.maximum(cnt, 1), np.nan)
    ok = cnt > 0
    yb = y > 0.5
    n1, n0 = int(yb.sum()), len(yb) - int(yb.sum())
    if n1 > 0 and n0 > 0:
        ranks = rankdata(p, method="average")
        auc = float((ranks[yb].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))
    else:
        auc = float("nan")
    return {
        "edges": edges.tolist(), "mean_p": mp.tolist(), "frequency": fy.tolist(), "count": cnt.tolist(),
        "ece": float(np.sum(cnt[ok] * np.abs(mp[ok] - fy[ok])) / max(int(cnt.sum()), 1)),
        "brier": float(np.mean((p - y) ** 2)), "auc": auc,
        "mean_predicted": float(np.mean(p)), "detected_fraction": float(np.mean(y)),
    }


def _residuals(
    oracle: Mapping[str, ArrayLike], emulated: Mapping[str, ArrayLike],
    w_ora: np.ndarray, w_emu: np.ndarray, truth: Mapping[str, ArrayLike] | None,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for col in (k for k in oracle if k in emulated and k not in _RESERVED):
        vo, ve = np.asarray(oracle[col], dtype=np.float64), np.asarray(emulated[col], dtype=np.float64)
        if vo.ndim != 1 or ve.ndim != 1:
            continue
        t = np.asarray(truth[col], dtype=np.float64) if (truth is not None and col in truth) else None
        qo = _wquantiles(vo - t if t is not None else vo, w_ora, (0.16, 0.5, 0.84))
        qe = _wquantiles(ve - t if t is not None else ve, w_emu, (0.16, 0.5, 0.84))
        wo, we = 0.5 * (qo[2] - qo[0]), 0.5 * (qe[2] - qe[0])
        out[col] = {
            "oracle_median": float(qo[1]), "emulated_median": float(qe[1]), "median_diff": float(qe[1] - qo[1]),
            "oracle_width": float(wo), "emulated_width": float(we),
            "width_rel_diff": float(we / wo - 1.0) if np.isfinite(wo) and wo > 0 else float("nan"),
        }
    return out


def _weighted_slope(e: np.ndarray, g: np.ndarray, w: np.ndarray) -> tuple[float, float]:
    ok = np.isfinite(e) & np.isfinite(g) & np.isfinite(w) & (w > 0.0)
    if np.sum(ok) < 3:
        return float("nan"), float("nan")
    eo, go, wo = e[ok], g[ok], w[ok]
    dg, de = go - float(np.sum(wo * go) / wo.sum()), eo - float(np.sum(wo * eo) / wo.sum())
    denom = float(np.sum(wo * dg * dg))
    if denom <= 0.0:
        return float("nan"), float("nan")
    slope = float(np.sum(wo * dg * de) / denom)
    return slope, float(math.sqrt(np.sum((wo * dg * (de - slope * dg)) ** 2)) / denom)


def _paired_arm_response(arms: Mapping[str, Mapping[str, ArrayLike]], step: float) -> dict[str, float]:
    n = len(np.asarray(arms["1p"]["weight"]))
    r_g, r_t, n_both = [], [], 0
    psi_t = np.zeros(n, dtype=np.float64)
    psi_g = np.zeros(n, dtype=np.float64)
    all_ri: list[np.ndarray] = []
    for comp, (kp, km) in enumerate((("1p", "1m"), ("2p", "2m"))):
        ep, em = np.asarray(arms[kp]["e"], dtype=np.float64)[:, comp], np.asarray(arms[km]["e"], dtype=np.float64)[:, comp]
        wp, wm = np.asarray(arms[kp]["weight"], dtype=np.float64), np.asarray(arms[km]["weight"], dtype=np.float64)
        ok_p, ok_m = np.isfinite(ep) & (wp > 0.0), np.isfinite(em) & (wm > 0.0)
        wp0, wm0 = np.where(ok_p, wp, 0.0), np.where(ok_m, wm, 0.0)
        ep0, em0 = np.where(ok_p, ep, 0.0), np.where(ok_m, em, 0.0)
        sp, sm = float(wp0.sum()), float(wm0.sum())
        if sp <= 0.0 or sm <= 0.0:
            r_t.append(float("nan"))
        else:
            mp, mm = float(np.sum(wp0 * ep0) / sp), float(np.sum(wm0 * em0) / sm)
            r_t.append((mp - mm) / (2.0 * step))
            psi_t += 0.5 * (wp0 * (ep0 - mp) / sp - wm0 * (em0 - mm) / sm) / (2.0 * step)
        both = ok_p & ok_m
        wb0 = np.where(both, 0.5 * (wp0 + wm0), 0.0)
        sb = float(wb0.sum())
        ri = np.where(both, (ep0 - em0) / (2.0 * step), 0.0)
        if sb <= 0.0:
            r_g.append(float("nan"))
        else:
            rg = float(np.sum(wb0 * ri) / sb)
            r_g.append(rg)
            psi_g += 0.5 * wb0 * (ri - rg) / sb
        all_ri.append(ri[both])
        n_both += int(both.sum())
    rg_m, rt_m = 0.5 * (r_g[0] + r_g[1]), 0.5 * (r_t[0] + r_t[1])
    ri_cat = np.concatenate(all_ri) if all_ri else np.empty(0, dtype=np.float64)
    return {
        "R_gamma": rg_m,
        "R_gamma_err": float(math.sqrt(np.sum(psi_g * psi_g))),
        "R_total": rt_m,
        "R_total_err": float(math.sqrt(np.sum(psi_t * psi_t))),
        "R_sel": rt_m - rg_m,
        "R_sel_err": float(math.sqrt(np.sum((psi_t - psi_g) ** 2))),
        "pair_scatter": float(np.std(ri_cat)) if len(ri_cat) > 1 else float("nan"),
        "n_both": n_both // 2,
    }


def _shear_response(
    oracle: Mapping[str, ArrayLike], emulated: Mapping[str, ArrayLike], w_ora: np.ndarray, w_emu: np.ndarray,
    truth: Mapping[str, ArrayLike] | None, oracle_arms: Mapping[str, Mapping[str, ArrayLike]] | None,
    emulated_arms: Mapping[str, Mapping[str, ArrayLike]] | None, shear_step: float | None,
) -> dict[str, Any] | None:
    if oracle_arms is not None and emulated_arms is not None and shear_step is not None:
        o, e = _paired_arm_response(oracle_arms, float(shear_step)), _paired_arm_response(emulated_arms, float(shear_step))
        return {
            "mode": "paired_arms",
            "oracle_R": o["R_gamma"], "oracle_R_err": o["R_gamma_err"],
            "emulated_R": e["R_gamma"], "emulated_R_err": e["R_gamma_err"], "diff": float(e["R_gamma"] - o["R_gamma"]),
            "oracle_R_total": o["R_total"], "oracle_R_total_err": o["R_total_err"],
            "emulated_R_total": e["R_total"], "emulated_R_total_err": e["R_total_err"],
            "oracle_R_sel": o["R_sel"], "oracle_R_sel_err": o["R_sel_err"],
            "emulated_R_sel": e["R_sel"], "emulated_R_sel_err": e["R_sel_err"],
            "oracle_pair_scatter": o["pair_scatter"], "emulated_pair_scatter": e["pair_scatter"],
            "n_both_oracle": o["n_both"],
        }
    if "e" not in oracle or "e" not in emulated or truth is None or "gamma" not in truth:
        return None
    g = np.asarray(transfer.reduced_shear(np.asarray(truth["gamma"], dtype=np.float64), truth.get("kappa")))
    if float(np.nanstd(g)) == 0.0:
        return None
    eo, ee = np.asarray(oracle["e"], dtype=np.float64), np.asarray(emulated["e"], dtype=np.float64)
    r1_o, s1_o = _weighted_slope(eo[:, 0], g[:, 0], w_ora)
    r2_o, s2_o = _weighted_slope(eo[:, 1], g[:, 1], w_ora)
    r1_e, s1_e = _weighted_slope(ee[:, 0], g[:, 0], w_emu)
    r2_e, s2_e = _weighted_slope(ee[:, 1], g[:, 1], w_emu)
    return {
        "mode": "regression", "oracle_R": 0.5 * (r1_o + r2_o), "oracle_R_err": 0.5 * math.hypot(s1_o, s2_o),
        "emulated_R": 0.5 * (r1_e + r2_e), "emulated_R_err": 0.5 * math.hypot(s1_e, s2_e),
        "diff": 0.5 * (r1_e + r2_e) - 0.5 * (r1_o + r2_o),
    }


def _condition_density(
    w_ora: np.ndarray, w_emu: np.ndarray, conditions: Mapping[str, ArrayLike] | None, n_bins: int
) -> dict[str, Any]:
    if not conditions:
        return {}
    n = len(w_ora)
    mean_o, mean_e = float(w_ora.sum() / max(n, 1)), float(w_emu.sum() / max(n, 1))
    if mean_o <= 0.0 or mean_e <= 0.0:
        return {}
    out: dict[str, Any] = {}
    for name, raw in conditions.items():
        vals = np.asarray(raw, dtype=np.float64)
        fin = np.isfinite(vals)
        if vals.ndim != 1 or len(vals) != n or np.sum(fin) < 2 * n_bins or float(np.std(vals[fin])) == 0.0:
            continue
        edges = np.unique(np.quantile(vals[fin], np.linspace(0.0, 1.0, n_bins + 1)))
        if len(edges) < 3:
            continue
        nb = len(edges) - 1
        idx = np.clip(np.digitize(vals[fin], edges) - 1, 0, nb - 1)
        cnt = np.bincount(idx, minlength=nb)
        o_rel = (np.bincount(idx, w_ora[fin], minlength=nb) / np.maximum(cnt, 1)) / mean_o
        e_rel = (np.bincount(idx, w_emu[fin], minlength=nb) / np.maximum(cnt, 1)) / mean_e
        out[name] = {"edges": edges.tolist(), "oracle": o_rel.tolist(), "emulated": e_rel.tolist(), "max_abs_diff": float(np.max(np.abs(e_rel - o_rel)))}
    return out


def _healpix_power(
    ra: np.ndarray, dec: np.ndarray, w_ora: np.ndarray, w_emu: np.ndarray,
    *, nside: int, lmax: int, ell_bins: int | Sequence[float] | np.ndarray,
) -> dict[str, Any]:
    npix = 12 * nside * nside
    pix = ducc0.healpix.Healpix_Base(nside, "RING").ang2pix(
        np.column_stack([np.radians(90.0 - dec), np.radians(np.mod(ra, 360.0))])
    )
    mask = np.bincount(pix, minlength=npix) > 0
    n_mask, sum_o, sum_e = int(mask.sum()), float(w_ora.sum()), float(w_emu.sum())
    if n_mask == 0 or sum_o <= 0.0 or sum_e <= 0.0:
        return {}
    f_sky = n_mask / float(npix)
    do = np.where(mask, np.bincount(pix, w_ora, minlength=npix) / (sum_o / n_mask) - 1.0, 0.0)
    de = np.where(mask, np.bincount(pix, w_emu, minlength=npix) / (sum_e / n_mask) - 1.0, 0.0)
    ao, ae = sht.map2alm(jnp.asarray(do), lmax), sht.map2alm(jnp.asarray(de), lmax)
    clo_raw = np.asarray(sht.alm2cl(ao, lmax=lmax), dtype=np.float64) / f_sky
    cle_raw = np.asarray(sht.alm2cl(ae, lmax=lmax), dtype=np.float64) / f_sky
    clx_raw = np.asarray(sht.alm2cl(ao, ae, lmax=lmax), dtype=np.float64) / f_sky

    omega = 4.0 * math.pi * f_sky
    shot_o = omega * float(np.sum(w_ora * w_ora)) / (sum_o * sum_o)
    shot_e = omega * float(np.sum(w_emu * w_emu)) / (sum_e * sum_e)
    shot_x = omega * float(np.sum(w_ora * w_emu)) / (sum_o * sum_e)

    ells = np.arange(lmax + 1, dtype=np.float64)
    edges = (
        np.unique(np.geomspace(2, lmax + 1, int(ell_bins) + 1).astype(int)).astype(np.float64)
        if isinstance(ell_bins, (int, np.integer))
        else np.asarray(ell_bins, dtype=np.float64)
    )
    ell_c, cl_o, cl_e, ratio, r_corr, snr_o = [], [], [], [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (ells >= lo) & (ells < hi)
        if not np.any(sel):
            continue
        w = (2.0 * ells[sel] + 1.0) * f_sky
        nm = float(w.sum())
        co, ce, cx = float(np.sum(w * clo_raw[sel]) / nm) - shot_o, float(np.sum(w * cle_raw[sel]) / nm) - shot_e, float(np.sum(w * clx_raw[sel]) / nm) - shot_x
        ell_c.append(float(np.sum(w * ells[sel]) / nm))
        cl_o.append(co)
        cl_e.append(ce)
        ratio.append(float(ce / co) if co > 0.0 else float("nan"))
        r_corr.append(float(cx / math.sqrt(co * ce)) if (co > 0.0 and ce > 0.0) else float("nan"))
        snr_o.append(float(co / (shot_o * math.sqrt(2.0 / max(nm, 1.0)))) if shot_o > 0.0 else float("nan"))

    snr_arr, rat_arr = np.asarray(snr_o), np.asarray(ratio)
    sig = np.isfinite(snr_arr) & (snr_arr > 2.0) & np.isfinite(rat_arr)
    return {
        "nside": nside, "clustered": bool(np.any(np.isfinite(snr_arr) & (snr_arr > 3.0))),
        "ell": ell_c, "cl_oracle": cl_o, "cl_emulated": cl_e, "ratio": ratio, "r_corr": r_corr,
        "shot_oracle": float(shot_o), "shot_emulated": float(shot_e),
        "mean_ratio": (
            float(np.mean(rat_arr[sig])) if np.any(sig)
            else (float(np.nanmean(rat_arr)) if np.any(np.isfinite(rat_arr)) else float("nan"))
        ),
    }


def closure(
    oracle_table: Mapping[str, ArrayLike],
    emulated_table: Mapping[str, ArrayLike],
    *,
    bins: int | Sequence[float] | np.ndarray | Mapping[str, Any] = 10,
    truth: Mapping[str, ArrayLike] | None = None,
    conditions: Mapping[str, ArrayLike] | None = None,
    oracle_arms: Mapping[str, Mapping[str, ArrayLike]] | None = None,
    emulated_arms: Mapping[str, Mapping[str, ArrayLike]] | None = None,
    shear_step: float | None = None,
    nside: int = 32,
    lmax: int | None = None,
) -> dict[str, Any]:
    """Compute closure diagnostics comparing an emulated catalogue against its pixel oracle."""
    w_ora = np.asarray(oracle_table["weight"], dtype=np.float64)
    w_emu = np.asarray(emulated_table["weight"], dtype=np.float64)
    p_ora = np.asarray(oracle_table["p_det"], dtype=np.float64) if "p_det" in oracle_table else (w_ora > 0).astype(float)
    p_emu = np.asarray(emulated_table["p_det"], dtype=np.float64) if "p_det" in emulated_table else w_emu

    if isinstance(bins, Mapping):
        mag_spec, cal_b, cond_b, ell_b = bins.get("mag", 10), int(bins.get("calibration", 10)), int(bins.get("conditions", 8)), bins.get("ell", 6)
    elif isinstance(bins, (int, np.integer)):
        mag_spec, cal_b, cond_b, ell_b = int(bins), int(bins), int(bins), int(bins)
    else:
        mag_spec, cal_b, cond_b, ell_b = np.asarray(bins, dtype=np.float64), 10, 8, 6

    mag_true = np.asarray(truth["mag"], dtype=np.float64) if (truth is not None and "mag" in truth) else None
    mag_edges = (
        np.linspace(float(np.nanmin(mag_true)), float(np.nanmax(mag_true)), int(mag_spec) + 1)
        if (mag_true is not None and isinstance(mag_spec, (int, np.integer)))
        else (np.asarray(mag_spec, dtype=np.float64) if mag_true is not None else None)
    )

    aps = None
    pos_src = truth if (truth is not None and "ra" in truth and "dec" in truth) else oracle_table
    if "ra" in pos_src and "dec" in pos_src:
        ra, dec = np.asarray(pos_src["ra"], dtype=np.float64), np.asarray(pos_src["dec"], dtype=np.float64)
        if len(ra) > 0 and (float(np.ptp(ra)) > 0.0 or float(np.ptp(dec)) > 0.0):
            aps = _healpix_power(ra, dec, w_ora, w_emu, nside=int(nside), lmax=int(lmax or 2 * nside), ell_bins=ell_b)

    return {
        "n_objects": int(len(w_ora)),
        "completeness": _completeness(mag_true, w_ora, w_emu, mag_edges) if mag_true is not None and mag_edges is not None else None,
        "calibration": _calibration(p_ora, p_emu, cal_b),
        "residuals": _residuals(oracle_table, emulated_table, w_ora, w_emu, truth),
        "shear_response": _shear_response(oracle_table, emulated_table, w_ora, w_emu, truth, oracle_arms, emulated_arms, shear_step),
        "condition_density": _condition_density(w_ora, w_emu, conditions, cond_b),
        "angular_power_spectrum": aps,
    }
