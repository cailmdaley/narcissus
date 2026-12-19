"""Closure of narcissus selection mocks against the field's mitigation codes.

Known contamination is injected into narcissus lognormal mocks over the DESI
Legacy Imaging DR9 south footprint, using the real DR9 survey-property maps as
templates, and recovered with:

- NaMaster linear template deprojection (`pymaster`, with deprojection-bias
  correction from the input spectrum),
- DES iterative systematics decontamination (ISD, linear, threshold 2, chi2
  calibrated on null mocks) and ElasticNet weights, as implemented in
  `sys_mapping`,
- DESI random-forest and neural-network weights (`regressis` k-fold training),
- SYSNet (`sysnet`, neural network with Poisson likelihood, 5-fold).

Each mock is generated twice from the same matter field, without and with the
contamination; the bandpower difference between a cleaned contaminated mock
and its clean twin is the method's residual bias, free of cosmic variance.

Usage:
    python validation/validate_selection_mitigation.py run --scenario linear --first 0 --count 10 [--methods rf,nn]
    python validation/validate_selection_mitigation.py collect
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import healpy as hp
import jax
import jax.numpy as jnp
import numpy as np

from narcissus.fields import lognormal, sht
from narcissus.observe import selection

sys.path.insert(0, str(Path(__file__).resolve().parent))
from validate_selection import (  # noqa: E402
    FIGURES,
    RESULTS,
    SCRATCH,
    _counts_from_mock,
    _galaxy_cl,
    _plt,
    dr9_south,
    dr9_templates,
)

jax.config.update("jax_enable_x64", True)
NSIDE = 256
NGAL = 0.3
OUT = SCRATCH / "mitigation"
NCPU = int(os.environ.get("SLURM_CPUS_PER_TASK", "1"))
LIGHT = ["none", "truth", "namaster", "isd", "enet"]
HEAVY = ["rf", "nn", "sysnet"]


def scenario_selection(name: str, geo: dict, t: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
    """Multiplicative selection and additive star rate (arcmin^-2) for each scenario."""
    mask = geo["mask"]
    a = np.array([-0.04, -0.03, 0.03, 0.02, 0.03, -0.02, -0.01, -0.01])
    if name == "null":
        return mask.copy(), None
    if name == "linear":
        return np.asarray(selection.template_selection(t, a)) * mask, None
    if name == "nonlinear":
        obsc = np.asarray(selection.stellar_obscuration(geo["stardens"], 2.0e-5))
        sel = np.asarray(selection.template_selection(t, a, quadratic=0.5 * np.abs(a), form="product")) * obsc
        stars = 0.03 * NGAL * geo["stardens"] / np.mean(geo["stardens"][mask > 0]) * obsc
        return sel * mask, stars * mask
    if name == "physical":
        tr = np.load(RESULTS / "selection_desi_elg_trend.npz")
        frac = np.zeros(12 * 128**2)
        frac[tr["pix"]] = tr["frac"] / tr["frac"].mean()
        sel = hp.ud_grade(frac, NSIDE)
        return np.where(mask > 0, sel, 0.0), None
    raise ValueError(name)


def _delta_lognormal(cl: np.ndarray, key: jax.Array) -> np.ndarray:
    lmax = cl.size - 1
    n_real = 2 * sht.nalm(lmax) - lmax - 1
    latents = jax.random.normal(key, (1, n_real))
    return np.asarray(lognormal.lognormal_shells(jnp.asarray(cl)[None, None], latents, NSIDE, nthreads=NCPU))[0]


def _overdensity(counts, weight, mask):
    n = counts * weight
    nbar = np.sum(n * mask) / np.sum(mask)
    return mask * (n / nbar - 1.0), np.sum(mask * counts * weight**2) / np.sum(mask) / nbar**2


def _isd_calibration(t, pix, cl, mask, n_mocks=40):
    """68th percentile of the ISD Delta chi^2 per template on Gaussian null mocks."""
    from sys_mapping.diagnostics import isd_marginal_fit

    rng = np.random.default_rng(12345)
    lam = NGAL * hp.nside2pixarea(NSIDE, degrees=True) * 3600.0
    out = []
    for _ in range(n_mocks):
        np.random.seed(rng.integers(2**31))
        d = hp.synfast(cl, NSIDE, pixwin=False)
        c = rng.poisson(lam * np.clip(1 + d, 0, None))
        delta, _ = _overdensity(c, 1.0, mask)
        out.append(isd_marginal_fit(delta[pix], t[:, pix])[0])
    return np.percentile(np.asarray(out), 68, axis=0)


def _regressis_weight(kind, counts, raw, pix_ring):
    import pandas as pd
    from regressis.regression import Regression, _get_mlp_params, _get_rf_params
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.neural_network import MLPRegressor

    nest = hp.ring2nest(NSIDE, pix_ring)
    order = np.argsort(nest)
    names = [f"t{k}" for k in range(raw.shape[0])]
    x = pd.DataFrame(raw[:, pix_ring[order]].T, columns=names)
    y = counts[pix_ring[order]] / counts[pix_ring].mean()
    if kind == "rf":
        reg = RandomForestRegressor(**{**_get_rf_params(n_jobs=NCPU)["South"]})
        norm, sw = None, True
    else:
        reg = MLPRegressor(**_get_mlp_params()["South"])
        norm, sw = names, False
    pred, _ = Regression.fit_and_predict_on_kfold(
        reg, 12, 1000, x, y, nest[order], NSIDE, use_sample_weight=sw, feature_names=names,
        feature_names_to_normalize=norm,
    )
    w = np.zeros(12 * NSIDE**2)
    w[pix_ring[order]] = 1.0 / np.clip(pred, 0.1, None)
    return w


def _sysnet_weight(counts, t, pix):
    import fitsio

    with tempfile.TemporaryDirectory(dir=os.environ.get("SLURM_TMPDIR")) as tmp:
        table = np.zeros(pix.size, dtype=[("label", "f8"), ("hpix", "i8"), ("features", "f8", (t.shape[0],)),
                                          ("fracgood", "f8")])
        table["label"], table["hpix"], table["features"], table["fracgood"] = counts[pix], pix, t[:, pix].T, 1.0
        path = os.path.join(tmp, "in.fits")
        fitsio.write(path, table, clobber=True)
        # DESI Y1 settings (desihub/LSS validation/run_sysnet.sh: 4 x 20 network, Poisson likelihood, 5-fold,
        # 5 chains, batch 1024, learning rate 0.003 from their range test) with the 70 epochs of
        # Rezaie et al. 2024; 200 epochs cost 2.5 GPU-hours per mock.
        cmd = [sys.executable, "-m", "sysnet", "-i", path, "-o", os.path.join(tmp, "out"), "-ax",
               *[str(k) for k in range(t.shape[0])], "-k", "-ne", "70", "-nc", "5", "-bs", "1024",
               "--model", "dnnp", "--loss", "pnll", "--nn_structure", "4", "20", "-lr", "0.003",
               "--eta_min", "1e-5"]
        subprocess.run(cmd, check=True, capture_output=True)
        res = fitsio.read(os.path.join(tmp, "out", "nn-weights.fits"))
    pred = np.zeros(12 * NSIDE**2)
    pred[res["hpix"]] = res["weight"].reshape(res["weight"].shape[0], -1).mean(axis=1)
    w = np.zeros_like(pred)
    w[pix] = np.clip(np.median(pred[pix]) / pred[pix], 0.5, 2.0)  # DESI's normalisation and weight clipping
    return w


def run(scenario: str, first: int, count: int, methods: list[str]) -> None:
    import pymaster as nmt
    from sys_mapping import (
        elasticnet_contamination_fit,
        iterative_systematics_decontamination,
    )

    geo = dr9_south(NSIDE)
    geo["mask"] = geo["mask"] * (hp.ud_grade(dr9_south(128)["mask"], NSIDE) > 0)
    mask = geo["mask"]
    pix = np.flatnonzero(mask > 0)
    t, names = dr9_templates(geo)
    raw = np.vstack([geo["ebv"], np.log(np.maximum(geo["stardens"], 1.0)), geo["depth"], geo["psf"]])
    lmax_sim = 3 * NSIDE - 1
    cl = _galaxy_cl(lmax_sim)
    sel, stars = scenario_selection(scenario, geo, t)
    star_rate = None if stars is None else stars
    s_true = sel + (0.0 if stars is None else stars / NGAL)

    b = nmt.NmtBin.from_edges(np.r_[2, 6, 10, 16, 24, 34, 48, 64, 84, 108, 136, 170, 210, 256, 310, 372, 440, 513],
                              np.r_[6, 10, 16, 24, 34, 48, 64, 84, 108, 136, 170, 210, 256, 310, 372, 440, 513, 768])
    f0 = nmt.NmtField(mask, None, spin=0, lmax=lmax_sim)
    wsp = nmt.NmtWorkspace.from_fields(f0, f0, b)
    tmpl = t[:, None, :] * mask

    def bandpowers(delta, noise, templates=None):
        f = nmt.NmtField(mask, [delta], templates=templates, lmax=lmax_sim)
        pcl = nmt.compute_coupled_cell(f, f)
        pcl = pcl - noise * 4 * np.pi / mask.size * np.sum(mask) / mask.size
        if templates is not None:
            pcl = pcl - nmt.deprojection_bias(f, f, cl[None] + noise * 4 * np.pi / mask.size)
        return wsp.decouple_cell(pcl)[0]

    cal = _isd_calibration(t, pix, cl, mask) if "isd" in methods else None
    out = {m: [] for m in methods}
    rec = {m: [] for m in methods}
    out["clean"] = []
    timing = {m: 0.0 for m in methods}
    for i in range(first, first + count):
        key = jax.random.key(10_000 + i)
        kd, kc = jax.random.split(key)
        delta = _delta_lognormal(cl, kd)
        clean = _counts_from_mock(delta, mask, NGAL, kc)
        cont = _counts_from_mock(delta, sel, NGAL, kc, star_rate)
        d0, n0 = _overdensity(clean, 1.0, mask)
        out["clean"].append(bandpowers(d0, n0))
        dc, _ = _overdensity(cont, 1.0, mask)
        for m in methods:
            t0 = time.time()
            if m == "namaster":
                dd, nn = _overdensity(cont, 1.0, mask)
                out[m].append(bandpowers(dd, nn, templates=tmpl))
                timing[m] += time.time() - t0
                continue
            if m == "none":
                w = np.ones(mask.size)
            elif m == "truth":
                w = np.where(mask > 0, 1.0 / np.where(s_true > 0, s_true, 1.0), 0.0)
            elif m == "isd":
                w = np.zeros(mask.size)
                w[pix] = iterative_systematics_decontamination(dc[pix], t[:, pix], chi2_68=cal, threshold=2.0).weights
            elif m == "enet":
                w = np.zeros(mask.size)
                w[pix] = elasticnet_contamination_fit(dc[pix], t[:, pix], l1_ratio=[0.1, 0.5, 0.9])[1]
            elif m in ("rf", "nn"):
                w = _regressis_weight(m, cont, raw, pix)
            elif m == "sysnet":
                w = _sysnet_weight(cont, t, pix)
            timing[m] += time.time() - t0
            dd, nn = _overdensity(cont, w, mask)
            out[m].append(bandpowers(dd, nn))
            s_est = 1.0 / w[pix]
            s_est /= s_est.mean()
            st = s_true[pix] / s_true[pix].mean()
            rec[m].append([np.corrcoef(s_est, st)[0, 1] if np.std(s_est) > 0 else 0.0, np.std(s_est / st - 1)])
        print(f"mock {i}: " + ", ".join(f"{m} {timing[m] / (i - first + 1):.1f}s" for m in methods), flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / f"{scenario}_{first:03d}_{'-'.join(methods)}.npz",
             ell=b.get_effective_ells(), cl_in=b.bin_cell(cl[None])[0],
             **{f"cl_{m}": np.asarray(v) for m, v in out.items()},
             **{f"rec_{m}": np.asarray(v) for m, v in rec.items() if v},
             **{f"time_{m}": timing[m] / count for m in methods})


def collect() -> None:
    plt = _plt()
    scenarios = ["null", "linear", "nonlinear", "physical"]
    methods = LIGHT + HEAVY
    labels = {"none": "no correction", "truth": "true selection", "namaster": "NaMaster deprojection",
              "isd": "ISD (DES)", "enet": "ElasticNet (DES)", "rf": "random forest (regressis)",
              "nn": "MLP (regressis)", "sysnet": "SYSNet"}
    summary = {}
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.4), sharey=True)
    for ax, sc in zip(axes, scenarios):
        files = sorted(OUT.glob(f"{sc}_*.npz"))
        if not files:
            continue
        data = [dict(np.load(f)) for f in files]
        ell = data[0]["ell"]
        clean_all = np.concatenate([d["cl_clean"] for d in data])
        sigma = clean_all.std(0)  # one-realisation statistical error per bandpower
        summary[sc] = {"n_mocks_light": int(sum(len(d["cl_clean"]) for d in data if "cl_isd" in d)), "methods": {}}
        for m in methods:
            diffs = [d[f"cl_{m}"] - d["cl_clean"] for d in data if f"cl_{m}" in d]
            if not diffs:
                continue
            diff = np.concatenate(diffs)
            low = ell < 100
            rz = (ell > 15) & (ell < 108)
            mean, err = diff.mean(0), diff.std(0) / math.sqrt(len(diff))
            recs = np.concatenate([d[f"rec_{m}"] for d in data if f"rec_{m}" in d]) if m != "namaster" else None
            frac = (diff[:, low] / np.mean(clean_all, 0)[low]).mean(1)  # per mock, averaged over l < 100
            summary[sc]["methods"][m] = {
                "n_mocks": int(len(diff)),
                "frac_bias_ell_lt_100_err": float(frac.std() / math.sqrt(len(frac))),
                # Rezaie et al. (2020) null-mock statistic: chi2 of the mean bias over six bandpowers above l = 12,
                # in units of the error on the mean of 100 mocks (dof 6, here 16 <= l < 108).
                "chi2_rezaie2020": float(np.sum((mean[rz] / (sigma[rz] / 10.0)) ** 2)),
                "bias_over_sigma_ell_lt_100": (mean[low] / sigma[low]).tolist(),
                "max_abs_bias_over_sigma_ell_lt_100": float(np.max(np.abs(mean[low] / sigma[low]))),
                "chi2_bias_all_bins": float(np.sum((mean / sigma) ** 2)),
                "frac_bias_ell_lt_100": float(np.mean(mean[low] / np.mean(clean_all, 0)[low])),
                "selection_corr": None if recs is None else float(recs[:, 0].mean()),
                "selection_rms_resid": None if recs is None else float(recs[:, 1].mean()),
                "time_s_per_mock": float(np.mean([d[f"time_{m}"] for d in data if f"time_{m}" in d])),
            }
            style = {"none": dict(color="0.6", ls="--"), "truth": dict(color="k")}.get(
                m, dict(color=f"C{methods.index(m) - 2}"))
            keep = ell < 512
            ax.errorbar(ell[keep] * (1 + 0.02 * methods.index(m)), (mean / sigma)[keep], (err / sigma)[keep],
                        marker="o", ms=3, lw=1, label=labels[m], **style)
        ax.axhline(0, color="k", lw=0.5)
        ax.set_xscale("log")
        ax.set_xlabel(r"multipole $\ell$")
        ax.set_title(f"{sc} contamination")
    axes[0].set_ylabel(r"$\langle C_\ell^{\rm cleaned} - C_\ell^{\rm clean} \rangle / \sigma_\ell$")
    axes[0].set_ylim(-3, 6)
    axes[-1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIGURES / "selection_mitigation_closure.png", dpi=130)
    (RESULTS / "selection_mitigation.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1)[:6000])


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["run", "collect"])
    p.add_argument("--scenario", default="linear")
    p.add_argument("--first", type=int, default=0)
    p.add_argument("--count", type=int, default=10)
    p.add_argument("--methods", default=",".join(LIGHT), help="comma-separated subset of " + ",".join(LIGHT + HEAVY))
    a = p.parse_args()
    if a.command == "run":
        run(a.scenario, a.first, a.count, a.methods.split(","))
    else:
        collect()


if __name__ == "__main__":
    main()
