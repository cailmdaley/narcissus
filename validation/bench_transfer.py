"""Head-to-head benchmark of transfer-function emulators on held-out DES Y6 Balrog injections.

Every code is trained on the same training subset and evaluated on the same
held-out test subset (sky regions never seen in training) built by
`validation/validate_transfer.py prepare`. Each code runs in its own process so
that peak memory is its own:

  data        draw the common training and test subsets
  narcissus   `narcissus.observe.transfer` (MLP detection + mixture density network)
  edelweiss   ETH edelweiss: isotonic-calibrated XGBoost classifier + pzflow conditional flow
  photerr     photerr analytic error model with per-object depth and an S/N detection threshold
  lookup      binned Balrog lookup: detection fraction and resampled measured outputs per cell
  merge       common metrics, validation/results/landscape/transfer.json and the figure

Run each subcommand through Slurm with the same allocation (16 CPUs) for the
CPU rows; ``narcissus --gpu`` repeats the narcissus timing on a GPU.
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from validate_transfer import (  # noqa: E402
    BANDS,
    INPUTS,
    OUTPUTS,
    SOFT_MEAS,
    SOFT_TRUE,
    WORK,
    detection_metrics,
    flux_from_luptitude,
    luptitude,
)

BENCH = WORK / "bench"
N_TRAIN = 4_000_000
N_TEST = 1_000_000
N_FLOW_TRAIN = 1_000_000


def _rss_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6


def data() -> None:
    BENCH.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(5)
    for split, n in (("train", N_TRAIN), ("test", N_TEST)):
        d = np.load(WORK / f"{split}.npz")
        rows = np.sort(rng.choice(len(d["detected"]), n, replace=False))
        det_rows = np.cumsum(d["detected"])[rows][d["detected"][rows]] - 1
        keys = dict.fromkeys(INPUTS + [f"ext_{b}" for b in BANDS] + [f"mag_{b}" for b in BANDS]
                             + [f"depth_{b}" for b in BANDS] + ["detected"])
        out = {k: d[k][rows] for k in keys}
        out.update({f"out_{k}": d[f"out_{k}"][det_rows] for k in OUTPUTS})
        np.savez(BENCH / f"{split}.npz", **out)
        print(split, n, int(out["detected"].sum()), flush=True)


def _load(split):
    d = np.load(BENCH / f"{split}.npz")
    x = {k: d[k].astype(np.float32) for k in INPUTS}
    y = d["detected"]
    out = {k: d[f"out_{k}"] for k in OUTPUTS}
    return d, x, y, out


def _write(code, version, p_det, emulated, timing, note=""):
    np.savez(BENCH / f"pred_{code}.npz", p_det=p_det, **{k: v for k, v in emulated.items()})
    (BENCH / f"timing_{code}.json").write_text(json.dumps({"code": code, "version": version, "note": note, **timing}, indent=1))
    print(json.dumps(timing, indent=1), flush=True)


# ---------------------------------------------------------------------------
# narcissus
# ---------------------------------------------------------------------------


def _apply_memory(model_file: Path, chunk_size: int) -> float:
    """Resident memory added by one `apply` call on the test set, measured in a fresh process (GB)."""
    import subprocess

    out = subprocess.run([sys.executable, __file__, "apply-memory", "--model", str(model_file),
                          "--chunk-size", str(chunk_size)], capture_output=True, text=True, check=True)
    return float(out.stdout.strip().splitlines()[-1])


def apply_memory(model_file: str, chunk_size: int) -> None:
    import jax

    from narcissus.observe import transfer

    def status(field):
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith(field):
                return float(line.split()[1]) / 1e6

    _, xte, _, _ = _load("test")
    model = transfer.load(model_file)
    Path("/proc/self/clear_refs").write_text("5")   # reset the peak-resident-memory counter (VmHWM)
    base = status("VmRSS:")
    lat = transfer.draw_latents(jax.random.key(0), model, len(next(iter(xte.values()))))
    out = transfer.apply(model, xte, lat, selection="expected", chunk_size=chunk_size)
    jax.block_until_ready(out)
    print(status("VmHWM:") - base)


def run_narcissus(gpu: bool, full: bool, steps: int, chunk_size: int) -> None:
    import jax
    from validate_transfer import model_path

    from narcissus.observe import transfer

    code = "narcissus-full" if full else ("narcissus-gpu" if gpu else "narcissus")
    _, xtr, ytr, otr = _load("train")
    _, xte, yte, _ = _load("test")
    rss0 = _rss_gb()
    keys = jax.random.split(jax.random.key(0), 3)
    if full:
        fitted = transfer.load(model_path(True))
        model = transfer.TransferModel(fitted.detection, fitted.measurement)
        summary = json.loads((WORK / "fit_summary.json").read_text())
        t_det, t_meas, steps = summary["detection_s"], summary["measurement_s"], summary["steps"]
        ytr = np.zeros(summary["n_train"], bool)
        ytr[: summary["n_train_detected"]] = True
    else:
        t = time.time()
        det = transfer.fit_detection(xtr, ytr, key=keys[0], steps=steps)
        jax.block_until_ready(det.params)
        t_det = time.time() - t
        xd = {k: v[ytr] for k, v in xtr.items()}
        t = time.time()
        meas = transfer.fit_measurement(xd, otr, key=keys[1], steps=2 * steps)
        jax.block_until_ready(meas.params)
        t_meas = time.time() - t
        model = transfer.TransferModel(det, meas)

    apply = jax.jit(lambda inp, lat: transfer.apply(model, inp, lat, selection="expected", chunk_size=chunk_size))
    xj = {k: jax.device_put(v) for k, v in xte.items()}
    lat0 = transfer.draw_latents(keys[2], model, N_TEST)
    jax.block_until_ready(apply(xj, lat0))
    times = []
    for i in range(3):
        lat_i = transfer.draw_latents(jax.random.fold_in(keys[2], i), model, N_TEST)
        t = time.time()
        res = jax.block_until_ready(apply(xj, lat_i))
        times.append(time.time() - t)
    res = {k: np.asarray(v) for k, v in res.items()}
    emulated = {k: res[k][yte] for k in OUTPUTS}
    model_file = BENCH / f"model_{code}.npz"
    transfer.save(model, model_file)
    timing = {"train_detection_s": t_det, "train_measurement_s": t_meas, "apply_s": min(times),
              "objects_per_s": N_TEST / min(times), "peak_rss_gb": _rss_gb(), "devices": str(jax.devices()),
              "steps": steps, "chunk_size": chunk_size, "training_device": "A100 GPU" if (gpu or full) else "CPU",
              "n_train_detection": int(len(ytr)), "n_train_measurement": int(ytr.sum())}
    if not gpu:
        timing["rss_apply_delta_gb"] = _apply_memory(model_file, chunk_size)
    _write(code, transfer.__name__, res["p_det"], emulated, timing)


# ---------------------------------------------------------------------------
# edelweiss (calibrated classifier + pzflow conditional normalising flow)
# ---------------------------------------------------------------------------


def run_edelweiss(epochs: int) -> None:
    import edelweiss
    import pzflow
    from edelweiss.classifier import Classifier
    from edelweiss.nflow import Nflow

    _, xtr, ytr, otr = _load("train")
    _, xte, yte, _ = _load("test")
    X = np.column_stack([xtr[k] for k in INPUTS])
    Xte = np.column_stack([xte[k] for k in INPUTS])
    rss0 = _rss_gb()
    t = time.time()
    clf = Classifier(scaler="quantile", clf="XGB", calibrate=True, params=INPUTS,
                     n_jobs=int(os.environ.get("SLURM_CPUS_PER_TASK", 1)))
    clf.train(X, ytr)
    t_det = time.time() - t

    rng = np.random.default_rng(1)
    det_idx = np.nonzero(ytr)[0]
    sub = rng.choice(len(det_idx), min(N_FLOW_TRAIN, len(det_idx)), replace=False)
    rec_dtype = [(k, "f8") for k in OUTPUTS + INPUTS]
    rec = np.empty(len(sub), dtype=rec_dtype)
    for k in OUTPUTS:
        rec[k] = otr[k][sub]
    for k in INPUTS:
        rec[k] = xtr[k][det_idx[sub]]
    flow = Nflow(output=OUTPUTS, input=INPUTS, scaler="quantile")
    t = time.time()
    flow.train(rec, epochs=epochs, batch_size=1024, progress_bar=False, verbose=False, min_loss=50)
    t_meas = time.time() - t

    cond = np.empty(N_TEST, dtype=[(k, "f8") for k in INPUTS])
    for k in INPUTS:
        cond[k] = xte[k]
    times = []
    for i in range(2):
        t = time.time()
        p = clf.predict_proba(Xte)
        s = flow.sample(cond, n_samples=1)
        times.append(time.time() - t)
    emulated = {k: np.asarray(s[k])[yte] for k in OUTPUTS}
    n_bad = int(sum(np.sum(~np.isfinite(np.asarray(s[k]))) for k in OUTPUTS))
    timing = {"train_detection_s": t_det, "train_measurement_s": t_meas, "apply_s": min(times),
              "objects_per_s": N_TEST / min(times), "peak_rss_gb": _rss_gb(), "rss_after_load_gb": rss0,
              "rss_apply_delta_gb": _rss_gb() - rss0, "flow_epochs": epochs, "nonfinite_samples": n_bad,
              "n_train_detection": int(len(ytr)), "n_train_measurement": int(len(sub)),
              "pzflow_version": pzflow.__version__}
    _write("edelweiss", getattr(edelweiss, "__version__", "0.2.0"), p, emulated, timing,
           note=f"XGBoost + isotonic CalibratedClassifierCV(cv=2), quantile scaling; pzflow {pzflow.__version__} "
                f"rational-quadratic spline flow, {epochs} epochs on {len(sub):,} detected objects")


# ---------------------------------------------------------------------------
# photerr (analytic error model, per-object depth, S/N detection threshold)
# ---------------------------------------------------------------------------


def run_photerr() -> None:
    import pandas as pd
    import photerr

    dtr, _, ytr, _ = _load("train")
    dte, _, yte, _ = _load("test")
    xtr, xte = dict(dtr), dict(dte)
    rss0 = _rss_gb()

    def degrade(x, seed):
        cat = {b: x[f"mag_{b}"] + x[f"ext_{b}"] for b in BANDS}
        cat.update({f"m5_{b}": x[f"depth_{b}"] + 2.5 * np.log10(2.0) for b in BANDS})
        model = photerr.ErrorModel(nYrObs=1, nVisYr=1, gamma={b: 0.039 for b in BANDS}, m5Template="m5_{band}", tvisRef=90.0,
                                   sigmaSys=0.005, ndMode="flag", ndFlag=np.nan, decorrelate=True,
                                   tvis={b: 90.0 for b in BANDS}, airmass={b: 1.2 for b in BANDS},
                                   Cm={b: 25.0 for b in BANDS}, dCmInf={b: 0.0 for b in BANDS},
                                   msky={b: 21.0 for b in BANDS}, mskyDark={b: 21.0 for b in BANDS},
                                   theta={b: 1.0 for b in BANDS}, km={b: 0.1 for b in BANDS})
        return model(pd.DataFrame(cat), random_state=seed)

    # One free parameter: the i-band S/N threshold that reproduces the training detected fraction.
    t = time.time()
    tr = degrade(xtr, 0)
    snr_tr = 1.0857 / tr["i_err"].to_numpy()
    thr = np.quantile(snr_tr[np.isfinite(snr_tr)], 1 - ytr.mean())
    t_fit = time.time() - t
    times = []
    for i in range(2):
        t = time.time()
        te = degrade(xte, 1 + i)
        times.append(time.time() - t)
    snr = 1.0857 / te["i_err"].to_numpy()
    p = (snr > thr).astype(float)
    emulated = {}
    for b in BANDS:
        obs_mag = te[b].to_numpy() - xte[f"ext_{b}"]
        f_obs = 10 ** (-0.4 * (obs_mag - 30.0))
        f_err = te[f"{b}_err"].to_numpy() * f_obs / 1.0857
        f_true = flux_from_luptitude(xte[f"mag_{b}"], SOFT_TRUE)
        emulated[f"dmag_{b}"] = (luptitude(f_obs, SOFT_MEAS) - luptitude(f_true, SOFT_MEAS))[yte]
        emulated[f"log_flux_err_{b}"] = np.log10(f_err)[yte]
    timing = {"train_detection_s": t_fit, "train_measurement_s": 0.0, "apply_s": min(times),
              "objects_per_s": N_TEST / min(times), "peak_rss_gb": _rss_gb(), "rss_after_load_gb": rss0,
              "rss_apply_delta_gb": _rss_gb() - rss0, "snr_threshold_i": float(thr)}
    _write("photerr", photerr.__version__, p, emulated, timing,
           note="point-source errors from per-object 5-sigma depth (DES MAGLIM + 0.75); detection = i-band S/N above "
                "the threshold matching the training detected fraction; no size, S/N or T_ratio outputs")


# ---------------------------------------------------------------------------
# lookup (binned Balrog transfer: detection fraction and resampled outputs per cell)
# ---------------------------------------------------------------------------

LOOKUP_AXES = {"mag_i": np.arange(16.0, 28.01, 0.2), "margin_i": np.arange(-4.0, 8.01, 0.5),
               "size": np.array([-10, -1, 0, 0.5, 1, 1.5, 2, 2.5, 3, 4, 10])}


def _cells(x):
    idx = np.zeros(len(x["mag_i"]), np.int64)
    for k, e in LOOKUP_AXES.items():
        idx = idx * (len(e) + 1) + np.digitize(x[k], e)
    return idx


def run_lookup() -> None:
    _, xtr, ytr, otr = _load("train")
    _, xte, yte, _ = _load("test")
    rss0 = _rss_gb()
    t = time.time()
    ctr = _cells(xtr)
    ncell = int(np.prod([len(e) + 1 for e in LOOKUP_AXES.values()]))
    n = np.bincount(ctr, minlength=ncell)
    k = np.bincount(ctr, ytr, minlength=ncell)
    frac = (k + 0.5) / (n + 1.0)
    det_cells = ctr[ytr]
    order = np.argsort(det_cells, kind="stable")
    starts = np.searchsorted(det_cells[order], np.arange(ncell + 1))
    out_tr = np.column_stack([otr[o] for o in OUTPUTS])
    t_fit = time.time() - t
    rng = np.random.default_rng(3)
    times = []
    for i in range(2):
        t = time.time()
        cte = _cells(xte)
        p = frac[cte]
        lo, hi = starts[cte], starts[cte + 1]
        empty = hi == lo
        pick = lo + np.floor(rng.random(len(cte)) * np.maximum(hi - lo, 1)).astype(np.int64)
        pick = np.where(empty, rng.integers(0, len(order), len(cte)), pick)
        sampled = out_tr[order[pick]]
        times.append(time.time() - t)
    emulated = {o: sampled[yte, j] for j, o in enumerate(OUTPUTS)}
    timing = {"train_detection_s": t_fit, "train_measurement_s": 0.0, "apply_s": min(times),
              "objects_per_s": N_TEST / min(times), "peak_rss_gb": _rss_gb(), "rss_after_load_gb": rss0,
              "rss_apply_delta_gb": _rss_gb() - rss0, "n_cells": ncell, "empty_cell_fraction_test": float(empty.mean())}
    _write("lookup", "this script", p, emulated, timing,
           note="cells in true i magnitude (0.2 mag), depth margin (0.5 mag) and size; P_det = detected fraction "
                "per cell, outputs resampled jointly from detected training objects in the same cell")


# ---------------------------------------------------------------------------
# merge
# ---------------------------------------------------------------------------


def _energy_distance(a, b, rng, n=20_000):
    a = a[rng.choice(len(a), min(n, len(a)), replace=False)]
    b = b[rng.choice(len(b), min(n, len(b)), replace=False)]

    def mean_dist(x, y):
        tot = 0.0
        for s in range(0, len(x), 2000):
            tot += np.sqrt(((x[s:s + 2000, None, :] - y[None, :, :]) ** 2).sum(-1)).sum()
        return tot / (len(x) * len(y))

    return float(2 * mean_dist(a, b) - mean_dist(a, a) - mean_dist(b, b))


def merge() -> None:
    import matplotlib.pyplot as plt
    from validate_transfer import conditional_quantiles

    d, xte, yte, obs = _load("test")
    rng = np.random.default_rng(0)
    rows = []
    summary = {}
    hardware = {"cpu": "Narval AMD EPYC 7532, 16 cores", "gpu": "NVIDIA A100 MIG slice 3g.20gb"}
    mag_det = d["mag_i"][yte]
    q_edges = np.arange(18.0, 25.51, 0.5)
    scale = {k: np.std(obs[k]) for k in OUTPUTS}
    for code in ("narcissus", "narcissus-gpu", "narcissus-full", "edelweiss", "photerr", "lookup"):
        f = BENCH / f"pred_{code}.npz"
        if not f.exists():
            continue
        pred = np.load(f)
        timing = json.loads((BENCH / f"timing_{code}.json").read_text())
        p = np.clip(pred["p_det"], 0, 1)
        m = detection_metrics(p, yte)
        res = {k: m[k] for k in ("auc", "brier", "log_loss", "ece", "mean_p", "detected_fraction")}
        avail = [k for k in OUTPUTS if k in pred.files]
        ks, qerr, werr = {}, {}, {}
        for k in avail:
            e = pred[k]
            fin = np.isfinite(e)
            a, b = np.sort(obs[k]), np.sort(e[fin])
            grid = np.quantile(np.concatenate([a, b]), np.linspace(0.001, 0.999, 500))
            ks[k] = float(np.max(np.abs(np.searchsorted(a, grid) / len(a) - np.searchsorted(b, grid) / len(b))))
            qo = conditional_quantiles(mag_det[fin], obs[k][fin], q_edges)
            qe = conditional_quantiles(mag_det[fin], e[fin], q_edges)
            good = np.all(np.isfinite(qo) & np.isfinite(qe), axis=1)
            qerr[k] = float(np.sqrt(np.mean(((qo[good, 1] - qe[good, 1]) / scale[k]) ** 2)))
            werr[k] = float(np.median(np.abs((qe[good, 2] - qe[good, 0]) / (qo[good, 2] - qo[good, 0]) - 1)))
        res["ks_per_output"] = ks
        res["median_offset_rms_per_output"] = qerr
        res["width_error_per_output"] = werr
        res["outputs_emulated"] = avail
        common = [k for k in OUTPUTS if k.startswith("dmag") or k.startswith("log_flux_err")]
        if all(k in avail for k in common):
            A = np.column_stack([obs[k] / scale[k] for k in common])
            B = np.column_stack([pred[k] / scale[k] for k in common])
            fin = np.all(np.isfinite(B), axis=1)
            res["energy_distance_photometry"] = _energy_distance(A, B[fin], rng)
        if len(avail) == len(OUTPUTS):
            A = np.column_stack([obs[k] / scale[k] for k in OUTPUTS])
            B = np.column_stack([pred[k] / scale[k] for k in OUTPUTS])
            fin = np.all(np.isfinite(B), axis=1)
            res["energy_distance_all"] = _energy_distance(A, B[fin], rng)
        res.update(timing)
        summary[code] = res
        hw = hardware["gpu"] if code == "narcissus-gpu" else hardware["cpu"]
        cmd = f"python validation/bench_transfer.py {code.replace('-gpu', ' --gpu').replace('-full', ' --full')}"
        problem = f"DES Y6 Balrog metadetect, train {timing.get('n_train_detection', N_TRAIN):,} injections, test {N_TEST:,} held-out injections"
        for metric, value, units in (
            ("detection_auc", res["auc"], ""), ("detection_brier", res["brier"], ""),
            ("detection_ece", res["ece"], ""),
            ("photometry_energy_distance", res.get("energy_distance_photometry"), "standardised"),
            ("all_outputs_energy_distance", res.get("energy_distance_all"), "standardised"),
            ("dmag_i_ks", ks.get("dmag_i"), ""), ("log_s2n_ks", ks.get("log_s2n"), ""),
            ("throughput", timing["objects_per_s"], "objects/s"), ("apply_time_1M", timing["apply_s"], "s"),
            ("train_time", timing["train_detection_s"] + timing["train_measurement_s"], "s"),
            ("peak_rss", timing["peak_rss_gb"], "GB"),
            ("apply_memory_1M", timing.get("rss_apply_delta_gb"), "GB"),
        ):
            if value is None:
                continue
            rows.append({"stage": "transfer", "code": code, "version": timing.get("version", ""), "problem": problem,
                         "metric": metric, "value": float(value), "units": units, "hardware": hw,
                         "command": cmd, "note": timing.get("note", "")})
    out = Path("validation/results/landscape")
    out.mkdir(parents=True, exist_ok=True)
    (out / "transfer.json").write_text(json.dumps(rows, indent=1))
    (Path("validation/results") / "transfer_bench_summary.json").write_text(json.dumps(summary, indent=1, default=float))
    print(json.dumps({c: {k: v for k, v in s.items() if not isinstance(v, dict)} for c, s in summary.items()},
                     indent=1, default=float))

    plt.style.use("docs/assets/narcissus.mplstyle")
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    edges = np.arange(18, 26.01, 0.25)
    idx = np.digitize(d["mag_i"], edges) - 1
    ok = (idx >= 0) & (idx < len(edges) - 1)
    cen = 0.5 * (edges[1:] + edges[:-1])
    nb = np.bincount(idx[ok], minlength=len(cen))
    axes[0].plot(cen, np.bincount(idx[ok], yte[ok], minlength=len(cen)) / nb, "k.", label="Balrog (held out)")
    for code in summary:
        p = np.load(BENCH / f"pred_{code}.npz")["p_det"]
        axes[0].plot(cen, np.bincount(idx[ok], p[ok], minlength=len(cen)) / nb, label=code)
    axes[0].set(xlabel="true $i$ magnitude", ylabel="detected fraction", title="Detection")
    axes[0].legend()
    q_cen = 0.5 * (q_edges[1:] + q_edges[:-1])
    axes[1].plot(q_cen, conditional_quantiles(mag_det, obs["dmag_i"], q_edges)[:, 1], "k.", label="Balrog (held out)")
    for code in summary:
        p = np.load(BENCH / f"pred_{code}.npz")
        if "dmag_i" in p.files:
            fin = np.isfinite(p["dmag_i"])
            axes[1].plot(q_cen, conditional_quantiles(mag_det[fin], p["dmag_i"][fin], q_edges)[:, 1], label=code)
    axes[1].set(xlabel="true $i$ magnitude", ylabel=r"median $m_i^{\rm meas} - m_i^{\rm true}$ [mag]",
                title="Measured $-$ true magnitude")
    codes = list(summary)
    axes[2].barh(codes, [summary[c]["objects_per_s"] for c in codes])
    axes[2].set(xscale="log", xlabel="objects per second (1M objects)", title="Throughput")
    fig.tight_layout()
    fig.savefig("docs/figures/transfer_landscape.png", dpi=150)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("code", choices=["data", "narcissus", "edelweiss", "photerr", "lookup", "merge", "apply-memory"])
    p.add_argument("--chunk-size", type=int, default=65_536)
    p.add_argument("--model", help="model file for apply-memory")
    p.add_argument("--gpu", action="store_true")
    p.add_argument("--full", action="store_true", help="evaluate the model fitted by validate_transfer.py fit")
    p.add_argument("--steps", type=int, default=20_000)
    p.add_argument("--epochs", type=int, default=30)
    a = p.parse_args()
    if a.code == "data":
        data()
    elif a.code == "narcissus":
        run_narcissus(a.gpu, a.full, a.steps, a.chunk_size)
    elif a.code == "apply-memory":
        apply_memory(a.model, a.chunk_size)
    elif a.code == "edelweiss":
        run_edelweiss(a.epochs)
    elif a.code == "photerr":
        run_photerr()
    elif a.code == "lookup":
        run_lookup()
    else:
        merge()
