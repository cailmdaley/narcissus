"""Shape noise of weighted samples: `narcissus.observe.transfer` against ShapePipe on simulated UNIONS tiles.

The tables are ShapePipe (ngmix metacalibration) measurements of simulated tiles matched to their truth,
one row per preselected object, split by sky block into training, validation and test tiles
(`emu_{train,val,test}.npz`, written by `validation/real_pipeline/track_a/emulator_weights.py`). Each row has
the true and condition inputs, the measured log signal-to-noise, log size and log shape error in the
unsheared and the four sheared arms, and the measured ellipticities.

The emulator models the shape error through its excess over a fixed cubic in log signal-to-noise and log
size. The shape error follows the other two along a curved sheet only 0.09 thick, and the position across
the sheet tells how elliptical the measured galaxy is.

Subcommands:
  fit       fit every layer but detection, which comes from ``--base``
  check     predicted and measured statistics of weighted samples, on the same rows
  optimise  optimise a quadratic log-weight through the emulator, or, without ``--model``, on the training
            tiles' own sheared arms: the best any emulator can do within the family
  figure    shape variance against each measured quantity: measured, predicted and drawn

    python validation/validate_transfer_shape_noise.py fit --base base.npz --model new.npz
    python validation/validate_transfer_shape_noise.py optimise --model new.npz --like like.npz --out weight.npz
    python validation/validate_transfer_shape_noise.py check --model new.npz --split val --weights weight.npz
"""

from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path
import time

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize

from narcissus.observe import selection, transfer

TRUE_INPUTS = ("mag_true", "z_true", "is_blend", "flux_frac", "seeing", "depth", "log_density", "log_t_psf",
               "e_psf_amp", "n_epoch")
MEASURED = ("log_snr", "log_size", "shape_error_excess")
ARM_COLUMN = {"log_snr": "snr", "log_size": "size", "shape_error_excess": "excess"}
BOX = {"log_snr": (np.log(10.0), np.log(500.0)), "log_size": (np.log(0.4), np.log(9.0))}
STEP = 0.01
Z_EDGES = np.array([0.1, 0.38, 0.55, 0.75, 1.2])
CLIP = 4.0
RESULTS = Path("validation/results")


def typical_shape_error(log_snr, log_size):
    """Log shape error typical of a signal-to-noise and size: a cubic fitted to the training tiles."""
    a, b = (log_snr - 3.0728) / 0.8610, (log_size + 0.1398) / 0.9726
    return (-2.6959 - 0.3708 * b + 0.0033 * b**2 + 0.0093 * b**3
            + a * (-0.6425 - 0.1403 * b + 0.0299 * b**2) + a**2 * (-0.0852 + 0.0194 * b) + 0.0083 * a**3)


def load_table(data: Path, split: str, rows: int | None = None, seed: int | None = None) -> dict[str, np.ndarray]:
    """One split of the matched table; ``rows`` keeps the first rows, or a random subset when ``seed`` is given."""
    d = dict(np.load(data / f"emu_{split}.npz"))
    d["shape_error_excess"] = d["log_g_err"] - typical_shape_error(d["log_snr"], d["log_size"])
    for arm in ("plus", "minus"):
        d[f"y_{arm}_excess"] = d[f"y_{arm}_gerr"] - typical_shape_error(d[f"y_{arm}_snr"], d[f"y_{arm}_size"])
    n = len(d["detected"])
    if rows is None or rows >= n:
        return d
    keep = slice(rows) if seed is None else np.sort(np.random.default_rng(seed).choice(n, rows, replace=False))
    return {k: v[keep] for k, v in d.items()}


def fit(args) -> None:
    d = load_table(args.data, "train")
    det = d["detected"].astype(bool)
    base = transfer.load(args.base)
    x = {k: jnp.asarray(d[k][det], jnp.float32) for k in TRUE_INPUTS}
    xy = {**x, **{k: jnp.asarray(d[k][det], jnp.float32) for k in MEASURED}}
    e_obs, e_psf, e_plus, e_minus = (jnp.asarray(d[k][det], jnp.float32) for k in ("e_obs", "e_psf", "e_plus", "e_minus"))
    keys = jax.random.split(jax.random.key(args.seed), 4)

    t = time.time()
    measurement = transfer.fit_measurement(x, {k: xy[k] for k in MEASURED}, key=keys[3], n_components=args.components,
                                           hidden=(64, 64), steps=args.steps)
    print(f"measurement {time.time() - t:.0f}s", flush=True)
    shapes = transfer.fit_shapes(xy, jnp.zeros_like(e_obs), e_psf, e_obs, key=keys[0], hidden=(16, 16),
                                 steps=args.steps)
    print(f"shapes {time.time() - t:.0f}s", flush=True)
    response = transfer.fit_shear_response(xy, e_plus, e_minus, step=STEP, key=keys[1], hidden=(16, 16),
                                           steps=args.steps, weight_decay=3e-5)
    print(f"response {time.time() - t:.0f}s", flush=True)
    coupling = transfer.fit_shear_coupling(
        measurement, shapes, xy, e_plus=e_plus, e_minus=e_minus,
        y_plus={k: d[f"y_plus_{v}"][det] for k, v in ARM_COLUMN.items()},
        y_minus={k: d[f"y_minus_{v}"][det] for k, v in ARM_COLUMN.items()},
        step=STEP, key=keys[2], lensing_fn=_no_lensing, steps=args.steps)
    print(f"coupling {time.time() - t:.0f}s", flush=True)
    transfer.save(dataclasses.replace(base, measurement=measurement, shapes=shapes, response=response, coupling=coupling), args.model)


def _no_lensing(inputs, kappa, shear_u, e_abs):
    """The truth table has no intrinsic ellipticity, so the coupling layer carries the whole shear shift."""
    return dict(inputs)


def quadratic_weight(y, phi, mean, scale):
    """``exp(C tanh(q / C))``, ``q`` a quadratic in standardised log signal-to-noise, log size and, for D = 3, log shape error."""
    d = mean.shape[0]
    columns = [y["log_snr"], y["log_size"]]
    if d == 3:
        columns.append(y["shape_error_excess"] + typical_shape_error(*columns))
    u = (jnp.stack(columns, axis=-1) - mean) / scale
    rows, cols = np.triu_indices(d)
    upper = jnp.zeros((d, d), u.dtype).at[rows, cols].set(phi[d:])
    b = upper + upper.T - jnp.diag(jnp.diag(upper))
    q = u @ phi[:d] + 0.5 * jnp.sum((u @ b) * u, axis=-1)
    return jnp.exp(CLIP * jnp.tanh(q / CLIP))


def load_weight(path: Path):
    """``(phi, mean, scale)`` of a saved quadratic weight; two or three measured quantities."""
    w = np.load(path)
    b = 0.5 * (w["B"] + w["B"].T)
    phi = np.concatenate([w["alpha"], b[np.triu_indices(len(w["alpha"]))]])
    return tuple(np.asarray(a, np.float64) for a in (phi, w["mean"], w["scale"]))


def measured_statistics(d, phi, mean, scale) -> dict[str, float]:
    """Statistics of the weighted sample from the table's own sheared arms, with a 100-block jackknife."""
    def weight(y_all, ok):
        ok = ok & np.all([np.isfinite(y_all[k]) for k in MEASURED], axis=0)
        for k, (lo, hi) in BOX.items():
            with np.errstate(invalid="ignore"):
                ok &= (y_all[k] > lo) & (y_all[k] < hi)
        y = {k: jnp.asarray(np.where(ok, v, 0.0), jnp.float64) for k, v in y_all.items()}
        return np.where(ok, np.asarray(quadratic_weight(y, phi, mean, scale)), 0.0)

    n = len(d["detected"])
    w = weight({k: d[k] for k in MEASURED}, d["detected"].astype(bool))
    e = d["e_obs"].astype(np.float64)
    cols = [np.ones(n), w, w**2, w**2 * 0.5 * np.sum(e**2, axis=1)]
    for c in (0, 1):
        r = (d["e_plus"][:, c] - d["e_minus"][:, c]).astype(np.float64) / (2 * STEP)
        cols.append(w * np.where(np.isfinite(r), r, 0.0))
        for arm in ("plus", "minus"):
            wa = weight({k: d[f"y_{arm}_{v}"][:, c] for k, v in ARM_COLUMN.items()}, np.ones(n, bool))
            cols += [wa, wa * e[:, c]]
    block = np.arange(n) * 100 // n
    sums = np.stack([np.bincount(block, c, 100) for c in cols])

    def stats(s):
        r_sel = 0.5 * sum((s[i + 2] / s[i + 1] - s[i + 4] / s[i + 3]) / (2 * STEP) for i in (4, 9))
        return _summary(s[1] ** 2 / s[2] / s[0], np.sqrt(s[3] / s[2]), 0.5 * (s[4] + s[9]) / s[1], r_sel)

    total = sums.sum(axis=1)
    jack = [stats(total - sums[:, i]) for i in range(100)]
    out = stats(total)
    return {**out, "err": {k: float(np.std([j[k] for j in jack]) * np.sqrt(99)) for k in out}}


def _summary(n_eff, sigma_e, r_gamma, r_sel) -> dict[str, float]:
    out = dict(n_eff=n_eff, sigma_e=sigma_e, R_gamma=r_gamma, R_sel=r_sel, R_total=r_gamma + r_sel,
               information=n_eff * (r_gamma + r_sel) ** 2 / sigma_e**2)
    return {k: float(v) for k, v in out.items()}


def population(d) -> dict[str, jnp.ndarray]:
    return {**{k: jnp.asarray(d[k], jnp.float64) for k in TRUE_INPUTS}, "z": jnp.asarray(d["z_true"], jnp.float64),
            "e_psf": jnp.asarray(d["e_psf"], jnp.float64)}


def conditions(names, mean, scale, n_quad: int) -> dict:
    mean, scale = jnp.asarray(mean), jnp.asarray(scale)
    return {
        "outputs": names, "z_edges": Z_EDGES, "cuts_fn": lambda phi, inp: BOX, "lensing_fn": _no_lensing,
        "weight_fn": lambda y, phi, inp: quadratic_weight(y, phi, mean, scale),
        "n_quad": n_quad, "chunk_size": 2**17 // n_quad ** len(MEASURED),
    }


def predicted_statistics(model, pop, phi, mean, scale, n_quad: int = 4) -> dict[str, float]:
    cond = conditions(MEASURED[: len(mean)], mean, scale, n_quad)
    s = jax.jit(lambda p: selection.selected_sample(p, model, pop, cond))(jnp.asarray(phi))
    return _summary(*(s[k][0] for k in ("n_eff", "sigma_e", "R_gamma", "R_sel")))


def drawn_statistics(model, d, phi, mean, scale, seed: int = 0) -> dict[str, float]:
    """Statistics of catalogues drawn with `transfer.apply` at shears of ``+-STEP``, same latents."""
    n = len(d["detected"])
    inputs = {k: jnp.asarray(d[k], jnp.float64) for k in TRUE_INPUTS}
    latents = transfer.draw_latents(jax.random.key(seed), model, n, dtype=jnp.float64)
    zeros = jnp.zeros((n, 2))
    mean_e = {}
    for c, sign in ((0, 0), (0, 1), (0, -1), (1, 1), (1, -1)):
        gamma = zeros.at[:, c].set(sign * STEP)
        cat = transfer.apply(model, inputs, latents, e_int=zeros, e_psf=jnp.asarray(d["e_psf"], jnp.float64), gamma=gamma)
        w = cat["weight"] * quadratic_weight(cat, phi, mean, scale)
        for k, (lo, hi) in BOX.items():
            w = w * ((cat[k] > lo) & (cat[k] < hi))
        mean_e[c, sign] = float(jnp.sum(w * cat["e"][:, c]) / jnp.sum(w))
        if sign == 0:
            v = 0.5 * jnp.sum(cat["e"] ** 2, axis=1)
            n_eff, sigma_e = jnp.sum(w) ** 2 / jnp.sum(w**2) / n, jnp.sqrt(jnp.sum(w**2 * v) / jnp.sum(w**2))
    r_total = 0.5 * sum((mean_e[c, 1] - mean_e[c, -1]) / (2 * STEP) for c in (0, 1))
    return dict(n_eff=float(n_eff), sigma_e=float(sigma_e), R_total=r_total,
                information=float(n_eff * r_total**2 / sigma_e**2))


def check(args) -> None:
    d, model = load_table(args.data, args.split, args.rows), transfer.load(args.model)
    pop, results = population(d), {}
    uniform = (np.zeros(9), np.zeros(3), np.ones(3))
    for name, w in {"uniform": uniform, **{p.stem: load_weight(p) for p in args.weights}}.items():
        row = {"measured": measured_statistics(d, *w), "predicted": predicted_statistics(model, pop, *w, args.n_quad)}
        if model.coupling is not None:
            row["drawn"] = drawn_statistics(model, d, *w)
        results[name] = row
        print(name)
        for k, v in row["measured"].items():
            if k != "err":
                print(f"  {k:12s} measured {v:8.4f} +- {row['measured']['err'][k]:.4f}   " + "   ".join(
                    f"{kind} {row[kind][k]:8.4f} ({100 * (row[kind][k] / v - 1):+5.1f}%)"
                    for kind in ("predicted", "drawn") if k in row.get(kind, {})), flush=True)
    if args.out:
        args.out.write_text(json.dumps(results, indent=1) + "\n")


def emulated_information(args, d, mean, scale):
    """``f(phi)``: log of the shear information predicted by the emulator for the rows of ``d``."""
    model, pop = transfer.load(args.model), population(d)
    cond = conditions(MEASURED[: len(mean)], mean, scale, args.n_quad)
    cache = selection.prepare_sample_cache(model, pop, cond)
    fixed = {k: cache.pop(k) for k in ("outputs", "dtype", "n_chunks", "chunk_size", "n_bins")}

    def log_information(phi, cache):
        s = selection.selected_sample(phi, model, {}, {**cond, "cache": {**fixed, **cache}})
        return jnp.log(s["n_eff"][0] * (s["R_total"][0] / s["sigma_e"][0]) ** 2)

    return log_information, cache


def measured_information(d, mean, scale):
    """``f(phi)``: log of the shear information measured on the sheared arms of ``d``, differentiable in ``phi``."""
    n = len(d["detected"])

    def arm(y, ok):
        ok = ok & np.all([np.isfinite(y[k]) for k in MEASURED], axis=0)
        for k, (lo, hi) in BOX.items():
            with np.errstate(invalid="ignore"):
                ok = ok & (y[k] > lo) & (y[k] < hi)
        return {k: jnp.asarray(np.where(ok, y[k], 0.0), jnp.float64) for k in MEASURED}, jnp.asarray(ok, jnp.float64)

    e = jnp.asarray(np.nan_to_num(d["e_obs"].astype(np.float64)))
    r = jnp.asarray(np.nan_to_num((d["e_plus"] - d["e_minus"]).astype(np.float64) / (2 * STEP)))
    data = {"base": arm({k: d[k] for k in MEASURED}, d["detected"].astype(bool)), "e": e, "r": r,
            "arms": [[arm({k: d[f"y_{a}_{v}"][:, c] for k, v in ARM_COLUMN.items()}, np.ones(n, bool))
                      for a in ("plus", "minus")] for c in (0, 1)]}

    def log_information(phi, data):
        def weight(y, ok):
            return quadratic_weight(y, phi, mean, scale) * ok

        e, w = data["e"], weight(*data["base"])
        response = jnp.sum(w[:, None] * data["r"]) / 2 / jnp.sum(w)
        for c, (plus, minus) in enumerate(data["arms"]):
            mean_e = [jnp.sum(weight(*a) * e[:, c]) / jnp.sum(weight(*a)) for a in (plus, minus)]
            response += 0.5 * (mean_e[0] - mean_e[1]) / (2 * STEP)
        shape_noise = jnp.sum(w**2 * 0.5 * jnp.sum(e**2, axis=1))
        return jnp.log(jnp.sum(w) ** 2 / n * response**2 / shape_noise)

    return log_information, data


def optimise(args) -> None:
    """Maximise ``n_eff (R / sigma_e)^2`` over the quadratic family of ``--like``'s measured quantities."""
    d = load_table(args.data, "train", args.rows, seed=args.seed)
    _, mean, scale = load_weight(args.like)
    log_information, data = (emulated_information(args, d, mean, scale) if args.model
                             else measured_information(d, mean, scale))
    loss = jax.jit(jax.value_and_grad(lambda phi, data: 1e-4 * jnp.sum(phi**2) - log_information(phi, data)))

    def objective(phi):
        value, grad = loss(jnp.asarray(phi), data)
        return float(value), np.asarray(grad)

    dim = len(mean)
    n_phi = dim * (dim + 3) // 2
    t = time.time()
    best = minimize(objective, np.zeros(n_phi), jac=True, method="L-BFGS-B", bounds=[(-3, 3)] * n_phi,
                    options=dict(maxiter=300, ftol=1e-9))
    upper = np.zeros((dim, dim))
    upper[np.triu_indices(dim)] = best.x[dim:]
    like = np.load(args.like)
    meta = {**json.loads(str(like["meta"])), "name": args.out.stem, "metadata": {"message": str(best.message)}}
    np.savez(args.out, meta=np.array(json.dumps(meta)), mean=like["mean"], scale=like["scale"],
             alpha=best.x[:dim].astype(np.float32),
             B=(upper + upper.T - np.diag(np.diag(upper))).astype(np.float32))
    print(f"{args.out} log information {-best.fun:.5f}, {best.message} after {best.nit} steps, "
          f"{time.time() - t:.0f}s; phi {np.round(best.x, 3)}")


def shape_variance_curves(args) -> dict:
    """Mean ``|e|^2 / 2`` of detected objects in bins of each measured quantity, with the values the figure shows."""
    d, model = load_table(args.data, args.split), transfer.load(args.model)
    train = load_table(args.data, "train")
    ok = train["detected"].astype(bool)
    x_only = transfer.fit_shapes({k: jnp.asarray(train[k][ok], jnp.float32) for k in TRUE_INPUTS},
                                 *(jnp.asarray(a[ok], jnp.float32) for a in (0 * train["e_obs"], train["e_psf"], train["e_obs"])),
                                 key=jax.random.key(args.seed), hidden=(16, 16), steps=args.steps)
    det = d["detected"].astype(bool)
    x = {k: jnp.asarray(d[k][det], jnp.float64) for k in TRUE_INPUTS}
    n, e_psf = int(det.sum()), jnp.asarray(d["e_psf"][det], jnp.float64)
    y = {k: d[k][det].astype(np.float64) for k in MEASURED}

    def variance(shapes, columns):
        _, alpha, log_sigma = transfer._evaluate(shapes, columns).T
        return np.asarray(0.5 * alpha**2 * jnp.sum(e_psf**2, axis=1) + transfer._noise_variance(log_sigma))

    catalogues = {
        "measured": (y, 0.5 * np.sum(d["e_obs"][det].astype(np.float64) ** 2, axis=1)),
        "true_only": (y, variance(x_only, x)),
        "repaired": (y, variance(model.shapes, {**x, **y})),
    }
    zeros = jnp.zeros((n, 2))
    draws = [transfer.apply(model, x, transfer.draw_latents(jax.random.key(s), model, n, dtype=jnp.float64), e_int=zeros,
                            e_psf=e_psf, gamma=zeros, selection="expected") for s in range(8)]
    catalogues["drawn"] = ({k: np.concatenate([c[k] for c in draws]) for k in MEASURED},
                           np.concatenate([0.5 * jnp.sum(c["e"] ** 2, axis=1) for c in draws]))
    out = {}
    for name in ("log_snr", "log_size", "log_shape_error"):
        def value(q):
            return (q["shape_error_excess"] + typical_shape_error(q["log_snr"], q["log_size"])
                    if name == "log_shape_error" else q[name])

        edges = np.quantile(value(y), np.concatenate([[0.002], np.linspace(0.03, 0.97, 15), [0.998]]))
        rows = {"x": []}
        for kind, (q, v) in catalogues.items():
            q = value(q)
            groups = [v[(q >= lo) & (q < hi)] for lo, hi in zip(edges[:-1], edges[1:])]
            rows[kind] = [float(g.mean()) for g in groups]
            if kind == "measured":
                rows["error"] = [float(g.std() / np.sqrt(len(g))) for g in groups]
                rows["x"] = [float(np.exp(np.median(q[(q >= lo) & (q < hi)]))) for lo, hi in zip(edges[:-1], edges[1:])]
        out[name] = rows
    return out


def figure(args) -> None:
    """Mean ``|e|^2 / 2`` against each measured quantity, and its ratio to the measurement."""
    import matplotlib.pyplot as plt

    values = RESULTS / f"{args.out.stem}.json"
    if args.model:
        values.write_text(json.dumps(shape_variance_curves(args), indent=1) + "\n")
    curves = json.loads(values.read_text())
    plt.style.use("docs/assets/narcissus.mplstyle")
    fig, axes = plt.subplots(2, 3, figsize=(10, 5), sharex="col", sharey="row", height_ratios=(2, 1), layout="constrained")
    labels = {"log_snr": "measured signal-to-noise", "log_size": "measured size [PSF units]", "log_shape_error": "measured shape error"}
    styles = {"true_only": ("C1", "--", "emulator, shape given true properties only"),
              "repaired": ("C0", "-", "emulator, shape given true and measured"), "drawn": ("C2", ":", "catalog drawn from the latter")}
    for (name, c), (top, low) in zip(curves.items(), axes.T):
        m, err = np.array(c["measured"]), np.array(c["error"])
        top.errorbar(c["x"], m, err, fmt="o", color="0.15", ms=4, label="ShapePipe", zorder=5)
        low.errorbar(c["x"], np.ones_like(m), err / m, fmt="o", color="0.15", ms=4, zorder=5)
        for kind, (color, line, label) in styles.items():
            top.plot(c["x"], c[kind], line, color=color, lw=2, label=label)
            low.plot(c["x"], np.array(c[kind]) / m, line, color=color, lw=2)
        top.set(xscale="log")
        low.set(xlabel=labels[name], ylim=(0.8, 1.2))
    axes[0, 0].set_ylabel(r"mean $|e|^2/2$")
    axes[1, 0].set_ylabel("ratio to ShapePipe")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside upper center", ncols=4, fontsize=8)
    fig.savefig(args.out)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=("fit", "check", "optimise", "figure"))
    p.add_argument("--data", type=Path, default=Path("/mnt/cail/scratch/track-a-weights"))
    p.add_argument("--model", type=Path)
    p.add_argument("--base", type=Path, help="fit: model whose detection and measurement layers are kept")
    p.add_argument("--split", choices=("val", "test"), default="val")
    p.add_argument("--weights", type=Path, nargs="*", default=[])
    p.add_argument("--like", type=Path, help="optimise: weight file that sets the family and its standardisation")
    p.add_argument("--rows", type=int, default=None)
    p.add_argument("--steps", type=int, default=15_000)
    p.add_argument("--components", type=int, default=16, help="fit: Gaussian components of the measurement layer")
    p.add_argument("--n-quad", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    {"fit": fit, "check": check, "optimise": optimise, "figure": figure}[args.command](args)


if __name__ == "__main__":
    main()
