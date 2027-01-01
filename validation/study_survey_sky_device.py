"""Recover the initial field on any grid, on a CPU or a GPU, from lens counts and shear on part of the sky.

    python validation/study_survey_sky_device.py build  --tag base [--model '{"velocity": true}']
    python validation/study_survey_sky_device.py mock   --tag base --kind twin --seed 1
    python validation/study_survey_sky_device.py sample --tag base --kind twin --seed 1
    python validation/study_survey_sky_device.py report --tag base --kind twin --seed 1
    python validation/study_survey_sky_device.py time   [after `survey`, the first half of `build`]

The grid comes from `SURVEY_GRID` (cells a side) and `SURVEY_NSIDE`, the folder from `SURVEY_FOLDER`. `sample` is the Hamiltonian
sampler of `study_survey_sky_recovery.py` with the mass matrix of `survey_sky_device.py`; it writes its state every `--save` draws and
continues from there when started again.
"""

import argparse
from functools import partial
import json
import os
import pickle
import resource
import time
import zlib

import study_survey_sky_recovery as run
import survey_sky as sky
import survey_sky_device as device

import jax
import jax.numpy as jnp
import numpy as np

HOME = sky.CACHE
N = sky.N
K_EDGES = np.concatenate([run.K_EDGES, np.arange(run.K_EDGES[-1], 0.0335 * N / 32 - 1e-6, 0.0067)[1:], [0.0335 * N / 32] if N > 32 else []])


def files(tag):
    return HOME / f"survey_{N}_{tag}.pkl", HOME / f"signal_{N}_{tag}.npy", HOME / f"targets_{N}.pkl"


def load(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def dump(path, thing):
    with open(path, "wb") as f:
        pickle.dump(thing, f, protocol=5)


def make_survey(a):
    t, name = time.time(), files(a.tag)[0]
    if not name.exists():
        pixels, cover, _ = sky.unions_pixels(a.footprint)
        dump(name, sky.Survey(pixels, sky.harmonic_tables(HOME / "tables.npz"), frac=cover, **a.model))
        print(f"survey {time.time() - t:.0f}s", flush=True)


def build(a):
    make_survey(a)
    t = time.time()
    name, signal, targets = files(a.tag)
    survey = load(name)
    if not targets.exists():
        dump(targets, run.target_matrix(survey))
    if not signal.exists():
        np.save(signal, device.Model(survey).signal_covariance(a.batch))
    print(f"signal covariance {time.time() - t:.0f}s", flush=True)


def mock_file(kind, seed):
    return HOME / "out" / f"mock_{kind}_s{seed}.npz"


def mock(a):
    run.mock(HOME / "out", a.seed, a.kind, load(files(a.tag)[0]))


def low_modes(z):
    f = jnp.fft.rfftn(z)
    low = f[:3, :3, :3].ravel()[1:] / z.size**0.5
    return f, jnp.concatenate([low.real, low.imag])


def band_weights():
    kf = 2 * np.pi / (sky.BOX * sky.H)
    c, r = np.fft.fftfreq(N, 1 / N) * kf, np.fft.rfftfreq(N, 1 / N) * kf
    k = np.sqrt(c[:, None, None] ** 2 + c[None, :, None] ** 2 + r[None, None] ** 2)
    two = np.where(np.arange(len(r)) % (N // 2) == 0, 1.0, 2.0) * np.ones_like(k)
    w = np.stack([two * ((k >= lo) & (k < hi)) for lo, hi in zip(K_EDGES[:-1], K_EDGES[1:])])
    return (w / w.sum((1, 2, 3), keepdims=True)).astype(np.float32)


def quantities(p, few, z, u, ll):
    """What is recorded of one draw, and the maps whose recovery is scored."""
    f, modes = low_modes(z)
    row, col, val = p["target"]
    linear = sky.mesh_fields(z, p["model"]["k"], p["model"]["pk"], order=1)[0].ravel()
    maps = jax.ops.segment_sum(val * linear[col], row, p["n_target"], indices_are_sorted=True)
    power = jnp.abs(f) ** 2 / z.size
    return maps, dict(b1=0.5 + 0.5 * u, ll=ll, cells=z.ravel()[:: N**3 // 20 + 1], bands=jnp.einsum("bijk,ijk->b", p["bands"], power), modes=modes, target=maps[few])


def sample(a):
    t0 = time.time()
    survey, s = load(files(a.tag)[0]), np.load(files(a.tag)[1]).astype(float)
    data, name = np.load(mock_file(a.kind, a.seed)), HOME / "out" / f"run_{a.kind}{a.label}_{N}_s{a.seed}.npz"
    survey.lens_ops_t = survey.kappa_ops_t = survey.vel_ops_t = None  # the model makes its own
    model, cov, pixels = device.Model(survey), survey.cov, survey.pixels
    del survey  # the model holds its own copy of the operators
    post = device.Posterior(model, s, cov, data["y"])
    op, _ = load(files(a.tag)[2])
    few = np.concatenate([pixels[:: max(1, len(pixels) // 100)], np.arange(sky.NPIX, op.shape[0], 3)])
    p = post.arrays | dict(target=tuple(jnp.asarray(x, d) for x, d in zip(device._coo(op), (jnp.int32, jnp.int32, jnp.float32))), bands=jnp.asarray(band_weights()))
    n_target = op.shape[0]
    del s, cov, op
    print(f"[{time.time() - t0:5.0f}s] {jax.devices()[0].device_kind}, largest curvature {post.curvature[-1]:.0f}, {np.sum(post.curvature > 1)} above 1, linear b1 {post.b1.round(3)}", flush=True)

    half = lambda x: 0.5 * sum(jnp.sum(jnp.square(q.astype(jnp.float64))) for q in x)
    each = lambda f: lambda p, *x: jax.lax.map(lambda c: f(p, *c), x, batch_size=a.batch_chains)

    @jax.jit
    def start(p, x):
        return each(post.rest)(p, x)

    @partial(jax.jit, static_argnums=())
    def trajectory(p, x, g, q, eps, n_leap):
        def one(p, x, g, q):
            c, s = jnp.cos(eps), jnp.sin(eps)
            def step(_, now):
                x, q, _, g, _, _ = now
                q = jax.tree.map(lambda q, g: q + 0.5 * eps * g, q, g)
                x, q = jax.tree.map(lambda x, q: c * x + s * q, x, q), jax.tree.map(lambda x, q: c * q - s * x, x, q)
                val, g, place, ll = post.rest(p, x)
                return x, jax.tree.map(lambda q, g: q + 0.5 * eps * g, q, g), val, g, place, ll
            blank = jax.tree.map(lambda s: jnp.zeros(s.shape, s.dtype), jax.eval_shape(post.rest, p, x))
            x1, q1, *rest = jax.lax.fori_loop(0, n_leap, step, (x, q, blank[0], g, blank[2], blank[3]))
            return x1, *rest, half(x1) + half(q1) - half(x) - half(q)
        return each(one)(p, x, g, q)

    @jax.jit
    def choose(yes, new, old):
        return jax.tree.map(lambda a, b: jnp.where(yes.reshape((-1,) + (1,) * (a.ndim - 1)), a, b), new, old)

    record = jax.jit(lambda p, place, ll: each(lambda p, z, u, l: quantities(p | dict(n_target=n_target), few, z, u, l))(p, *place, ll))
    add = jax.jit(lambda s, new: jax.tree.map(lambda a, b: a + b, s, new))
    single = jnp.float32

    def normal(key):
        k1, k2 = key
        return jax.random.normal(k1, (a.chains, N, N, N), single), jax.random.normal(k2, (a.chains, 2), single)

    key = jax.random.fold_in(jax.random.key(1000 * a.seed + 7), zlib.crc32(f"{a.kind}{a.label}".encode()))  # fits with different labels must not share random numbers
    first, log_eps, avg, n_grad, spent, trace, sums, kept = 0, np.log(0.4), np.log(0.4), 0, 0.0, {}, None, 0
    x = jax.tree.map(lambda v: 1.5 * v, normal(jax.random.split(jax.random.fold_in(key, 10**6))))  # wider than the posterior
    if name.exists():
        old = np.load(name)
        first, log_eps, avg, n_grad, spent, kept = int(old["done"]), float(old["log_eps"]), float(old["avg"]), int(old["gradients"]), float(old["seconds"]), int(old["kept"])
        x = jnp.asarray(old["state_z"]), jnp.asarray(old["state_u"])
        if kept:
            trace = {k[6:]: [old[k]] for k in old.files if k.startswith("trace_")}
            sums = [jnp.asarray(old[k] * kept, jnp.float32) for k in ("z", "z2", "t", "t2")]
        print(f"continues at draw {first}", flush=True)
    val, g, place, ll = start(p, x)

    def save(done):
        out = dict(done=done, kept=kept, log_eps=log_eps, avg=avg, eps=np.exp(log_eps), gradients=n_grad, seconds=spent + time.time() - t0, state_z=np.asarray(x[0]), state_u=np.asarray(x[1]),
                   few=few, curvature=post.curvature.astype(np.float32), b_start=post.b1)
        if kept:
            out |= {f"trace_{k}": np.concatenate([np.asarray(b, np.float32) for b in v]) for k, v in trace.items()}
            out |= {k: np.asarray(v) / kept for k, v in zip(("z", "z2", "t", "t2"), sums)}
        half_way = name.with_suffix(".part.npz")
        np.savez(half_way, **out)
        os.replace(half_way, name)

    for i in range(first, a.warm + a.draws):
        eps = float(np.exp(log_eps))
        *momenta, length, decide = jax.random.split(jax.random.fold_in(key, i), 4)
        n_leap = max(1, int(round(1.5 * float(jax.random.uniform(length, minval=0.6, maxval=1.4)) / eps)))
        x1, val1, g1, place1, ll1, dk = trajectory(p, x, g, normal(momenta), jnp.asarray(eps, single), n_leap)
        n_grad += n_leap
        dh = np.asarray(val1 - val - dk)
        prob = np.where(np.isfinite(dh), np.exp(np.minimum(dh, 0.0)), 0.0)
        yes = jnp.asarray(np.asarray(jax.random.uniform(decide, (a.chains,))) < prob)
        x, val, g, place, ll = choose(yes, (x1, val1, g1, place1, ll1), (x, val, g, place, ll))
        if i < a.warm:
            log_eps = min(log_eps + (prob.mean() - 0.8) / (1 + i) ** 0.6, np.log(1.2))
            w = (i + 1) ** -0.75
            avg = w * log_eps + (1 - w) * avg
            if i == a.warm - 1:
                log_eps = avg
        else:
            maps, q = record(p, place, ll)
            for k, v in (q | dict(prob=prob)).items():
                trace.setdefault(k, []).append(np.asarray(v, np.float32)[None])
            new = [place[0], place[0] ** 2, maps, maps**2]
            sums, kept = new if sums is None else add(sums, new), kept + 1
        if i % 25 == 0 or i == a.warm - 1:
            print(f"[{time.time() - t0:5.0f}s] {i}: accept {prob.mean():.2f} eps {eps:.3f} steps {n_leap} b1 {np.asarray(0.5 + 0.5 * place[1]).round(3).tolist()} ll {np.asarray(ll).round(0)} gradients {n_grad}", flush=True)
        late = (time.time() - t0) / 60 > a.minutes
        if (i + 1) % a.save == 0 or late or i + 1 == a.warm + a.draws:
            save(i + 1)
            if late:
                print("out of time; start again to continue", flush=True)
                break


def prior_variance(draws=200):
    """Prior variance of each scored map, averaged over its pixels: far convergence, then the 15 shells."""
    op, _ = load(files("base")[2])
    kern = sky.Kernels()
    k = jnp.asarray(np.geomspace(np.pi / sky.BOX, 4 * np.pi * sky.MESH / sky.BOX, 1024), jnp.float32)
    pk = jnp.asarray(sky.theory.linear_matter_power(kern.cosmo, k, 0.0), jnp.float32)
    f = jax.jit(lambda z: sky.mesh_fields(z, k, pk, order=1)[0].ravel())
    rng = np.random.default_rng(5)
    return np.mean([(op @ np.asarray(f(jnp.asarray(rng.standard_normal((N,) * 3), jnp.float32)))) ** 2 for _ in range(draws)], 0)


def report(a):
    """The rule of the earlier study, unchanged: R-hat below 1.05 for all that is recorded, 400 effective draws of the likelihood and of each bias."""
    import report_survey_sky_recovery as score
    import study_survey_sky_gaussian as gaussian

    c, m = np.load(HOME / "out" / f"run_{a.kind}{a.label}_{N}_s{a.seed}.npz"), np.load(mock_file(a.kind, a.seed))
    kept = int(c["kept"])
    if kept < 2:
        print("FAILS: no draws after the warm-up yet; start the sampler again", flush=True)
        return
    out = dict(draws=kept, step=float(c["eps"]), accept=float(c["trace_prob"].mean()), gradients=int(c["gradients"]), seconds=float(c["seconds"]))
    passed = True
    for k in ("ll", "b1", "cells", "bands", "modes", "target"):
        x = c[f"trace_{k}"].astype(float).reshape(kept, a.chains, -1).transpose(1, 0, 2)
        r, e = score.rhat(x), score.ess(x if x.shape[-1] < 400 else x[..., ::7])
        out[k] = dict(count=x.shape[-1], rhat_max=float(r.max()), ess_min=float(e.min()))
        passed &= bool(r.max() < 1.05) and (k not in ("ll", "b1") or bool(e.min() >= 400))
    out["passes"] = passed
    mean = c["t"].mean(0)
    sd = np.sqrt(np.maximum(c["t2"].mean(0) - mean**2, 1e-30))
    survey, (op, _) = load(files(a.tag)[0]), load(files(a.tag)[2])
    truth = op @ np.asarray(sky.mesh_fields(jnp.asarray(m["z"]), survey.k, survey.pk, order=1))[0].ravel()
    prior, (d, _) = prior_variance(), gaussian.edge_distance(survey.pixels)
    pull = (truth - mean) / sd
    out["zones"] = {}
    for zone, lo, hi in gaussian.ZONES:
        q = np.flatnonzero((d > lo) & (d <= hi))
        out["zones"][zone] = dict(r=float(np.corrcoef(mean[q], truth[q])[0, 1]), r_expected=float(np.sqrt(max(0, 1 - np.sum(sd[q] ** 2) / prior[q].sum()))), pull_rms=float(np.sqrt(np.mean(pull[q] ** 2))))
    b = c["trace_b1"].astype(float).reshape(-1, 2)
    out |= dict(b1_mean=b.mean(0).tolist(), b1_sd=b.std(0, ddof=1).tolist(), b1_off=((b.mean(0) - m["b1"]) / b.std(0, ddof=1)).tolist(), ll_mean=float(c["trace_ll"].mean()))
    (HOME / "out" / f"report_{a.kind}{a.label}_{N}_s{a.seed}.json").write_text(json.dumps(out, indent=1))
    print("PASSES" if passed else "FAILS", json.dumps(out), flush=True)


def timing(a):
    """Seconds and memory of the parts of the model on this grid: twenty evaluations after the first."""
    model = device.Model(load(files(a.tag)[0]))
    b1, key = jnp.full(2, sky.B1, jnp.float32), jax.random.key(0)
    z, y = jax.random.normal(key, (N,) * 3, jnp.float32), jax.random.normal(key, (model.size,), jnp.float32)
    def gradient(m, z):
        maps, back = model.maps_and_back(m, z)
        return back(maps)
    out = dict(grid=N, nside=sky.NSIDE, device=jax.devices()[0].device_kind, data=6 * model.n, stored_mb=round(sum(x.nbytes for x in jax.tree.leaves(model.arrays)) / 1e6))
    for name, f, x in (("gradient", gradient, z), ("linear", partial(model.maps, order=1), z), ("transpose", model.transpose, y)):
        g = jax.jit(f)
        work = g.lower(model.arrays, x).compile().memory_analysis()
        jax.block_until_ready(g(model.arrays, x))
        t, cpu = time.time(), time.process_time()
        for _ in range(a.repeat):
            jax.block_until_ready(g(model.arrays, x))
        out[name] = dict(ms=round((time.time() - t) / a.repeat * 1e3, 2), processor_ms=round((time.process_time() - cpu) / a.repeat * 1e3, 2), work_mb=round(work.temp_size_in_bytes / 1e6))
    out["peak_host_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024
    stats = jax.devices()[0].memory_stats() or {}
    out["peak_device_mb"] = stats.get("peak_bytes_in_use", 0) // 10**6
    print(json.dumps(out), flush=True)
    with open(HOME / "timing.jsonl", "a") as f:
        f.write(json.dumps(out) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("what", choices=("survey", "build", "mock", "sample", "report", "time"))
    p.add_argument("--tag", default="base")
    p.add_argument("--label", default="")
    p.add_argument("--model", type=json.loads, default={}, help="keyword arguments of `survey_sky.Survey`, as JSON")
    p.add_argument("--footprint", default="/mnt/calum/work/unions_3x2pt_paper/data/footprints_nside128.npz")
    p.add_argument("--kind", default="twin")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--chains", type=int, default=4)
    p.add_argument("--batch", type=int, default=8, help="rows of the signal covariance made at once")
    p.add_argument("--batch-chains", type=int, default=1, help="chains advanced at once")
    p.add_argument("--warm", type=int, default=100)
    p.add_argument("--draws", type=int, default=600)
    p.add_argument("--save", type=int, default=50)
    p.add_argument("--minutes", type=float, default=1e9)
    p.add_argument("--repeat", type=int, default=20)
    a = p.parse_args()
    (HOME / "out").mkdir(parents=True, exist_ok=True)
    dict(survey=make_survey, build=build, mock=mock, sample=sample, report=report, time=timing)[a.what](a)
