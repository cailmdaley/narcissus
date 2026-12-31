"""Does the scatter of the lens maps, rather than their mean, move the lens bias?

    python validation/study_survey_sky_scatter.py spectra     power the particle maps hold beyond the fit model, against the power the fit's noise assumes
    python validation/study_survey_sky_scatter.py clean       then `data KIND SEED` for each sky: the data vectors of the next line
    python validation/study_survey_sky_scatter.py marginal    lens biases with the field integrated out, on many noise draws
    python validation/study_survey_sky_scatter.py damped      then `parts`: where the bias that is left comes from
    python validation/study_survey_sky_scatter.py turned      then `placed SEED` for each sky and `placements`: the same with the survey at 16 equivalent places
    python validation/study_survey_sky_scatter.py fill KIND SEED     a stored mock with the missing power added

With the field integrated out, `1 + b1` is read partly from the variance of the lens maps. A mock with less unresolved power than the
noise model assumes then looks like a smaller bias. `study_survey_sky_device.py build` comes first. Files are read from and written to `survey_sky.CACHE`.
"""

import json
import pickle
import sys
from types import SimpleNamespace

import survey_sky as sky
import survey_sky_device as device

import healpy as hp
import jax
import jax.numpy as jnp
import numpy as np
import scipy.linalg

OUT = sky.CACHE / "out"
MAPS = sky.Path("/mnt/calum/work/narcissus_survey_sky/out")  # particle maps of the earlier study, read only
SKIES = [("particle", s) for s in range(1, 9)] + [("particlefine", 3), ("particlefine", 4)]


def survey():
    with open(sky.CACHE / f"survey_{sky.N}_base.pkl", "rb") as f:
        return pickle.load(f)


def field(seed):
    return np.random.default_rng(1000 + seed).standard_normal((sky.N,) * 3)


def spectra(lmax=sky.LMAX_NOISE):
    """`(sky, l, 4, 4)` spectra of particle maps minus fit model of the same field, on the whole sky; lens rows times `1 + B1`."""
    kern = sky.Kernels()
    chi, d = sky.rays(None, (0.0, sky.CHI_MAX))
    growth = np.interp(chi, kern.chi, kern.d1)
    weights = np.concatenate([(1 + sky.B1) * kern.at(kern.n_lens, chi), kern.at(kern.w_kappa, chi)]) * d
    v = np.stack(hp.pix2vec(sky.NFINE, np.arange(12 * sky.NFINE**2)), -1)
    k = jnp.asarray(np.geomspace(np.pi / sky.BOX, 4 * np.pi * sky.MESH / sky.BOX, 1024))
    pk = sky.theory.linear_matter_power(kern.cosmo, k, 0.0)
    f = {s: np.asarray(sky.mesh_fields(jnp.asarray(field(s)), k, pk)).reshape(2, -1) for s in range(1, 9)}
    model = {s: 0.0 for s in f}
    for part in np.array_split(np.arange(len(chi)), 12):
        for p in (1, 2):
            op = sky.read_matrix(v, chi[part], (weights * growth**p)[:, part])
            for s in f:
                model[s] = model[s] + (op @ f[s][p - 1]).reshape(4, -1)
    window = hp.pixwin(sky.NFINE, lmax=lmax)
    out = []
    for kind, s in SKIES:
        maps = np.load(MAPS / f"maps_{kind}_s{s}.npz")["maps"]
        left = np.concatenate([(1 + sky.B1) * maps[0], maps[2]])
        # The particle maps are pixel averages and the model is read at pixel centres.
        alm = [hp.map2alm(x, lmax=lmax, iter=1) for x in left]
        alm = [hp.almxfl(a, 1 / window) - hp.map2alm(m, lmax=lmax, iter=1) for a, m in zip(alm, model[s])]
        out.append(np.array([[hp.alm2cl(a, b) for a in alm] for b in alm]).transpose(2, 0, 1))
        print(kind, s, flush=True)
    np.save(OUT / "left_over.npy", np.array(out))


def covariance_of(cl, pixels):
    """Data covariance of isotropic maps with spectra `(l, 4, 4)`; negative directions count with their sign."""
    synth, _ = sky.harmonic_tables(sky.CACHE / "tables.npz")
    n, l_of = len(pixels), sky.degree(sky.LMAX_NOISE)
    s0, s2 = synth[0, pixels], synth[1:, pixels].reshape(2 * n, -1)
    out = np.zeros((6 * n, 6 * n))
    value, u = np.linalg.eigh(0.5 * (cl + cl.transpose(0, 2, 1)))
    root = (u * np.sqrt(np.abs(value))[:, None, :])[l_of].astype(np.float32)
    sign = np.sign(value)[l_of].astype(np.float32)
    for q in range(4):
        a = np.concatenate([s0 * root[:, 0, q], s0 * root[:, 1, q], s2 * root[:, 2, q], s2 * root[:, 3, q]])
        out += (a * sign[:, q]) @ a.T
    return out


def posterior_mean(y, s, cov, n, half=(0.75, 0.55), points=11):
    """Means and errors `(2, draws)` of the lens biases for data `(6 n, draws)`, linear theory with the field integrated out, on a grid."""
    grid = [sky.B1 + np.linspace(-h, h, points) for h in half]
    log = np.empty((points, points, y.shape[1]))
    for i, a in enumerate(grid[0]):
        for j, b in enumerate(grid[1]):
            root = scipy.linalg.cholesky(device.data_covariance(s, n, (a, b)) + cov, lower=True, overwrite_a=True, check_finite=False)
            x = scipy.linalg.solve_triangular(root, y, lower=True, check_finite=False)
            log[i, j] = -0.5 * np.sum(x**2, 0) - np.log(np.diag(root)).sum() - 2 * ((a - 0.5) ** 2 + (b - 0.5) ** 2)
    p = np.exp(log - log.max((0, 1)))
    p /= p.sum((0, 1))
    m = [np.einsum("i,ijd->d", grid[0], p), np.einsum("j,ijd->d", grid[1], p)]
    v = [np.einsum("id,ijd->d", (grid[0][:, None] - m[0]) ** 2, p), np.einsum("jd,ijd->d", (grid[1][:, None] - m[1]) ** 2, p)]
    return np.array(m), np.sqrt(v)


def expected_shift(s, cov, change, n):
    """First-order shift of the biases, in units of their error, when the scatter of the data differs from the model's by `change`."""
    total = scipy.linalg.cho_factor(data_cov(s, n) + cov)
    h = 1e-3
    d = [(device.data_covariance(s, n, sky.B1 + e) - device.data_covariance(s, n, sky.B1 - e)) / (2 * h) for e in h * np.eye(2)]
    w = [scipy.linalg.cho_solve(total, x) for x in d]
    fisher = np.array([[0.5 * np.sum(a * b.T) for a in w] for b in w]) + 4 * np.eye(2)
    c = scipy.linalg.cho_solve(total, change)
    score = np.array([0.5 * np.sum(a * c.T) for a in w])
    inverse = np.linalg.inv(fisher)
    return inverse @ score / np.sqrt(np.diag(inverse)), np.sqrt(np.diag(inverse))


def data_cov(s, n):
    return device.data_covariance(s, n, (sky.B1, sky.B1))


def assumed_spectra():
    """Spectra the fit's noise holds, without the matter beyond the light cone (the mocks add that part exactly)."""
    return sky.unresolved_spectra(sky.Kernels(), include_far=False)


def expected():
    """A1: shift of the biases from the missing scatter alone."""
    v, s = survey(), np.load(sky.CACHE / f"signal_{sky.N}_base.npy").astype(float)
    assumed, left = assumed_spectra(), np.load(OUT / "left_over.npy")
    np.save(OUT / "assumed.npy", assumed)
    report = {}
    lens_only = np.zeros((4, 4))
    lens_only[:2, :2] = 1
    for name, use in (("modes to 0.1", slice(0, 8)), ("modes to 0.2", slice(8, 10)), ("no unresolved power at all", None)):
        cl = left[use].mean(0) if use is not None else 0 * assumed
        cl[:2] = assumed[:2]
        for what, mask in (("everything", 1.0), ("lens maps only", lens_only)):
            shift, sd = expected_shift(s, v.cov, covariance_of((cl - assumed) * mask, v.pixels), v.n)
            report[f"{name}, {what}"] = dict(shift=shift.tolist(), sd=sd.tolist())
            print(name, what, "shift", shift.round(3), "sd", sd.round(3), flush=True)
    for l in (4, 8, 16, 32, 48, 80):
        print("l", l, "left over / assumed, diagonal:", (np.diagonal(left[:8].mean(0)[l]) / np.diag(assumed[l])).round(2), "fine", (np.diagonal(left[8:].mean(0)[l]) / np.diag(assumed[l])).round(2))
    (OUT / "scatter_expected.json").write_text(json.dumps(report, indent=1))


def missing_root(kind):
    """Root of the spectra that the noise model assumes and the mocks of this kind lack, by harmonic: `(nlm, 4, 4)`."""
    left, assumed = np.load(OUT / "left_over.npy"), np.load(OUT / "assumed.npy")
    missing = assumed - left[slice(0, 8) if kind == "particle" else slice(8, 10)].mean(0)
    missing[:2] = 0
    value, u = np.linalg.eigh(0.5 * (missing + missing.transpose(0, 2, 1)))
    return (u * np.sqrt(np.clip(value, 0, None))[:, None, :])[sky.degree(sky.LMAX_NOISE)]


def damped():
    """Maps of the linear field times `k^2 / 2`: what matter that has moved loses of the linear field, per unit of squared displacement (Mpc^2)."""
    v, b1 = survey(), np.full(2, sky.B1)
    model = device.Model(v)
    del v
    c, r = np.fft.fftfreq(sky.N, 1 / sky.N) * 2 * np.pi / sky.BOX, np.fft.rfftfreq(sky.N, 1 / sky.N) * 2 * np.pi / sky.BOX
    k2 = c[:, None, None] ** 2 + c[None, :, None] ** 2 + r[None, None] ** 2
    maps_of = jax.jit(model.maps, static_argnums=2)
    np.save(OUT / "damped.npy", [np.asarray(model.mix(maps_of(model.arrays, jnp.asarray(np.fft.irfftn(0.5 * k2 * np.fft.rfftn(field(q)), s=(sky.N,) * 3, axes=(0, 1, 2)), jnp.float32), 1), b1), float) for q in range(1, 9)])


def scoring(light, cov):
    """First-order shift of the biases from a pair of data vectors, `both(a, b)`, and that from the unresolved power the fit's noise assumes."""
    n, s = light.n, np.load(sky.CACHE / f"signal_{sky.N}_base.npy").astype(float)
    total, h = scipy.linalg.cho_factor(data_cov(s, n) + cov), 1e-3
    w = [scipy.linalg.cho_solve(total, (device.data_covariance(s, n, sky.B1 + e) - device.data_covariance(s, n, sky.B1 - e)) / (2 * h)) for e in h * np.eye(2)]
    inverse = np.linalg.inv(np.array([[0.5 * np.sum(a * b.T) for a in w] for b in w]) + 4 * np.eye(2))
    q = [0.5 * scipy.linalg.cho_solve(total, x.T).T for x in w]  # score of a change C of the data's second moment: sum(q * C)
    unit = lambda score: inverse @ score / np.sqrt(np.diag(inverse))
    both = lambda a, b: unit(np.array([a @ x @ b + b @ x @ a for x in q]))
    return both, unit(np.array([np.sum(x * covariance_of(np.load(OUT / "assumed.npy"), light.pixels)) for x in q]))


def parts():
    """A6: first-order shift of the biases from what the particles do beyond second order, without noise, and how much of it damping explains."""
    keep = pickle.loads((OUT / "clean.pkl").read_bytes())
    light, n, cov, g = keep["light"], keep["light"].n, keep["cov"], np.load(OUT / "damped.npy")
    k = np.geomspace(1e-4, 0.1 * sky.H, 2000)
    v = survey()
    pk = np.exp(np.interp(np.log(k), np.log(v.k), np.log(v.pk)))
    del v
    s2 = np.trapezoid(pk, k) / (6 * np.pi**2)
    growth = [np.interp(z, light.kern.z, light.kern.d1) for z in (0.22, 0.38)]
    print("linear theory: squared displacement along an axis", round(s2, 1), "Mpc^2; in the lens bins", [round(s2 * d**2, 1) for d in growth])
    both, assumed = scoring(light, cov)
    exact = SimpleNamespace(pixels=light.pixels, n=n, kern=light.kern, noise=np.full(6 * n, 1e-20))
    blocks = dict(lens1=slice(0, n), lens2=slice(n, 2 * n), shear=slice(2 * n, 6 * n))
    rows = []
    for seed in range(1, 9):
        first, second = keep["maps"][seed]
        d = sky.observe(exact, np.load(MAPS / f"maps_particle_s{seed}.npz")["maps"], np.full(2, sky.B1), 1) - second
        row = dict(cross=both(first, d), square=both(d, d) / 2 - assumed)
        for name, b in blocks.items():
            part = np.zeros(6 * n)
            part[b] = d[b]
            row[f"cross from {name}"] = both(first, part)
            c = scipy.linalg.cho_factor(cov[b, b])
            x = scipy.linalg.cho_solve(c, g[seed - 1][b])
            row[f"s2 from {name}"] = -(x @ d[b]) / (x @ g[seed - 1][b])
        rows.append(row)
        print(seed, {a: np.round(b, 2).tolist() for a, b in row.items()}, flush=True)
    fit = {b: np.mean([r[f"s2 from {b}"] for r in rows]) for b in blocks}  # one number per block for all skies
    for seed, row in enumerate(rows, 1):
        first, gone = keep["maps"][seed][0], np.concatenate([-fit[name] * g[seed - 1][b] for name, b in blocks.items()])
        row["cross from damping, fitted"] = both(first, gone)
        row["cross from damping, linear theory"] = both(first, np.concatenate([-s2 * a**2 * g[seed - 1][b] for a, b in zip((*growth, growth[0]), blocks.values())]))
    out = {}
    for name in rows[0]:
        x = np.array([r[name] for r in rows])
        out[name] = dict(mean=x.mean(0).tolist(), error=(x.std(0, ddof=1) / np.sqrt(len(x))).tolist())
        print(f"{name:36s}", x.mean(0).round(3), "+-", (x.std(0, ddof=1) / np.sqrt(len(x))).round(3))
    (OUT / "parts.json").write_text(json.dumps(out, indent=1))


def turns():
    """The 16 symmetries that the cube and the pixels share: axis swap, flips."""
    return [(swap, flip) for swap in (0, 1) for flip in np.ndindex(2, 2, 2)]


def turned():
    """The model's own maps on the survey for each sky seen from 16 equivalent directions: `(8, 16, 2 orders, 6 n)`."""
    v, b1 = survey(), np.full(2, sky.B1)
    model = device.Model(v)
    del v
    maps_of, out = jax.jit(model.maps, static_argnums=2), []
    for q in range(1, 9):
        for swap, flip in turns():
            z = field(q)
            for axis in np.flatnonzero(flip):
                z = np.roll(np.flip(z, axis), 1, axis)  # site i to N - i: the observer sits on site N / 2
            z = jnp.asarray(z.transpose(1, 0, 2) if swap else z, jnp.float32)
            out.append([np.asarray(model.mix(maps_of(model.arrays, z, order), b1), float) for order in (1, 2)])
    np.save(OUT / "turned.npy", np.array(out).reshape(8, 16, 2, -1))


def placed(seed):
    """Particle data without noise for the 16 directions of one sky."""
    light, maps, v = pickle.loads((OUT / "clean.pkl").read_bytes())["light"], np.load(MAPS / f"maps_particle_s{seed}.npz")["maps"], np.stack(hp.pix2vec(sky.NFINE, np.arange(12 * sky.NFINE**2)))
    exact, out = SimpleNamespace(pixels=light.pixels, n=light.n, kern=light.kern, noise=np.full(6 * light.n, 1e-20)), []
    for swap, flip in turns():
        # The turned map at n is the old one at the direction that the turn takes to n.
        old = (v[[1, 0, 2]] if swap else v) * np.where(flip, -1, 1)[:, None]
        out.append(sky.observe(exact, maps[..., hp.vec2pix(sky.NFINE, *old)], np.full(2, sky.B1), 1))
    np.save(OUT / f"placed_{seed}.npy", np.array(out))


def placements():
    """A7: is the quiet left-over part a matter of chance, or of where the survey sits in the box?"""
    keep = pickle.loads((OUT / "clean.pkl").read_bytes())
    light, n = keep["light"], keep["light"].n
    both, assumed = scoring(light, keep["cov"])
    model, data = np.load(OUT / "turned.npy"), np.array([np.load(OUT / f"placed_{q}.npy") for q in range(1, 9)])
    print("unturned maps equal those of `clean`:", max(np.abs(model[q - 1, 0, o] - keep["maps"][q][o]).max() for q in range(1, 9) for o in (0, 1)))
    left = data - model[:, :, 1]
    print("rms of the left-over part over the data, by turn:", (left.std((0, 2)) / data.std((0, 2))).round(3))
    cl = np.load(OUT / "left_over.npy")[:8].mean(0)
    cl[:2] = np.load(OUT / "assumed.npy")[:2]
    seen, mean = np.diag(covariance_of(cl, light.pixels)), (left**2).mean((0, 1))
    for name, b in (("lens 1", slice(0, n)), ("lens 2", slice(n, 2 * n)), ("shear 1", slice(2 * n, 4 * n)), ("shear 2", slice(4 * n, 6 * n))):
        print(name, "variance here / that of the whole-sky spectra", round(mean[b].sum() / seen[b].sum(), 3))
    out = {}
    for name, f in (("cross", lambda q, t: both(model[q, t, 0], left[q, t])), ("square", lambda q, t: both(left[q, t], left[q, t]) / 2 - assumed)):
        x = np.array([[f(q, t) for t in range(16)] for q in range(8)])
        m = x.mean(1)
        out[name] = m
        print(f"{name:8s}", m.mean(0).round(3), "+-", (m.std(0, ddof=1) / np.sqrt(8)).round(3), "| unturned", x[:, 0].mean(0).round(3))
    m = out["cross"] + out["square"]
    print(f"{'sum':8s}", m.mean(0).round(3), "+-", (m.std(0, ddof=1) / np.sqrt(8)).round(3))
    np.savez(OUT / "placements.npz", **out)


def fill(kind, seed):
    """A5: the mock of the earlier study with a Gaussian sky of the missing power added; everything else in it is unchanged."""
    pixels, (synth, _) = sky.unions_pixels()[0], sky.harmonic_tables(sky.CACHE / "tables.npz")
    a = np.einsum("lmq,ql->ml", missing_root(kind), np.random.default_rng(70000 + int(seed)).standard_normal((4, synth.shape[-1])))
    s0, s2 = synth[0, pixels], synth[1:, pixels].reshape(2 * len(pixels), -1)
    old = np.load(MAPS / f"mock_{kind}_s{seed}.npz")
    np.savez(OUT / f"mock_{kind}filled_s{seed}.npz", z=old["z"], b1=old["b1"], y=old["y"] + np.concatenate([s0 @ a[0], s0 @ a[1], s2 @ a[2], s2 @ a[3]]))


def clean():
    """What the data vectors of `marginal` need: the model's own maps of the eight fields, to first and second order."""
    v, b1 = survey(), np.full(2, sky.B1)
    keep = dict(light=SimpleNamespace(pixels=v.pixels, n=v.n, kern=v.kern, noise=v.noise), cov=v.cov)
    model = device.Model(v)
    del v
    maps_of = jax.jit(model.maps, static_argnums=2)
    keep["maps"] = {q: [np.asarray(model.mix(maps_of(model.arrays, jnp.asarray(field(q), jnp.float32), order), b1), float) for order in (1, 2)] for q in range(1, 9)}
    (OUT / "clean.pkl").write_bytes(pickle.dumps(keep))


def data(kind, seed, draws="20"):
    """Data vectors of one sky for `marginal`, `(draws, 3, 6 n)`: particles, particles with the missing power, twins. One process per sky keeps the memory flat."""
    seed, b1 = int(seed), np.full(2, sky.B1)
    keep = pickle.loads((OUT / "clean.pkl").read_bytes())
    light, n, (first, both) = keep["light"], keep["light"].n, keep["maps"][seed]
    root = np.linalg.cholesky(keep["cov"])
    synth, _ = sky.harmonic_tables(sky.CACHE / "tables.npz")
    s0, s2 = synth[0, light.pixels], synth[1:, light.pixels].reshape(2 * n, -1)
    del synth, _
    maps, r, rng, out = np.load(MAPS / f"maps_{kind}_s{seed}.npz")["maps"], missing_root(kind), np.random.default_rng(seed), []
    for i in range(int(draws)):
        y = sky.observe(light, maps, b1, 50000 + 100 * seed + i, far_seed=60000 + 100 * seed + i) - (both - first)
        a = np.einsum("lmq,ql->ml", r, rng.standard_normal((4, len(r))))
        out.append([y, y + np.concatenate([s0 @ a[0], s0 @ a[1], s2 @ a[2], s2 @ a[3]]), first + root @ rng.standard_normal(6 * n)])
    np.save(OUT / f"data_{kind}_s{seed}.npy", np.array(out))


def marginal():
    """A2 to A4: pulls of the biases for twins, particle skies, and particle skies with the missing power added."""
    keep = pickle.loads((OUT / "clean.pkl").read_bytes())
    n, cov, data, tags = keep["light"].n, keep["cov"], [], []
    for kind, seed in SKIES:
        y = np.load(OUT / f"data_{kind}_s{seed}.npy")
        data += list(y.reshape(-1, 6 * n))
        tags += [(kind, seed, t) for t in ("particle", "filled", "twin")] * len(y)
    mean, sd = posterior_mean(np.array(data).T, np.load(sky.CACHE / f"signal_{sky.N}_base.npy").astype(float), cov, n)
    pull = ((mean - sky.B1) / sd).T
    np.savez(OUT / "marginal.npz", pull=pull, mean=mean, sd=sd, tags=np.array(tags, dtype=str))
    for kind in ("particle", "particlefine"):
        by = {t: np.array([pull[[g == (kind, q, t) for g in tags]].mean(0) for k, q in SKIES if k == kind]) for t in ("particle", "filled", "twin")}
        line = lambda x: f"{x.mean(0).round(3)} +- {(x.std(0, ddof=1) / np.sqrt(len(x))).round(3)}"
        print(kind, "| particle", line(by["particle"]), "| filled", line(by["filled"]), "| twin", line(by["twin"]))
        print("   particle - twin", line(by["particle"] - by["twin"]), "| filled - twin", line(by["filled"] - by["twin"]))


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    {f.__name__: f for f in (spectra, expected, clean, data, marginal, damped, parts, turned, placed, placements, fill)}[sys.argv[1]](*sys.argv[2:])
