"""A particle-free forward model of lens counts and shear on part of the sky, and mocks that do not share its assumptions.

The fit model takes the initial white noise on an `(N, N, N)` lattice, forms the matter density to second
order on a mesh, and integrates it along rays from the observer to `CHI_MAX`. Second-order Eulerian
theory is the expansion of the 2LPT density of `nbody.lpt`, without its particles: the maps carry no
lattice pattern and one gradient costs a fraction of a second.

What the lattice cannot hold (wavenumbers beyond its Nyquist frequency, matter beyond `CHI_MAX`) enters as
Gaussian noise with its theoretical covariance, between pixels and between lenses and shear.

`particle_mock` makes the same observables from displaced particles that carry finer modes than the fit.
"""

import os
from pathlib import Path

import study_initial_density_recovery as study  # enables x64

import healpy as hp
import jax
import jax.numpy as jnp
import numpy as np
import scipy.fft
import scipy.linalg
import scipy.sparse
from scipy.special import spherical_jn

from narcissus.cosmology import theory
from narcissus.fields import lensing, nbody, sht

H = study.H
# Every resolution below follows the grid, so that a finer grid is the same model with smaller cells and pixels.
N = int(os.environ.get("SURVEY_GRID", 32))
MESH2, MESH = 2 * N, 3 * N  # second-order products, mesh read by the rays
BOX, CHI_MAX = study.BOX, 1500.0 / H  # Mpc
NSIDE = int(os.environ.get("SURVEY_NSIDE", N // 2))  # data pixels
NRAY, NFINE = 2 * NSIDE, 4 * NSIDE  # rays of the convergence, pixels that define the pixel average
LMAX, LMAX_NOISE = 3 * NSIDE, 6 * NSIDE  # resolved convergence that makes shear; unresolved modes in the noise
NPIX = 12 * NSIDE**2
B1 = 0.5
CACHE = Path(os.environ.get("SURVEY_FOLDER", "/mnt/calum/work/narcissus_survey_sky"))
F_NL2 = -3.0 / 7.0  # D2 / D1^2
ARCMIN2 = 148510660.5
COUNTS = study.NGAL_LENS * ARCMIN2 / NPIX
SHAPE = study.SIGMA_E / np.sqrt(study.NGAL_SOURCE * ARCMIN2 / NPIX)
STEP = 400.0 / N / H  # Mpc, along the ray
K_NYQ = np.pi * N / BOX
SHELL_EDGES = np.linspace(0.0, 1500.0, 16) / H


def cosmology():
    return theory.Cosmology(omega_m=0.315, sigma_8=0.811, A_s=None, **study.COSMO_FIXED)


class Kernels:
    """Radial weights per Mpc of the two lens and two source bins, at any distance."""

    def __init__(self, photoz=0.0, a_ia=0.0):
        self.cosmo = cosmology()
        bg = nbody.background(self.cosmo)
        a = np.exp(np.asarray(bg.ln_a))[::-1]
        self.chi, self.z, self.d1 = np.asarray(bg.chi)[::-1].copy(), 1.0 / a - 1.0, np.asarray(bg.d1)[::-1].copy()
        order = np.argsort(self.chi)
        self.chi, self.z, self.d1 = self.chi[order], self.z[order], self.d1[order]
        self.f = np.gradient(np.log(self.d1), -np.log1p(self.z))
        keep = self.z < 3.0
        self.chi, self.z, self.d1, self.f = (x[keep] for x in (self.chi, self.z, self.d1, self.f))
        dzdchi = np.gradient(self.z, self.chi)
        def per_chi(centre, width):
            p = np.exp(-0.5 * ((self.z - centre) / width) ** 2) * (self.z > 0.01) * (self.z < 1.6) * dzdchi
            return p / np.trapezoid(p, self.chi)
        # A redshift error of `photoz (1 + z)` widens the lens bins it was used to select.
        self.n_lens = np.stack([per_chi(c, np.hypot(0.04, photoz * (1 + c))) for c in (0.22, 0.38)])
        inside = self.chi <= CHI_MAX  # the light cone ends there, for lenses as for the shells of the library
        self.n_lens = self.n_lens * inside
        self.n_lens /= np.trapezoid(self.n_lens, self.chi, axis=1)[:, None]
        self.n_src = np.stack([per_chi(0.5, 0.08), per_chi(0.9, 0.15)])
        pre = 1.5 * self.cosmo.omega_m * (100.0 * H / theory.C_KMS) ** 2
        w = []
        for n in self.n_src:
            tail = lambda y: np.concatenate([np.cumsum((0.5 * (y[1:] + y[:-1]) * np.diff(self.chi))[::-1])[::-1], [0.0]])
            w.append(pre * self.chi * (1 + self.z) * (tail(n) - self.chi * tail(n / np.maximum(self.chi, 1e-3))))
        self.w_kappa = np.stack(w)
        # Linear alignment as an E-mode convergence: -A C1 rho_crit Omega_m / D times the density at the source.
        self.w_ia = -a_ia * 0.0134 * self.cosmo.omega_m / self.d1 * self.n_src
        self.w_kappa = self.w_kappa + self.w_ia

    def at(self, table, chi):
        return np.stack([np.interp(chi, self.chi, t) for t in np.atleast_2d(table)])


def _pad(fk, m, compensate=False):
    """Fourier coefficients of a mesh field resized to an `(m, m, m)` mesh; Nyquist planes dropped."""
    n = fk.shape[0]
    h = min(n, m) // 2
    out = jnp.zeros((m, m, m // 2 + 1), fk.dtype)
    for i, a in ((slice(0, h), slice(0, h)), (slice(n - h + 1, n), slice(m - h + 1, m))):
        for j, b in ((slice(0, h), slice(0, h)), (slice(n - h + 1, n), slice(m - h + 1, m))):
            out = out.at[a, b, :h].set(fk[i, j, :h])
    out = out * (m / n) ** 3
    if compensate:  # the rays read the mesh by trilinear interpolation
        s = np.sinc(np.fft.fftfreq(m)) ** 2
        r = np.sinc(np.fft.rfftfreq(m)) ** 2
        out = out / (s[:, None, None] * s[None, :, None] * r[None, None, :]).astype(out.real.dtype)
    return out


def mesh_fields(z, k, pk, order=2, velocity=False):
    """`(F, MESH^3)` fields at `D = 1`: linear density, second-order density and, if asked, the displacement."""
    dk = _pad(jnp.fft.rfftn(nbody.linear_field(z, BOX, k, pk)), MESH2)
    kv = nbody._wavevectors(MESH2, BOX, z.dtype)
    k2 = sum(q**2 for q in kv)
    inv = jnp.where(k2 > 0, 1.0 / jnp.where(k2 > 0, k2, 1.0), 0.0)
    real = lambda x: jnp.fft.irfftn(x, s=(MESH2,) * 3)
    big = lambda x: jnp.fft.irfftn(_pad(x, MESH, True), s=(MESH,) * 3)
    out = [big(dk)]
    if order == 2:
        delta = real(dk)
        psi_grad = sum(real(1j * q * inv * dk) * real(1j * q * dk) for q in kv)
        phi = {(i, j): real(kv[i] * kv[j] * inv * dk) for i in range(3) for j in range(i, 3)}
        s2 = sum(phi[i, i] * phi[j, j] - phi[i, j] ** 2 for i, j in ((0, 1), (0, 2), (1, 2)))
        d2 = delta**2 - psi_grad - (1.0 + F_NL2) * s2
        d2k = jnp.fft.rfftn(d2)
        out.append(big(d2k.at[0, 0, 0].set(0.0)))
    if velocity:
        out += [big(1j * q * inv * dk) for q in kv]
    return jnp.stack(out)


def second_order(z, k, pk, mesh=3 * N // 2):
    """Second-order density at `D = 1` on the white-noise lattice itself, `(N, N, N)`.

    Products are formed on a mesh 1.5 times finer, so no mode kept here is aliased.
    """
    dk = _pad(jnp.fft.rfftn(nbody.linear_field(z, BOX, k, pk)), mesh)
    kv = nbody._wavevectors(mesh, BOX, jnp.float64)
    k2 = sum(q**2 for q in kv)
    inv = jnp.where(k2 > 0, 1.0 / jnp.where(k2 > 0, k2, 1.0), 0.0)
    real = lambda x: jnp.fft.irfftn(x, s=(mesh,) * 3)
    delta = real(dk)
    psi_grad = sum(real(1j * q * inv * dk) * real(1j * q * dk) for q in kv)
    phi = {(i, j): real(kv[i] * kv[j] * inv * dk) for i in range(3) for j in range(i, 3) if (i, j) != (2, 2)}
    phi[2, 2] = delta - phi[0, 0] - phi[1, 1]
    s2 = sum(phi[i, i] * phi[j, j] - phi[i, j] ** 2 for i, j in ((0, 1), (0, 2), (1, 2)))
    d2k = jnp.fft.rfftn(delta**2 - psi_grad - (1.0 + F_NL2) * s2)
    return jnp.fft.irfftn(_pad(d2k.at[0, 0, 0].set(0.0), N), s=(N,) * 3)


def rays(directions, edges, step=STEP):
    """Midpoints along rays between `edges[0]` and `edges[-1]`, as mesh corners and weights."""
    n = max(1, int(round((edges[-1] - edges[0]) / step)))
    d = (edges[-1] - edges[0]) / n
    return edges[0] + d * (np.arange(n) + 0.5), d


def read_matrix(directions, chi, weights):
    """Sparse `(len(weights) * n_dir, MESH^3)` matrix: `sum_chi weights[r, chi] field(chi n)`."""
    n_dir, cell = len(directions), BOX / MESH
    total = None
    for part in np.array_split(np.arange(len(chi)), max(1, len(chi) * n_dir // 400000)):
        x = (chi[part][:, None, None] * directions[None] + BOX / 2) / cell
        i0 = np.floor(x).astype(np.int64)
        t = x - i0
        rows, cols, vals = [], [], []
        for c in range(8):
            o = np.array([(c >> 2) & 1, (c >> 1) & 1, c & 1])
            w = np.prod(np.where(o, t, 1 - t), -1)
            i = (i0 + o) % MESH
            col = (i[..., 0] * MESH + i[..., 1]) * MESH + i[..., 2]
            for r in range(len(weights)):
                if not weights[r, part].any():
                    continue
                rows.append((np.broadcast_to(np.arange(n_dir), w.shape) + r * n_dir).ravel())
                cols.append(col.ravel())
                vals.append((w * weights[r, part][:, None]).ravel())
        if not rows:
            continue
        m = scipy.sparse.coo_matrix((np.concatenate(vals), (np.concatenate(rows).astype(np.int32), np.concatenate(cols).astype(np.int32))),
                                    shape=(len(weights) * n_dir, MESH**3)).tocsr()
        total = m if total is None else total + m
    return total


def averaged_matrix(pixels, chi, weights, nside=8 * NSIDE, along=None):
    """`read_matrix` for the `NRAY` pixels `pixels`, each the mean of its rays at `nside`; `along` multiplies each ray by that component of its direction.

    One ray a pixel would miss the smoothing within the pixel: 4% of the amplitude of the farther lens bin.
    """
    m = (nside // NRAY) ** 2
    fine = hp.nest2ring(nside, (hp.ring2nest(NRAY, pixels)[:, None] * m + np.arange(m)).ravel())
    v = np.stack(hp.pix2vec(nside, fine), -1)
    use = np.flatnonzero(np.abs(weights).max(0) > 1e-6 * np.abs(weights).max())
    mean = scipy.sparse.kron(scipy.sparse.eye(len(weights) * len(pixels)), np.full((1, m), 1.0 / m)).tocsr()
    if along is not None:
        mean = mean @ scipy.sparse.diags(np.tile(v[:, along], len(weights)))
    return sum(mean @ read_matrix(v, chi[part], weights[:, part]) for part in np.array_split(use, 12))


def pixel_average(m, nside_from, nside_to):
    """Mean of the children of each pixel, along the first axis (RING)."""
    f = (nside_from // nside_to) ** 2
    parent = hp.nest2ring(nside_to, hp.ring2nest(nside_from, np.arange(12 * nside_from**2)) // f)
    out = np.zeros((12 * nside_to**2,) + m.shape[1:])
    np.add.at(out, parent, m)
    return out / f


def harmonic_tables(cache):
    """Pixel-averaged real harmonics `(3, NPIX, nlm)` of density and shear to `LMAX_NOISE`, and the analysis of a ray map."""
    if Path(cache).exists():
        f = np.load(cache)
        return f["synth"], f["analyse"]
    nlm = (LMAX_NOISE + 1) ** 2
    synth = np.empty((3, NPIX, nlm), np.float32)
    f = (NFINE // NSIDE) ** 2
    order = hp.nest2ring(NFINE, np.arange(12 * NFINE**2))  # NESTED children are contiguous
    ring = hp.nest2ring(NSIDE, np.arange(NPIX))

    @jax.jit
    @jax.vmap
    def one(x):
        alm = sht.real_to_complex_alm(x, LMAX_NOISE)
        scalar = sht.alm2map(alm, NFINE, lmax=LMAX_NOISE, spin=0)
        gamma = sht.alm2map(lensing.kappa_alm_to_shear_alm(alm, lmax=LMAX_NOISE), NFINE, lmax=LMAX_NOISE, spin=2)
        return jnp.concatenate([scalar[None], gamma])[:, order].reshape(3, NPIX, f).mean(-1)

    for i in range(0, nlm, 64):
        unit = np.zeros((min(64, nlm - i), nlm))
        unit[np.arange(len(unit)), i + np.arange(len(unit))] = 1.0
        synth[:, ring, i : i + len(unit)] = np.asarray(one(unit)).transpose(1, 2, 0)
    ana = np.asarray(study.harmonic_matrices(NRAY, LMAX)[0], np.float32)
    np.savez(cache, synth=synth, analyse=ana)
    return synth, ana


def labels(lmax):
    """`(l, m, part)` of each harmonic in the packing of `sht.real_to_complex_alm`."""
    l, m = hp.Alm.getlm(lmax)
    first, rest = np.arange(lmax + 1), np.repeat(np.arange(lmax + 1, len(l)), 2)
    part = np.concatenate([np.zeros(lmax + 1, int), np.tile([0, 1], len(rest) // 2)])
    i = np.concatenate([first, rest])
    return np.stack([l[i], m[i], part], 1)


def degree(lmax):
    return labels(lmax)[:, 0]


def resolved_fraction(k, n_dir=200000):
    """Share of the directions of wavenumber `k` the lattice holds."""
    u = np.random.default_rng(0).standard_normal((n_dir, 3))
    top = np.sort(np.abs(u).max(1) / np.linalg.norm(u, axis=1))
    return np.searchsorted(top, K_NYQ * (1 - 1.0 / N) / np.maximum(k, 1e-9)) / n_dir


def unresolved_spectra(kern, lmax=LMAX_NOISE, k_split=max(0.12 * H, 1.75 * K_NYQ), lo=0.0, include_far=True, near_missing=0.0, table=None):
    """`(lmax + 1, 4, 4)` spectra of lens 1, lens 2, convergence 1, convergence 2 from matter the lattice lacks.

    Lens rows are matter maps times `1 + B1`. Below `k_split` with spherical Bessel functions and linear
    power, above it with Limber's approximation and halofit. Matter beyond `CHI_MAX` counts as independent
    of the lattice. `near_missing` moves matter nearer than that distance from the lattice to the noise.
    With `table`, other radial weights per Mpc (on `kern.chi`), and all modes count, not only the missing ones.
    """
    every = table is not None
    kinds = [(max(lo, near_missing), CHI_MAX, True)]
    if near_missing > 0:
        kinds.append((lo, near_missing, False))
    if include_far:
        kinds.append((CHI_MAX, 3800.0, False))
    if not every:
        table = np.concatenate([(1 + B1) * kern.n_lens, kern.w_kappa])
    ell = np.arange(lmax + 1)
    out = np.zeros((lmax + 1, len(table), len(table)))
    kb = np.geomspace(2e-4, k_split, int(500 * k_split / (0.12 * H)))
    pb = np.asarray(theory.linear_matter_power(kern.cosmo, jnp.asarray(kb), 0.0))
    for a, b, masked in kinds:
        chi = np.arange(a + 2.5, b, 5.0)
        w = kern.at(table, chi) * np.interp(chi, kern.chi, kern.d1) * 5.0
        missing = 1.0 - resolved_fraction(kb) if masked and not every else np.ones_like(kb)
        use = missing > 0
        for l in ell:
            reach = chi * kb[use].max() > 0.5 * l  # j_l is negligible at smaller arguments
            if not reach.any():
                continue
            t = w[:, reach] @ spherical_jn(l, np.outer(chi[reach], kb[use]))
            out[l] += 2 / np.pi * np.einsum("ik,jk,k->ij", t, t, np.gradient(np.log(kb))[use] * kb[use] ** 3 * pb[use] * missing[use])
        zc = np.interp(chi, kern.chi, kern.z)
        kk = np.geomspace(k_split, 20.0, 300)
        zg = np.linspace(0, max(zc.max(), 0.02), 12)
        pn = np.log(np.asarray(theory.nonlinear_matter_power(kern.cosmo, jnp.asarray(kk), jnp.asarray(zg)))).reshape(len(zg), -1)
        wl = kern.at(table, chi)
        from scipy.interpolate import RegularGridInterpolator
        p = RegularGridInterpolator((zg, np.log(kk)), pn, bounds_error=False, fill_value=None)
        for l in ell[1:]:
            q = (l + 0.5) / chi
            s = (q > k_split) & (q < 20.0)
            if s.any():
                out[l] += np.einsum("ic,jc,c->ij", wl[:, s], wl[:, s], np.exp(p(np.stack([zc[s], np.log(q[s])], -1))) / chi[s] ** 2) * 5.0
    return out


class Survey:
    """Fit model, noise and whitened data rows for the pixels `pixels` of the sky.

    `lo` is where the fitted light cone begins. `far` keeps matter beyond `CHI_MAX` in the noise.
    `near_noise` puts matter nearer than `lo` in the noise. `velocity` adds redshift-space distortions.
    """

    def __init__(self, pixels, tables, *, frac=None, lo=0.0, near_noise=False, far=True, unresolved=True, photoz=0.0, a_ia=0.0, velocity=False):
        self.pixels, self.velocity = np.asarray(pixels), velocity
        self.kern = kern = Kernels(photoz, a_ia)
        self.k = jnp.asarray(np.geomspace(np.pi / BOX, 4 * np.pi * MESH / BOX, 1024))
        self.pk = theory.linear_matter_power(kern.cosmo, self.k, 0.0)
        synth, analyse = tables
        n = len(self.pixels)
        frac = np.ones(n) if frac is None else np.asarray(frac)

        chi, d = rays(None, (lo, CHI_MAX))
        growth = np.interp(chi, kern.chi, kern.d1)
        child = hp.nest2ring(NRAY, (hp.ring2nest(NSIDE, self.pixels)[:, None] * 4 + np.arange(4)).ravel())
        sky = np.stack(hp.pix2vec(NRAY, np.arange(12 * NRAY**2)), -1)
        lens, kappa = kern.at(kern.n_lens, chi) * d, kern.at(kern.w_kappa, chi) * d
        self.lens_ops = [averaged_matrix(child, chi, lens * growth**p) for p in (1, 2)]
        self.kappa_ops = [read_matrix(sky, chi, kappa * growth**p) for p in (1, 2)]
        if velocity:
            # Galaxies are selected by observed redshift: a displacement u along the ray adds n'(chi) u.
            slope = np.gradient(kern.at(kern.n_lens, chi), chi, axis=1) * d * growth * np.interp(chi, kern.chi, kern.f)
            self.vel_ops = []
            for axis in range(3):
                self.vel_ops.append(averaged_matrix(child, chi, slope, along=axis))
        self.lens_ops_t, self.kappa_ops_t = [m.T.tocsr() for m in self.lens_ops], [m.T.tocsr() for m in self.kappa_ops]
        if velocity:
            self.vel_ops_t = [m.T.tocsr() for m in self.vel_ops]
        self.n, self.n_child = n, len(child)
        gamma = synth[1:, self.pixels][:, :, degree(LMAX_NOISE) <= LMAX].astype(np.float64)
        # The packing of a lower lmax is not a prefix of a higher one: match harmonics by degree and order.
        gamma = gamma[:, :, _match_packing(LMAX_NOISE, LMAX)]
        self.to_gamma = gamma.reshape(2 * n, -1) @ analyse.astype(np.float64)
        self.case_rows = {"galaxies": np.arange(2 * n), "shear": 2 * n + np.arange(4 * n), "both": np.arange(6 * n)}

        # Rows: lens contrast 1, 2; then (gamma1, gamma2) of source bin 1 and of bin 2.
        noise = np.concatenate([np.tile(1 / (COUNTS * frac), 2), np.tile(SHAPE**2 / frac, 4)])
        cov = np.diag(noise)
        if unresolved:
            args = dict(include_far=far, near_missing=lo if near_noise else 0.0, lo=0.0 if near_noise else lo)
            name = CACHE / ("spectra_" + "_".join(f"{x:g}" for x in (photoz, a_ia, *map(float, args.values()))) + ".npy")
            if not name.exists():
                np.save(name, unresolved_spectra(kern, **args))
            cl = np.load(name)
            l_of = degree(LMAX_NOISE)
            root = np.stack([_root(c) for c in cl])[l_of]  # (nlm, 4, 4)
            s0, s2 = synth[0, self.pixels].astype(np.float64), synth[1:, self.pixels].reshape(2 * n, -1).astype(np.float64)
            for q in range(4):
                a = np.concatenate([s0 * root[:, 0, q], s0 * root[:, 1, q], s2 * root[:, 2, q], s2 * root[:, 3, q]])
                cov += a @ a.T
        self.cov, self.noise = cov, noise
        self._compile()

    def __getstate__(self):
        skip = ("_fields", "_pull")
        return {k: (np.asarray(v) if k in ("k", "pk") else v) for k, v in self.__dict__.items() if k not in skip}

    def __setstate__(self, state):
        self.__dict__.update(state)
        self.k, self.pk = jnp.asarray(self.k), jnp.asarray(self.pk)
        self._compile()

    def _compile(self):
        velocity = self.velocity
        self._fields = jax.jit(lambda z: mesh_fields(z, self.k, self.pk, velocity=velocity).reshape(-1, MESH**3))
        self._pull = jax.jit(lambda z, g: jax.vjp(lambda y: mesh_fields(y, self.k, self.pk, velocity=velocity).reshape(-1, MESH**3), z)[1](g)[0])

    # -------------------------------------------------------------- maps

    def _children(self, x):
        return x.reshape(2, self.n, 4).mean(-1)

    def lens_maps(self, f, linear=False):
        """Matter `(2, n)` in the lens bins, and the part from velocities."""
        m = self.lens_ops[0] @ f[0] + (0 if linear else self.lens_ops[1] @ f[1])
        v = 0.0
        if self.velocity:
            v = self._children(sum(op @ x for op, x in zip(self.vel_ops, f[-3:])))
        return self._children(m), v

    def kappa_maps(self, f, linear=False):
        return (self.kappa_ops[0] @ f[0] + (0 if linear else self.kappa_ops[1] @ f[1])).reshape(2, -1)

    def model(self, z, b1, linear=False):
        """Noise-free data vector `(6 n,)`."""
        f = np.asarray(self._fields(jnp.asarray(z)))
        m, v = self.lens_maps(f, linear)
        g = self.to_gamma @ self.kappa_maps(f, linear).T
        return np.concatenate([((1 + np.asarray(b1))[:, None] * m + v).ravel(), g.T.ravel()])

    def whitener(self, case):
        r = self.case_rows[case]
        return scipy.linalg.solve_triangular(np.linalg.cholesky(self.cov[np.ix_(r, r)]), np.eye(len(r)), lower=True)

    def linear_rows(self, weights, b1=(B1, B1), power=1):
        """`(R, N^3)` matrix from the field (`power` 1) or from `second_order` of it (`power` 2) to `weights @ data`.

        With 1 it is the derivative of the data in linear theory.
        """
        n, out = self.n, np.empty((len(weights), N**3), np.float32)
        lens_t, kappa_t = (m[power - 1].astype(np.float32) for m in (self.lens_ops_t, self.kappa_ops_t))
        for i in range(0, len(weights), 8):
            w = np.asarray(weights[i : i + 8], np.float32)
            lens, shear = w[:, : 2 * n].reshape(len(w), 2, n), w[:, 2 * n :].reshape(len(w), 2, 2 * n)
            g, v = 0.0, None
            if lens.any():
                up = np.repeat(lens / 4, 4, axis=-1)
                g = g + (lens_t @ (up * (1 + np.float32(b1))[None, :, None]).reshape(len(w), -1).T).T
                if self.velocity and power == 1:
                    v = [(op @ up.reshape(len(w), -1).T).T.astype(np.float32) for op in self.vel_ops_t]
            if shear.any():
                g = g + (kappa_t @ (shear @ self.to_gamma.astype(np.float32)).reshape(len(w), -1).T).T
            out[i : i + len(w)] = self.pull_back(g, v, power)
        return out

    def pull_back(self, g, v=None, power=1):
        """Adjoint of `mesh_fields` at first order (`power` 1), or of reading a field on the lattice with the rays (2)."""
        h = N // 2
        low = np.r_[0:h, MESH - h + 1 : MESH]
        put = np.r_[0:h, h + 1 : N]
        def modes(x):
            f = scipy.fft.fft(scipy.fft.fft(scipy.fft.rfft(x.reshape(-1, MESH, MESH, MESH), axis=3)[..., :h], axis=2)[:, :, low], axis=1)[:, low]
            return f
        q = np.fft.fftfreq(MESH)[low]
        r = np.arange(h) / MESH
        f = modes(np.asarray(g, np.float32))
        kx, ky, kz = q[:, None, None], q[None, :, None], r[None, None]
        k2 = kx**2 + ky**2 + kz**2
        if v is not None:
            unit = 2 * np.pi * MESH / BOX
            f = f + sum(-1j * (k / np.where(k2 > 0, k2, 1.0) / unit).astype(np.float32) * modes(x) for k, x in zip((kx, ky, kz), v))
        c = 1.0 / (np.sinc(kx) * np.sinc(ky) * np.sinc(kz)) ** 2
        if power == 1:
            kk = np.sqrt(k2) * 2 * np.pi * MESH / BOX
            amplitude = np.exp(0.5 * np.interp(np.log(np.where(kk > 0, kk, 1.0)), np.log(self.k), np.log(self.pk))) / np.sqrt((BOX / N) ** 3)
            c = np.where(kk > 0, c * amplitude, 0.0)
        full = np.zeros((len(f), N, N, h + 1), np.complex64)
        full[np.ix_(np.arange(len(f)), put, put, np.arange(h))] = f * c.astype(np.float32)
        return scipy.fft.irfftn(full, s=(N,) * 3, axes=(1, 2, 3)).reshape(len(f), -1)

    def functional_rows(self, op_t):
        """Rows of any functional given as a transposed matrix on the linear-density mesh."""
        op = op_t.T.tocsr().astype(np.float32)
        return np.concatenate([self.pull_back(op[i : i + 8].toarray()) for i in range(0, op.shape[0], 8)])

    # -------------------------------------------------------------- posterior

    def log_like(self, case, y):
        """`f(z, b1) -> (value, d/dz, d/db1)` of the Gaussian likelihood of whitened data `y`."""
        white, n = self.whitener(case), self.n
        lens_on, shear_on = case != "shear", case != "galaxies"

        def value_and_grad(z, b1):
            zj = jnp.asarray(z)
            f = np.asarray(self._fields(zj))
            parts = []
            if lens_on:
                m, v = self.lens_maps(f)
                parts.append(((1 + b1)[:, None] * m + v).ravel())
            if shear_on:
                parts.append((self.to_gamma @ self.kappa_maps(f).T).T.ravel())
            r = y - white @ np.concatenate(parts)
            back = white.T @ r
            g, gb = np.zeros_like(f), np.zeros(2)
            if lens_on:
                l = back[: 2 * n].reshape(2, n)
                gb = np.sum(l * m, 1)
                up = np.repeat(l * (1 + b1)[:, None] / 4, 4, axis=-1).ravel()
                g[0] += self.lens_ops_t[0] @ up
                g[1] += self.lens_ops_t[1] @ up
                if self.velocity:
                    up = np.repeat(l / 4, 4, axis=-1).ravel()
                    for a in range(3):
                        g[2 + a] += self.vel_ops_t[a] @ up
            if shear_on:
                s = back[-4 * n :].reshape(2, 2 * n) @ self.to_gamma
                g[0] += self.kappa_ops_t[0] @ s.ravel()
                g[1] += self.kappa_ops_t[1] @ s.ravel()
            return -0.5 * r @ r, np.asarray(self._pull(zj, jnp.asarray(g))), gb

        return value_and_grad, white


def _root(c):
    v, u = np.linalg.eigh(0.5 * (c + c.T))
    return u * np.sqrt(np.clip(v, 0, None))


def _match_packing(high, low):
    """For each harmonic of `low`'s packing, its position among those of `high` with `l <= low`."""
    a = labels(high)
    a = a[a[:, 0] <= low]
    where = {tuple(x): i for i, x in enumerate(a)}
    return np.array([where[tuple(x)] for x in labels(low)])


# ------------------------------------------------------------------ mocks


def fine_field(z, n_fine, seed):
    """White noise on `n_fine^3` that shares the modes the coarse lattice resolves with `z`."""
    fresh = np.random.default_rng(seed).standard_normal((n_fine,) * 3)
    a, b = np.fft.rfftn(fresh), np.fft.rfftn(np.asarray(z))
    h, n = N // 2, N
    scale = (n_fine / n) ** 1.5
    for i, p in ((slice(0, h), slice(0, h)), (slice(n - h + 1, n), slice(n_fine - h + 1, n_fine))):
        for j, q in ((slice(0, h), slice(0, h)), (slice(n - h + 1, n), slice(n_fine - h + 1, n_fine))):
            a[p, q, :h] = b[i, j, :h] * scale
    return np.fft.irfftn(a, s=(n_fine,) * 3)


def particle_maps(z, kern, *, n_field=3 * N, n_part=7 * N, levels=((300.0, 4), (1200.0, 2), (np.inf, 1)), mesh=6 * N, seed=0, nside=NFINE, velocity=False):
    """Matter in the lens bins, its redshift-space version, and convergence, `(3, 2, npix)`, from 2LPT particles.

    Displacements are read from a mesh at the sites of a lattice of `n_part^3` cells shifted by a random
    vector. A cell nearer to the observer than a distance of `levels` (Mpc/h) splits into that number of
    particles cubed, because the grain of a map grows towards the observer. Each particle counts in the
    pixel that holds it, with the kernel at its own distance.
    """
    zf = z if n_field == N else fine_field(z, n_field, seed)
    k = jnp.asarray(np.geomspace(np.pi / BOX, 4 * np.pi * n_field / BOX, 1024))
    delta = nbody.linear_field(jnp.asarray(zf), BOX, k, theory.linear_matter_power(kern.cosmo, k, 0.0))
    delta = jnp.fft.irfftn(_pad(jnp.fft.rfftn(delta), mesh), s=(mesh,) * 3)
    # Dividing by the window of trilinear interpolation undoes its damping of the displacements.
    sharp = jax.jit(lambda p: jnp.fft.irfftn(_pad(jnp.fft.rfftn(p), mesh, True), s=(mesh,) * 3))
    psi = []
    for p in nbody.lpt(delta, BOX):
        psi.append(np.stack([np.asarray(sharp(p[..., i]), np.float32) for i in range(3)], -1))
    psi1, psi2 = (p.reshape(-1, 3) for p in psi)
    shift = np.random.default_rng(seed + 10**6).random(3)
    npix, spacing = 12 * nside**2, BOX / n_part
    out = np.zeros((3, 2, npix))

    def paint(q, volume):
        t = np.mod(q, BOX) * mesh / BOX
        i0 = np.floor(t).astype(np.int64)
        t = (t - i0).astype(np.float32)
        p1, p2 = np.zeros((len(q), 3), np.float32), np.zeros((len(q), 3), np.float32)
        for c in range(8):
            o = np.array([(c >> 2) & 1, (c >> 1) & 1, c & 1])
            w = np.prod(np.where(o, t, 1 - t), -1)[:, None]
            j = (i0 + o) % mesh
            j = (j[:, 0] * mesh + j[:, 1]) * mesh + j[:, 2]
            p1 += w * psi1[j]
            p2 += w * psi2[j]
        q = q - BOX / 2
        x = q
        for _ in range(3):
            d = np.interp(np.linalg.norm(x, axis=1), kern.chi, kern.d1)[:, None]
            x = q + d * p1 + F_NL2 * d**2 * p2
        r = np.linalg.norm(x, axis=1)
        pix = hp.vec2pix(nside, *x.T)
        volume = volume / (np.maximum(r, 1e-3) ** 2 * (4 * np.pi / npix))
        inside = r < CHI_MAX
        for b in range(2):
            out[0, b] += np.bincount(pix, np.interp(r, kern.chi, kern.n_lens[b]) * volume * inside, npix)
            out[2, b] += np.bincount(pix, np.interp(r, kern.chi, kern.w_kappa[b]) * volume * inside, npix)
        if velocity:
            f = np.interp(r, kern.chi, kern.f)
            u = np.einsum("ij,ij->i", x, d * p1 + 2 * F_NL2 * d**2 * p2) / np.maximum(r, 1e-3) * f
            for b in range(2):
                out[1, b] += np.bincount(pix, np.interp(r + u, kern.chi, kern.n_lens[b], left=0, right=0) * volume, npix)

    g = np.arange(n_part)
    for i in range(0, n_part, 8):
        cell = np.stack(np.meshgrid(g[i : i + 8], g, g, indexing="ij"), -1).reshape(-1, 3)
        cell = (cell + shift) * spacing
        # The shifted lattice wraps around the box.
        cell = np.where(cell >= BOX, cell - BOX, cell)
        r = np.linalg.norm(cell - BOX / 2, axis=1)
        lo = 0.0
        for reach, m in levels:
            mine = cell[(r >= lo) & (r < min(reach / H, CHI_MAX + 60.0))]
            lo = reach / H
            sub = (np.stack(np.meshgrid(*[np.arange(m)] * 3, indexing="ij"), -1).reshape(-1, 3) - (m - 1) / 2) * spacing / m
            for part in np.array_split(mine, max(1, len(mine) * len(sub) // 500000)):
                if len(part):
                    paint((part[:, None] + sub).reshape(-1, 3), (spacing / m) ** 3)
    chi = np.arange(0.5, CHI_MAX)
    norm = np.trapezoid(kern.n_lens, kern.chi, axis=1)[:, None]
    out[0] -= norm
    out[1] -= norm
    out[2] -= kern.at(kern.w_kappa, chi).sum(1)[:, None]
    return out


def observe(survey, maps, b1, seed, *, velocity=False, far_seed=None):
    """Data vector from the maps of `particle_maps`: pixel averages, reduced shear, far matter, Poisson-like counts, shape noise."""
    rng = np.random.default_rng(seed)
    pix, npix_f, lm = survey.pixels, 12 * NFINE**2, 2 * NFINE
    base = maps[1] if velocity else maps[0]
    lens = [pixel_average(base[b] + b1[b] * maps[0, b], NFINE, NSIDE)[pix] for b in range(2)]
    out = []
    for b in range(2):
        frac_noise = 1 / survey.noise[b * survey.n : (b + 1) * survey.n]
        out.append(lens[b] + np.sqrt(np.maximum(1 + lens[b], 0.01) / frac_noise) * rng.standard_normal(survey.n))
    kap = maps[2].copy()
    if far_seed is not None:
        cl = unresolved_far(survey.kern, lm)
        r = np.random.default_rng(far_seed)
        root = np.stack([_root(c) for c in cl])
        white = [_unit_alm(lm, r) for _ in range(2)]
        for b in range(2):
            kap[b] += hp.alm2map(sum(hp.almxfl(white[q], root[:, b, q]) for q in range(2)), NFINE, lmax=lm)
    for b in range(2):
        alm = hp.map2alm(kap[b], lmax=lm, iter=1)
        g = np.asarray(sht.alm2map(lensing.kappa_alm_to_shear_alm(jnp.asarray(alm), lmax=lm), NFINE, lmax=lm, spin=2))
        g = g / (1 - kap[b])
        for c in range(2):
            sd = np.sqrt(survey.noise[(2 + 2 * b + c) * survey.n : (3 + 2 * b + c) * survey.n])
            out.append(pixel_average(g[c], NFINE, NSIDE)[pix] + sd * rng.standard_normal(survey.n))
    return np.concatenate(out)


def unresolved_far(kern, lmax):
    """`(lmax + 1, 2, 2)` convergence spectra of the matter beyond `CHI_MAX`."""
    with_far = unresolved_spectra(kern, lmax=lmax, include_far=True)
    return (with_far - unresolved_spectra(kern, lmax=lmax, include_far=False))[:, 2:, 2:]


def _unit_alm(lmax, rng):
    l, m = hp.Alm.getlm(lmax)
    a = (rng.standard_normal(len(l)) + 1j * rng.standard_normal(len(l))) / np.sqrt(2)
    return np.where(m == 0, np.sqrt(2) * a.real, a)


# ------------------------------------------------------------------ the footprint


def unions_pixels(path="/mnt/calum/work/unions_3x2pt_paper/data/footprints_nside128.npz", threshold=0.5):
    """Pixels more than half covered by the recorded UNIONS r-band outline, their coverage, and which part each belongs to."""
    cover = hp.ud_grade(np.load(path)["unions_frac"].astype(np.float64), NSIDE)
    pix = np.flatnonzero(cover > threshold)
    near = [np.intersect1d(q, pix) for q in hp.get_all_neighbours(NSIDE, pix).T]
    i = np.concatenate([np.full(len(q), a) for a, q in enumerate(near)])
    j = np.concatenate([np.searchsorted(pix, q) for q in near])
    _, label = scipy.sparse.csgraph.connected_components(scipy.sparse.coo_matrix((np.ones(len(i)), (i, j)), shape=(len(pix),) * 2))
    size = np.bincount(label)
    keep = size[label] > 5  # single pixels are dropped
    part = np.where(label == size.argmax(), 0, 1)
    return pix[keep], cover[pix[keep]], part[keep]


def cap_pixels(n=None, centre=(180.0, 50.0)):
    """The `n` pixels nearest to a point, by default as many as the UNIONS outline has: the same area with the shortest edge."""
    n = len(unions_pixels()[0]) if n is None else n
    d = np.stack(hp.pix2vec(NSIDE, np.arange(NPIX)), -1) @ hp.ang2vec(*centre, lonlat=True)
    pix = np.sort(np.argsort(-d, kind="stable")[:n])
    return pix, np.full(n, unions_pixels()[1].mean()), np.zeros(n, int)
