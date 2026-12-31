"""The survey-sky model as functions of the field alone, for a CPU or a GPU, with a mass matrix that lives in the space of the data.

`study_survey_sky_recovery.Fast` stores the derivative of every datum with respect to every cell: 2448 rows at 32^3 cells,
80 times more numbers for each halving of the cell with pixels to match. Here the linear model `A` and its transpose are applied (FFTs,
sparse reading along rays, a dense shear transform), and only square matrices of the size of the data are stored.

With `M = L^-1 A` for noise covariance `L L^T`, the Gaussian posterior of the white noise has covariance `(1 + M^T M)^-1`. Its root is

    S = 1 + M^T g(M M^T) M,    g(v) = ((1 + v)^(-1/2) - 1) / v = -1 / (w (1 + w)),  w = (1 + v)^(1/2),

so it needs the eigenvectors of `M M^T` and nothing of the size of the field.
"""

from functools import partial

import survey_sky as sky  # enables x64

import jax
import jax.numpy as jnp
import numpy as np
import scipy.linalg


def _coo(m):
    """Entries of a sparse matrix, ordered by row, as `(row, column, value)`."""
    m = m.tocsr()
    m.sum_duplicates()
    return np.repeat(np.arange(m.shape[0], dtype=np.int32), np.diff(m.indptr)), m.indices.astype(np.int32), m.data


class Model:
    """Maps of a survey from a field `z` `(N, N, N)`, and the transpose of every step.

    The maps are stacked as `(2 n)` matter in the lens bins, `(2 n)` velocity part (only with `survey.velocity`), `(4 n)` shear;
    `mix` turns them into data for given lens biases.
    """

    def __init__(self, survey, dtype=jnp.float32):
        self.dtype, self.n, self.velocity = dtype, survey.n, survey.velocity
        real = lambda x: jnp.asarray(x, dtype)
        child = sky.scipy.sparse.kron(sky.scipy.sparse.eye(2 * survey.n), np.full((1, 4), 0.25)).tocsr()
        lens, self.vel = [child @ m for m in survey.lens_ops], None
        self.arrays = dict(k=real(survey.k), pk=real(survey.pk), to_gamma=real(survey.to_gamma))
        for name, ops in (("lens", lens), ("kappa", survey.kappa_ops), ("vel", [child @ m for m in survey.vel_ops] if survey.velocity else [])):
            for i, m in enumerate(ops):
                for part, a in (("", m), ("_t", m.T)):
                    row, col, val = _coo(a)
                    self.arrays[f"{name}{i}{part}"] = (jnp.asarray(row), jnp.asarray(col), real(val))
        self.n_ray = 12 * sky.NRAY**2
        self.size = (8 if self.velocity else 6) * self.n

    @staticmethod
    def _mul(m, x, size):
        row, col, val = m
        return jax.ops.segment_sum(val * x[col], row, size, indices_are_sorted=True)

    def fields(self, a, z, order=2):
        return sky.mesh_fields(z, a["k"], a["pk"], order=order, velocity=self.velocity).reshape(-1, sky.MESH**3)

    def read(self, a, f, order=2):
        """Maps `(size,)` of mesh fields."""
        lens = sum(self._mul(a[f"lens{i}"], f[i], 2 * self.n) for i in range(order))
        kappa = sum(self._mul(a[f"kappa{i}"], f[i], 2 * self.n_ray) for i in range(order))
        out = [lens]
        if self.velocity:
            out.append(sum(self._mul(a[f"vel{i}"], f[i - 3], 2 * self.n) for i in range(3)))
        return jnp.concatenate([*out, (kappa.reshape(2, -1) @ a["to_gamma"].T).ravel()])

    def read_t(self, a, y, order=2):
        """Transpose of `read`."""
        m3, n = sky.MESH**3, self.n
        ray = (y[-4 * n :].reshape(2, 2 * n) @ a["to_gamma"]).ravel()
        f = [self._mul(a[f"lens{i}_t"], y[: 2 * n], m3) + self._mul(a[f"kappa{i}_t"], ray, m3) for i in range(order)]
        if self.velocity:
            f += [self._mul(a[f"vel{i}_t"], y[2 * n : 4 * n], m3) for i in range(3)]
        return jnp.stack(f)

    def maps(self, a, z, order=2):
        return self.read(a, self.fields(a, z, order), order)

    def maps_and_back(self, a, z, order=2):
        """Maps of `z`, and the function that carries weights on the maps back to the field."""
        f, back = jax.vjp(partial(self.fields, a, order=order), z)
        return self.read(a, f, order), lambda y: back(self.read_t(a, y, order))[0]

    def transpose(self, a, y):
        """`A^T y` of the linear model."""
        zero = jnp.zeros((sky.N,) * 3, self.dtype)
        return jax.linear_transpose(partial(self.fields, a, order=1), zero)(self.read_t(a, y, 1))[0]

    def mix(self, maps, b1):
        """Data `(6 n,)` from maps."""
        n = self.n
        lens = (jnp.repeat(1 + b1, n) * maps[: 2 * n]) + (maps[2 * n : 4 * n] if self.velocity else 0.0)
        return jnp.concatenate([lens, maps[-4 * n :]])

    def mix_t(self, d, b1):
        n = self.n
        lens = d[: 2 * n]
        return jnp.concatenate([jnp.repeat(1 + b1, n) * lens, *([lens] if self.velocity else []), d[2 * n :]])

    def signal_covariance(self, batch=8):
        """`A A^T` of the maps of the linear model, for unit prior."""
        a = self.arrays
        push = lambda a, i: self.maps(a, self.transpose(a, jnp.zeros(self.size, self.dtype).at[i].set(1.0)), 1)
        some = jax.jit(lambda a, i: jax.lax.map(partial(push, a), i, batch_size=batch))
        s = np.concatenate([np.asarray(some(a, jnp.asarray(i))) for i in np.array_split(np.arange(self.size), max(1, self.size // 128))])
        return 0.5 * (s + s.T)


def mixing(n, b1, velocity=False):
    """`mix` as a function on the rows of a matrix."""
    scale = np.repeat(1 + np.asarray(b1, float), n)[:, None]
    def f(x):
        lens = scale * x[: 2 * n]
        return np.concatenate([lens + x[2 * n : 4 * n] if velocity else lens, x[-4 * n :]])
    return f


def data_covariance(s, n, b1, velocity=False):
    """Covariance of the signal in the data for lens biases `b1`, from that of the maps."""
    t = mixing(n, b1, velocity)
    return t(t(s).T)


def linear_bias(y, s, cov, n, velocity=False):
    """Biases at the maximum of the likelihood of linear theory with the field integrated out."""
    def minus_log(b1):
        root = scipy.linalg.cholesky(data_covariance(s, n, b1, velocity) + cov, lower=True, overwrite_a=True, check_finite=False)
        x = scipy.linalg.solve_triangular(root, y, lower=True, check_finite=False)
        return 0.5 * x @ x + np.log(np.diag(root)).sum() + 2.0 * np.sum((b1 - 0.5) ** 2)

    b, h = np.full(2, sky.B1), 0.03
    for _ in range(3):
        f0, up, down = minus_log(b), *(np.array([minus_log(b + q * d) for d in h * np.eye(2)]) for q in (1, -1))
        b = b - np.clip((up - down) / (2 * h) / np.maximum((up + down - 2 * f0) / h**2, 1.0), -0.2, 0.2)
    return b


class Posterior:
    """Log density of `xi` in the coordinates `(z, u) = q0 + S xi` with `b1 = 0.5 + 0.5 u`, where the Gaussian posterior is a unit normal."""

    def __init__(self, model, s, cov, y, seed=0):
        self.model, n, real = model, model.n, lambda x: jnp.asarray(x, model.dtype)
        a = model.arrays
        root = scipy.linalg.cholesky(cov, lower=True)
        white = scipy.linalg.solve_triangular(root, np.eye(len(cov)), lower=True)
        self.b_start = b1 = linear_bias(y, s, cov, n, model.velocity)
        gram = white @ data_covariance(s, n, b1, model.velocity) @ white.T
        maps, back = jax.jit(model.maps), jax.jit(lambda a, d: model.transpose(a, model.mix_t(d, real(b1))))
        t = mixing(n, b1, model.velocity)
        data = lambda z, order: t(np.asarray(maps(a, real(z)) if order == 2 else self._linear(a, real(z)), float)[:, None])[:, 0]
        self._linear = jax.jit(partial(model.maps, order=1))
        solve = scipy.linalg.cho_factor(gram + np.eye(len(gram)))
        z0 = np.zeros((sky.N,) * 3)
        for _ in range(3):  # the second-order part of the model at the current mean is subtracted from the data
            z0 = np.asarray(back(a, real(white.T @ scipy.linalg.cho_solve(solve, white @ (y - data(z0, 2) + data(z0, 1))))), float)
        value, u = np.linalg.eigh(gram)
        middle = self._middle(white, value, u)
        # The bias shows against a field of full strength, so its curvature is taken at a draw, not at the mean.
        xi = np.random.default_rng(seed).standard_normal(z0.shape)
        draw = z0 + xi + np.asarray(back(a, real(middle @ data(xi, 1))), float)
        m = np.asarray(maps(a, real(draw)), float)[: 2 * n].reshape(2, n)
        slope = np.zeros((6 * n, 2))
        slope[:n, 0], slope[n : 2 * n, 1] = 0.5 * m[0], 0.5 * m[1]
        w = white @ slope
        value, u = np.linalg.eigh(gram + w @ w.T)
        self.curvature = value
        self.b1 = b1
        self.arrays = dict(model=a, white=real(white), y=real(white @ y), middle=real(self._middle(white, value, u)), slope=real(slope), b1=real(b1),
                           z0=real(z0), u0=real(2 * (b1 - 0.5)))

    @staticmethod
    def _middle(white, value, u):
        root = np.sqrt(1 + np.clip(value, 0, None))
        half = white.T @ u
        return -(half / (root * (1 + root))) @ half.T

    def stretch(self, p, z, u):
        """`S (z, u)`."""
        m = self.model
        d = p["middle"] @ (m.mix(m.maps(p["model"], z, 1), p["b1"]) + p["slope"] @ u)
        return z + m.transpose(p["model"], m.mix_t(d, p["b1"])), u + p["slope"].T @ d

    def log_like(self, p, z, u):
        """Log likelihood and its gradient."""
        m, b1 = self.model, 0.5 + 0.5 * u
        maps, back = m.maps_and_back(p["model"], z)
        r = p["y"] - p["white"] @ m.mix(maps, b1)
        d = p["white"].T @ r
        gb = (d[: 2 * m.n] * maps[: 2 * m.n]).reshape(2, -1).sum(1)
        return -0.5 * r @ r, back(m.mix_t(d, b1)), 0.5 * gb

    def rest(self, p, x):
        """What the unit normal misses, for one `x = (xi_z, xi_u)`: value, gradient, position, log likelihood."""
        dz, du = self.stretch(p, *x)
        z, u = p["z0"] + dz, p["u0"] + du
        ll, gz, gu = self.log_like(p, z, u)
        g = self.stretch(p, gz - z, gu - u)
        value = ll - 0.5 * (jnp.sum(z**2) + u @ u) + 0.5 * (jnp.sum(x[0] ** 2) + x[1] @ x[1])
        return value, (g[0] + x[0], g[1] + x[1]), (z, u), ll
