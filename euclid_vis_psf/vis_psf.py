"""The PSF of Euclid's VIS mosaics (DR1) at any place of a tile, from a model of the camera learned from stars in single exposures.

In one exposure the PSF is a mean image plus a few patterns. Their strengths are a quadratic in each of the 144 quadrants, plus the mean wavelength
of the source's light, plus the charge it collects, plus a plane over the field for each exposure. The mosaic is an equal-vote median
of all exposures, each resampled bilinearly to 0.1". For a source fainter than the sky that acts as a mean with weights 1/noise, and that is
what `Camera.mosaic` returns, with the bilinear blur averaged over the source's place on its pixels.

``vis_psf_dr1.npz`` holds the fitted model. `strengths` and `Camera.offset` measure what an exposure that isn't in it needs.
"""
from pathlib import Path

from astropy.wcs import WCS
import numpy as np
from scipy.ndimage import map_coordinates, spline_filter

FINE = 3  # grid points of the patterns per pixel
REACH = 16 * FINE  # half width of the patterns' grid
HALF = 14  # half width, in mosaic pixels, of the images returned; within 1" they are the model's, beyond it use `with_wings`
FILE = Path(__file__).with_name("vis_psf_dr1.npz")


def polynomial(x, y, order):
    return np.stack([x**i * y ** (n - i) for n in range(order + 1) for i in range(n + 1)], -1)


def lanczos(x, a=5):
    return np.where(np.abs(x) < a, np.sinc(x) * np.sinc(x / a), 0)


def on_pixels(patterns, dx, dy, half):
    """Pattern images ``(n, k, 2 half + 1, 2 half + 1)`` on an exposure's own pixels, centered ``dx, dy`` pixels from the middle one."""
    u = np.arange(-half, half + 1)
    row = lambda d: lanczos(((u - np.asarray(d)[:, None]) * FINE)[:, :, None] - np.arange(-REACH, REACH + 1))
    return row(dy)[:, None] @ patterns @ row(dx)[:, None].transpose(0, 1, 3, 2)


class Camera:
    def __init__(self, path=FILE):
        z = np.load(path)
        self.patterns = z["patterns"].astype(float)  # (1 + k, side, side): the mean image and the patterns
        self.quadrants = z["quadrants"]  # (144, 6, k)
        self.color, self.charge = z["color"], z["charge"]  # (4, k): plane over the field and square; (k,) per 100,000 electrons
        self.field = z["field"]  # (144, 2, 3): field angles, degrees, as planes over a quadrant
        self.planes = dict(zip(z["exposures"], z["planes"]))  # each exposure's own part, (3, k)
        self.weights = dict(zip(z["exposures"], z["weights"]))  # 1/noise in the mosaic's units
        self.bands, self.usual_weight = z["bands"], z["usual_weight"]
        self.ring, self.wing = z["ring"], z["wing"]
        f = np.fft.fftfreq(self.patterns.shape[-1]) * FINE
        blur = np.sinc(f) ** 2 * np.sinc(f)[:, None] ** 2  # bilinear resampling averaged over pixel phase
        self.splines = np.array([spline_filter(np.fft.ifft2(np.fft.fft2(p) * blur).real, 3) for p in self.patterns])

    def wavelength(self, g, r, i, z, usual=None):
        """Mean wavelength of a source's light in VIS, in units of 700 nm, from its fluxes (Subaru g, CFHT r, Pan-STARRS i, Subaru z).

        A source without four positive fluxes gets ``usual``, or the median of the others."""
        F = np.stack([np.asarray(f, float) for f in (g, r, i, z)], -1)
        w, at = np.abs(self.bands[:4]), self.bands[4:]
        good = (np.isfinite(F) & (F > 0)).all(-1)
        out = (np.where(good[..., None], F, 1) @ (w * at)) / (np.where(good[..., None], F, 1) @ w)
        good &= (out > 0.96) & (out < 1.2)
        return np.where(good, out, np.median(out[good]) if usual is None else usual)

    def strengths(self, quadrant, x, y, wavelength, electrons=0.0, plane=None):
        """Strengths ``(n, k)`` of the patterns at places ``x, y`` (0-based pixels) of ``quadrant`` (one number or one for each)."""
        x, y = np.asarray(x, float), np.asarray(y, float)
        quadrant = np.broadcast_to(quadrant, x.shape)
        X, Y = np.einsum("nij,nj->in", self.field[quadrant], np.stack([np.ones_like(x), x, y], 1)) / 0.35
        c = (np.asarray(wavelength) - 1.055) / 0.0593 * np.ones_like(x)
        a = np.einsum("np,npk->nk", polynomial((x - 1023.5) / 1024, (y - 1032.5) / 1033, 2), self.quadrants[quadrant])
        a = a + np.column_stack([polynomial(X, Y, 1) * c[:, None], c**2]) @ self.color + np.multiply.outer(electrons * np.ones_like(x) / 1e5, self.charge)
        return a if plane is None else a + polynomial(X, Y, 1) @ plane

    def measure(self, s, wavelength, magnitude, faintest=21.0):
        """An exposure's own part from its stars: a constant, in the shape that ``planes`` holds, and the number of stars.

        ``s`` is from `archive.star_stamps`. With few stars the constant falls back to that of the known exposures of the same length."""
        known = np.array([p[0] for e, p in self.planes.items() if e.endswith("1") == (s["seconds"] > 300)])
        usual, spread = known.mean(0), known.var(0)
        if len(s["star"]) == 0:
            return np.vstack([usual, np.zeros((2, len(usual)))]), 0
        electrons = 10 ** (0.4 * (24.5 - magnitude)) * s["seconds"] * 3.48
        dx, dy = s["x"] - np.round(s["x"]), s["y"] - np.round(s["y"])
        a, error, left = fit_strengths(self.patterns, s["sci"], s["bad"], s["gain"], s["noise"], dx, dy)
        d = a - self.strengths(s["quadrant"], s["x"], s["y"], wavelength, electrons)
        peak = s["sci"][:, 19:22, 19:22].max((1, 2))
        use = (peak < 40000) & (magnitude < faintest) & (left < 3 * np.median(left))
        noise = 1 / (error[use] ** 2 + 0.053**2)  # single stars scatter by 0.053 about the model
        w = noise
        for _ in range(5):
            m = ((w * d[use]).sum(0) + usual / spread) / (w.sum(0) + 1 / spread)
            w = noise / np.maximum(np.abs(d[use] - m) * np.sqrt(noise) / 2, 1)
        return np.vstack([m, np.zeros((2, len(m)))]), use.sum()

    def mosaic(self, layers, header, ra, dec, wavelength, planes=None):
        """Images ``(n, 29, 29)`` of the mosaic's PSF for faint sources at ``ra, dec``, and the number of exposures at each.

        ``layers`` is the tile's `archive.layers`, ``header`` its mosaic's. An exposure that is in neither ``planes`` nor the model raises KeyError."""
        planes = {**self.planes, **(planes or {})}
        sky = WCS(header)
        ra, dec, wavelength = (np.asarray(v, float) for v in (ra, dec, wavelength))
        px, py = sky.all_world2pix(ra, dec, 0)
        cx, cy = (v.reshape(-1, 4) for v in sky.all_world2pix(*layers["corners"].reshape(-1, 2).T, 0))
        steps = np.stack(np.meshgrid(*[np.arange(-HALF, HALF + 1)] * 2), 0).reshape(2, -1)
        out, total, number = np.zeros((len(ra), steps.shape[1])), np.zeros(len(ra)), np.zeros(len(ra), int)
        corner = np.array([[-0.5, -0.5], [2047.5, -0.5], [2047.5, 2065.5], [-0.5, 2065.5]])
        for e, q, long, x4, y4 in zip(layers["exposure"], layers["quadrant"], layers["seconds"] > 300, cx, cy):
            near = np.flatnonzero((px > x4.min() - 1) & (px < x4.max() + 1) & (py > y4.min() - 1) & (py < y4.max() + 1))
            if not len(near):
                continue
            H = projective(x4, y4, corner)
            x, y = through(H, px[near], py[near])
            on = (x > -0.5) & (x < 2047.5) & (y > -0.5) & (y < 2065.5)
            near, x, y = near[on], x[on], y[on]
            if not len(near):
                continue
            a = np.column_stack([np.ones(len(near)), self.strengths(q, x, y, wavelength[near], plane=planes[e])])
            left, right = through(H, px[near[0]] + np.array([-20, 20, 0, 0]), py[near[0]] + np.array([0, 0, -20, 20]))
            A = np.array([[left[1] - left[0], left[3] - left[2]], [right[1] - right[0], right[3] - right[2]]]) / 40  # mosaic to native pixels
            u, v = A @ steps
            images = np.array([map_coordinates(s, [v * FINE + REACH, u * FINE + REACH], order=3, prefilter=False) for s in self.splines])
            w = self.weights.get(e, self.usual_weight[int(long)])
            out[near] += w * (a @ images) * abs(np.linalg.det(A))
            total[near] += w
            number[near] += 1
        return (out / np.maximum(total, 1e-30)[:, None]).reshape(-1, 2 * HALF + 1, 2 * HALF + 1), number

    def with_wings(self, images, side=81):
        """The PSF with unit sum on ``side`` pixels: the model to 1", the light of bright Gaia stars beyond 1.3"."""
        h = side // 2
        r = np.hypot(*np.mgrid[-h : h + 1, -h : h + 1])
        core = np.hypot(*np.mgrid[-HALF : HALF + 1, -HALF : HALF + 1])
        images = images + np.interp(core, np.arange(len(self.ring)), self.ring)
        images = images / images[:, core < 10].sum(1)[:, None, None]
        out = np.zeros((len(images), side, side))
        out[:, h - HALF : h + HALF + 1, h - HALF : h + HALF + 1] = images
        mix = np.clip((r - 10) / 3, 0, 1)
        out = (out * (1 - mix) + np.exp(np.interp(np.log(np.maximum(r, 3)), *np.log(self.wing))) * mix) * (r <= h)
        return out / out.sum((1, 2), keepdims=True)


def projective(x, y, to):
    """The projective map that takes four corners ``x, y`` to ``to``."""
    x0, y0 = x.mean(), y.mean()
    x, y = x - x0, y - y0
    rows = [[a, b, 1, 0, 0, 0, -a * u, -b * u] for a, b, (u, _) in zip(x, y, to)] + [[0, 0, 0, a, b, 1, -a * v, -b * v] for a, b, (_, v) in zip(x, y, to)]
    return np.append(np.linalg.solve(rows, np.r_[to[:, 0], to[:, 1]]), 1).reshape(3, 3), x0, y0


def through(H, x, y):
    H, x0, y0 = H
    u, v, w = H @ np.stack([x - x0, y - y0, np.ones(len(x))])
    return u / w, v / w


def fit_strengths(patterns, images, bad, gain, noise, dx, dy, half=14, rounds=3, prior=20.0):
    """Least squares for single stars on their own pixels: strengths ``(n, k)``, their errors, and the residual's share of the flux.

    Flux, center, and sky are fitted too. ``noise`` is the read noise in ADU; 0.4% of the light is added as a floor."""
    n, k, c = len(images), len(patterns) - 1, images.shape[-1] // 2
    cut = slice(c - half, c + half + 1)
    y, good = images[:, cut, cut].reshape(n, -1).astype(float), ~bad[:, cut, cut].reshape(n, -1)
    sky = np.median(y, 1)
    F, a, h = np.maximum((np.where(good, y, 0) - sky[:, None]).sum(1), 100), np.zeros((n, k)), 0.01
    dx, dy = np.array(dx, float), np.array(dy, float)
    render = lambda p, u, v: on_pixels(p, u, v, half).reshape(n, len(p), -1)
    for _ in range(rounds):
        T, mean = render(patterns, dx, dy), patterns[:1]
        slopes = [(render(mean, dx + p, dy + q) - render(mean, dx - p, dy - q)) / (2 * h) for p, q in ((h, 0), (0, h))]
        m = T[:, 0] + np.einsum("nk,nkp->np", a, T[:, 1:])
        light = F[:, None] * np.maximum(m, 0)
        w = np.where(good, 1 / (np.maximum(m * F[:, None] + sky[:, None], 1) / gain[:, None] + noise[:, None] ** 2 + (0.004 * light) ** 2), 0)
        A = np.concatenate([T * F[:, None, None], *(s * F[:, None, None] for s in slopes), np.ones((n, 1, y.shape[1]))], 1)
        Aw = A * w[:, None]
        C = Aw @ A.transpose(0, 2, 1)
        i = np.arange(1, k + 1)
        C[:, i, i] += 1 / prior**2
        x = np.linalg.solve(C, Aw @ y[..., None])[..., 0]
        a, F, sky = x[:, 1 : k + 1] / x[:, :1], F * x[:, 0], x[:, -1]
        dx, dy = dx + np.clip(x[:, k + 1] / x[:, 0], -0.3, 0.3), dy + np.clip(x[:, k + 2] / x[:, 0], -0.3, 0.3)
    left = np.where(good, y - np.einsum("ni,nip->np", x, A), 0)
    near = np.hypot(*np.mgrid[-half : half + 1, -half : half + 1]).ravel() < 6
    return a, np.sqrt(np.diagonal(np.linalg.inv(C), axis1=1, axis2=2)[:, 1 : k + 1]) / x[:, :1], np.sqrt((left[:, near] ** 2).sum(1)) / F
