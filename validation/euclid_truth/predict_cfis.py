"""Predict the UNIONS r image of each Euclid object from its VIS image, and solve for the PSF error that the leftover asks for.

For every object the CFIS mosaic is fitted by the VIS cutout carried to the CFIS PSF, times a flux, plus: the light of its
neighbours, a shift, a sky level, and the change of the image if the CFIS PSF were sheared by (g1, g2) or its area grown by
dT/T. Errors are the scatter of the same linear fit on empty CFIS sky. Writes one row per object.
"""
import sys

from astropy.table import Table
import jax
import jax.numpy as jnp
import numpy as np
from scipy.spatial import cKDTree

from narcissus.images.cutouts import cutout_kspace
from narcissus.images.fast_jax import _kgrid, _stamp_center, psf_basis_kspace
from cfis_psf import StarPSF
from sky import SCALE, catalog, cfis, vis
from star_stack import vis_psf_stack

S_VIS, S_FIT, FFT = 101, 65, 128
JAC = np.array([[SCALE, 0.0], [0.0, SCALE]], np.float32)
FIT_RADIUS = 2.8 / SCALE
TURN = np.array([[1, 0.00285], [-0.00285, 1]], np.float32)  # from the VIS tile's pixel axes to the CFIS mosaic's, tangent at another point


@jax.jit
def templates(target, rest, vis_psf, psf, dx, dy, matrix):
    """Images ``(N, 8, S, S)``: target, its x and y slopes, PSF shears g1 and g2, PSF growth, neighbours, and a constant."""
    kx, ky = _kgrid(FFT, target.dtype)
    ku, kv = kx / SCALE, ky / SCALE
    cx, cy = _stamp_center(S_FIT, S_FIT, FFT)
    n = len(target)
    K = lambda a: jnp.broadcast_to(a, (n, *a.shape))
    phase = jnp.exp(-1j * (kx * (cx + dx)[:, None, None] + ky * (cy + dy)[:, None, None]))
    P = jax.vmap(lambda p: psf_basis_kspace(p[None], JAC, FFT))(psf)  # (N, 4, ...)
    t = cutout_kspace(target, vis_psf, matrix, K(ku), K(kv), SCALE) * phase
    r = cutout_kspace(rest, vis_psf, matrix, K(ku), K(kv), SCALE) * phase
    # A growth of the area alone keeps the PSF's flux; psf_basis_kspace's growth does so too.
    k = jnp.stack([t * P[:, 0], -1j * kx * t * P[:, 0], -1j * ky * t * P[:, 0], t * P[:, 1], t * P[:, 2], t * P[:, 3], r * P[:, 0]], 1)
    out = jnp.fft.fftshift(jnp.fft.irfft2(k, s=(FFT, FFT)), axes=(-2, -1))[..., (FFT - S_FIT) // 2 :, (FFT - S_FIT) // 2 :][..., :S_FIT, :S_FIT]
    return jnp.concatenate([out, jnp.ones_like(out[:, :1])], 1)


def empty_sky(C, xy, n, rng):
    """``n`` CFIS stamps farther than 4" from any VIS source brighter than 25.5 and 12" from bright ones."""
    out, tree = [], cKDTree(xy)
    lo, hi = xy.min(0) + 60, xy.max(0) - 60
    while len(out) < n:
        p = rng.uniform(lo, hi)
        if tree.query(p)[0] > 35:
            s, _ = C.cut(*p, S_FIT)
            if s is not None and np.isfinite(s).all():
                out.append(s)
    out = np.array(out)
    spread = out.std((1, 2))
    return out[spread < 1.3 * np.median(spread)]


def split(cut, ix, iy, xy, tree, i):
    """The cutout's light split between object ``i`` and the rest: every pixel goes to the nearest catalogued source."""
    half = S_VIS // 2
    j = np.array(tree.query_ball_point(xy[i], half * 1.5))
    yy, xx = np.mgrid[-half : half + 1, -half : half + 1]
    near = cKDTree(xy[j] - [ix, iy]).query(np.column_stack([xx.ravel(), yy.ravel()]))[1].reshape(xx.shape)
    own = j[near] == i
    return np.where(own, cut, 0), np.where(own, 0, cut)


def pretend(c, row, o, q, psf, vis_psf, error):
    """Object ``row`` as its Sersic fit (a star as a point), on VIS pixels and on the CFIS mosaic with a wrong PSF, without noise."""
    import galsim

    gs = lambda p: galsim.InterpolatedImage(galsim.Image(np.asarray(p, float), scale=SCALE), x_interpolant="lanczos5", flux=1)
    if c["POINT_LIKE_PROB"][row] > 0.9:
        galaxy = galsim.DeltaFunction(flux=float(c["FLUX_VIS_PSF"][row]))
    else:
        n, re, ba, f = (float(c[k][row]) for k in ("SERSIC_SERSIC_VIS_INDEX", "SERSIC_SERSIC_VIS_RADIUS", "SERSIC_SERSIC_VIS_AXIS_RATIO", "FLUX_VIS_SERSIC"))
        if not (0.31 < n < 5.4 and 0.05 < re < 3 and ba > 0.05 and f > 0):
            return None
        galaxy = galsim.Sersic(n=n, half_light_radius=re * np.sqrt(ba), flux=f).shear(q=ba, beta=(float(c["SERSIC_ANGLE"][row]) + 90) * galsim.degrees)
    g1, g2, dT = error
    wrong = gs(psf).dilate(np.sqrt(1 + dT)).shear(g1=g1, g2=g2)
    draw = lambda p, side, at: galsim.Convolve(galaxy, p).drawImage(nx=side, ny=side, scale=SCALE, offset=at, method="no_pixel", dtype=float).array
    return draw(gs(vis_psf), S_VIS, o), draw(wrong, S_FIT, q)


def main(out, limit=24.0, which="stars", vis_psf="stack", known=None):
    """``which`` CFIS PSF: from the mosaic's stars, or the ``shipped`` stamps. ``vis_psf``: the star stack, or ``shipped``.

    ``known`` = "g1,g2,dT" replaces both images by simulated ones: Euclid's Sersic fits with VIS's PSF and sky noise, and the same
    with the CFIS PSF distorted by those amounts on empty CFIS sky. The fit should return them."""
    V, C, c = vis(), cfis(), catalog()
    ra, dec = np.array(c["RIGHT_ASCENSION"]), np.array(c["DECLINATION"])
    xy, cxy = np.column_stack(V.pixel(ra, dec)), np.column_stack(C.pixel(ra, dec))
    mag = 23.9 - 2.5 * np.log10(np.array(c["FLUX_DETECTION_TOTAL"]))
    real = np.array(c["SPURIOUS_FLAG"]) == 0
    index = np.flatnonzero(real & (mag < 27))
    tree = cKDTree(xy[index])
    bright = cKDTree(xy[real & (mag < 18)])
    want = np.flatnonzero((mag[index] < limit) & (mag[index] > 18.5) & (bright.query(xy[index])[0] > 150))
    rng = np.random.default_rng(1)
    sky = empty_sky(C, cxy[real & (mag < 25.5)], 400, rng)
    print(len(want), "objects; CFIS sky rms per pixel", sky.std(), flush=True)
    stack = vis_psf_stack(V, c)
    own = StarPSF(C, c, 3)
    cfis_psf = (lambda i, p: own.of(i, p)) if which == "stars" else (lambda i, p: C.psf(*p))
    sharp = (lambda p: stack) if vis_psf == "stack" else (lambda p: V.psf(*p))
    r = np.hypot(*np.mgrid[-(S_FIT // 2) : S_FIT // 2 + 1, -(S_FIT // 2) : S_FIT // 2 + 1])
    w = (r <= FIT_RADIUS).ravel()
    skies = sky.reshape(len(sky), -1)[:, w]
    if known:
        want = rng.permutation(want)[:2000]
        vis_sky = [V.cut(*p, S_VIS)[0] for p in rng.uniform(60, 10140, (4000, 2)) if tree.query(p)[0] > 20 and bright.query(p)[0] > 300]
        spread = np.array([v.std() for v in vis_sky])
        vis_sky = [v for v, e in zip(vis_sky, spread) if e < 1.1 * np.percentile(spread, 20)]
        sky = sky[sky.std((1, 2)) < 1.15 * np.median(sky.std((1, 2)))]
        print(len(vis_sky), "VIS sky patches", flush=True)
    rows, nb = [], 64
    for k0 in range(0, len(want), nb):
        block = []
        for i in want[k0 : k0 + nb]:
            a, o = V.cut(*xy[index][i], S_VIS)
            d, q = C.cut(*cxy[index][i], S_FIT)
            if a is None or d is None or not (np.isfinite(a).all() and np.isfinite(d).all()):
                continue
            psf = cfis_psf(index[i], cxy[index][i])
            if known:
                made = pretend(c, index[i], o, q, psf, stack, [float(v) for v in known.split(",")])
                if made is None:
                    continue
                a = made[0] + vis_sky[rng.integers(len(vis_sky))]
                d = made[1] + sky[rng.integers(len(sky))]
            ix, iy = np.rint(xy[index][i]).astype(int)
            t, rest = split(a, ix, iy, xy[index], tree, i)
            # The VIS cutout is centered on its middle pixel, which lies -o from the object.
            block.append((i, t, rest, psf, q[0] - o[0], q[1] - o[1], d, sharp(xy[index][i])))
        if not block:
            continue
        pad = block + [block[-1]] * (nb - len(block))
        col = lambda n: np.stack([np.asarray(b[n], np.float32) for b in pad])
        T = np.asarray(templates(col(1), col(2), col(7), col(3), col(4), col(5), np.broadcast_to(TURN, (nb, 2, 2))), float)
        for b, t in zip(block, T):
            A = t.reshape(8, -1)[:, w].T
            if np.abs(A[:, 6]).max() < 1e-4 * np.abs(A[:, 0]).max():
                A = A.copy(); A[:, 6] = 0
            y = b[6].ravel()[w]
            pinv = np.linalg.pinv(A / (norm := np.maximum(np.sqrt((A**2).sum(0)), 1e-12)), rcond=1e-6) / norm[:, None]
            x = pinv @ y
            e = np.std(skies @ pinv.T, 0)
            base = np.linalg.pinv(A[:, [0, 1, 2, 6, 7]] / norm[[0, 1, 2, 6, 7]], rcond=1e-6) / norm[[0, 1, 2, 6, 7]][:, None]
            res0, res1 = y - A[:, [0, 1, 2, 6, 7]] @ (base @ y), y - A @ x
            rows.append(dict(row=index[b[0]], flux=x[0], flux_err=e[0], x=x[1] / x[0], y=x[2] / x[0],
                             g1=x[3] / x[0], g2=x[4] / x[0], dT=x[5] / x[0], g1_err=e[3] / abs(x[0]), g2_err=e[4] / abs(x[0]), dT_err=e[5] / abs(x[0]),
                             rest=x[6], sky=x[7], rms0=res0.std(), rms1=res1.std(), peak=x[0] * A[:, 0].max(), light=A[:, 0].sum()))
        if k0 % (nb * 20) == 0:
            print(k0, flush=True)
    t = Table(rows)
    for n in ("RIGHT_ASCENSION", "DECLINATION", "POINT_LIKE_PROB", "FLUX_DETECTION_TOTAL", "FLUX_VIS_PSF", "SEMIMAJOR_AXIS", "ELLIPTICITY", "POSITION_ANGLE", "DEBLENDED_FLAG",
              "SERSIC_SERSIC_VIS_RADIUS", "SERSIC_SERSIC_VIS_INDEX", "SERSIC_SERSIC_VIS_AXIS_RATIO", "SERSIC_ANGLE", "SMOOTHNESS", "ASYMMETRY",
              "FLUX_G_EXT_HSC_TEMPLFIT", "FLUX_Z_EXT_HSC_TEMPLFIT", "FLUX_Y_TEMPLFIT", "FLUX_H_TEMPLFIT"):
        t[n] = np.asarray(c[n])[t["row"]]
    t["mag"] = mag[t["row"]]
    d, _ = tree.query(xy[t["row"]], k=2)
    t["neighbour"] = d[:, 1] * SCALE
    t["psf_star"] = np.isin(t["row"], own.row)
    t.write(out, overwrite=True)
    print(len(t), "rows ->", out)


if __name__ == "__main__":
    main(sys.argv[1], float(sys.argv[2]), *sys.argv[3:])
