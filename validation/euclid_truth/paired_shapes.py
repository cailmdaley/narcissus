"""The same galaxies drawn five ways through one chip drawer onto MegaCam pixels, then measured as ShapePipe does (ngmix, Gaussian, metacalibration).

  real      the Euclid VIS image itself, its PSF taken out, with the object's own light only
  scene     the same with every neighbour in the cutout
  sersic    Euclid's Sersic fit to the galaxy, what a parametric catalogue gives Narcissus
  bulgedisk that fit split by `bulge_disk_parameters`, Narcissus's default since December
  control   the Sersic galaxy drawn on VIS pixels with VIS PSF and VIS noise, and then treated like ``real``

``control`` against ``sersic`` is what the method itself does to a galaxy whose truth is known; ``real`` against
``control`` is morphology. Each galaxy is drawn with two shears and two orientations 90 degrees apart, with and without
the same UNIONS noise. The PSF is the CFIS PSF of the galaxy's place, on 0.187" pixels.
"""
from multiprocessing import Pool
import sys

from astropy.io import fits
from astropy.table import Table
import numpy as np

SHEAR, PIX, S_VIS = 0.02, 0.187, 101
ARMS = ("real", "scene", "sersic", "bulgedisk", "control")


def fit(job):
    import ngmix

    images, psf, sigma, seed = job
    out = np.full((len(images), 7), np.nan)
    half = images.shape[-1] // 2
    jac = ngmix.DiagonalJacobian(row=half, col=half, scale=PIX)
    pjac = ngmix.DiagonalJacobian(row=psf.shape[0] // 2, col=psf.shape[0] // 2, scale=PIX)
    for k, im in enumerate(images):
        # The same random numbers for every version and shear, so that they cancel in the differences.
        rng = np.random.RandomState(seed)
        prior = ngmix.joint_prior.PriorSimpleSep(
            ngmix.priors.CenPrior(0, 0, PIX, PIX, rng=rng), ngmix.priors.GPriorBA(0.3, rng=rng),
            ngmix.priors.FlatPrior(-1, 200, rng=rng), ngmix.priors.FlatPrior(-1e4, 1e9, rng=rng))
        psf_runner = ngmix.runners.PSFRunner(ngmix.fitting.Fitter(model="gauss"), ngmix.guessers.SimplePSFGuesser(rng=rng, guess_from_moms=True), ntry=5)
        runner = ngmix.runners.Runner(ngmix.fitting.Fitter(model="gauss", prior=prior), ngmix.guessers.TPSFFluxAndPriorGuesser(rng=rng, T=0.25, prior=prior), ntry=5)
        # Metacalibration adds noise at the level of the weights, which images without noise must not get.
        clean = k < len(images) // 2
        boot = ngmix.metacal.MetacalBootstrapper(runner, psf_runner, rng=rng, psf="fitgauss", types=["noshear", "1p", "1m"], step=0.01, fixnoise=not clean)
        obs = ngmix.Observation(im, weight=np.full(im.shape, 1 / sigma**2), jacobian=jac, psf=ngmix.Observation(psf, jacobian=pjac))
        try:
            r, o = boot.go(obs)
        except Exception:
            continue
        n, p, m = r["noshear"], r["1p"], r["1m"]
        if n["flags"] or p["flags"] or m["flags"]:
            continue
        # R11 only: the applied shear is g1.
        out[k] = n["g"][0], n["g"][1], (p["g"][0] - m["g"][0]) / 0.02, n["T"], n["s2n"], n["flux"], o["noshear"].psf.meta["result"]["T"]
    return out


def main(out, n=1200, lo=20.0, hi=24.5, procs=2):
    import galsim
    import jax.numpy as jnp
    from scipy.spatial import cKDTree

    from cfis_psf import StarPSF
    from narcissus.images import bulge_disk_parameters
    from narcissus.images.fast_jax import galaxy_psf, render_batch
    from predict_cfis import split
    from sky import SCALE, catalog, cfis, vis
    from star_stack import vis_psf_stack

    V, C, c = vis(), cfis(), catalog()
    rng = np.random.default_rng(7)
    xy, cxy = (np.column_stack(m.pixel(c["RIGHT_ASCENSION"], c["DECLINATION"])) for m in (V, C))
    col = lambda k: np.asarray(c[k], float)
    mag = 23.9 - 2.5 * np.log10(col("FLUX_DETECTION_TOTAL"))
    real = np.array(c["SPURIOUS_FLAG"]) == 0
    kron = col("KRON_RADIUS")
    re, q, ns = col("SERSIC_SERSIC_VIS_RADIUS"), col("SERSIC_SERSIC_VIS_AXIS_RATIO"), col("SERSIC_SERSIC_VIS_INDEX")
    ok = real & (col("POINT_LIKE_PROB") < 0.1) & (mag > lo) & (mag < hi) & (re > 0.05) & (re < 3) & (q > 0.05) & (ns > 0.302) & (ns < 5.45) & (col("FLUX_VIS_SERSIC") > 0)
    bright = cKDTree(xy[real & (mag < 18.5)])
    ok &= (bright.query(xy)[0] > 150) & (xy.min(1) > 60) & (xy.max(1) < 10140)
    index = np.flatnonzero(real & (mag < 27))
    tree = cKDTree(xy[index])
    want = rng.permutation(np.flatnonzero(ok))[:n]
    print(ok.sum(), "galaxies fit the cuts;", len(want), "drawn", flush=True)
    stack, own = vis_psf_stack(V, c), StarPSF(C, c, 3)
    # MegaCam's own pixels, from the mosaic's 0.1" PSF, which already holds the pixel response.
    def native(i):
        p = galsim.InterpolatedImage(galsim.Image(own.of(i, cxy[i]), scale=SCALE), x_interpolant="lanczos5", flux=1)
        return p.drawImage(nx=33, ny=33, scale=PIX, method="no_pixel", dtype=float).array
    vis_gs = galsim.InterpolatedImage(galsim.Image(stack, scale=SCALE), x_interpolant="lanczos5", flux=1)
    # VIS noise as it is between the sources: pixels within 1.5" of one are filled from another patch.
    sky_patch, far, r = [], [], np.arange(S_VIS) - S_VIS // 2
    while len(sky_patch) < 400:
        p = np.rint(rng.uniform(60, 10140, 2))
        if tree.query(p)[0] > 20 and bright.query(p)[0] > 300:
            sky_patch.append(V.cut(*p, S_VIS)[0])
            far.append(tree.query(np.stack(np.meshgrid(p[0] + r, p[1] + r), -1))[0] > 15)
    sky_patch, far = np.array(sky_patch), np.array(far)
    rough = np.array([1.4826 * np.median(np.abs(s[f] - np.median(s[f]))) for s, f in zip(sky_patch, far)])
    middle = np.array([np.median(s[f]) for s, f in zip(sky_patch, far)])
    calm = (rough < 1.2 * np.median(rough)) & (np.abs(middle - np.median(middle)) < 0.3 * np.median(rough))
    calm &= np.array([np.abs(s[f]).max() for s, f in zip(sky_patch, far)]) < 8 * np.median(rough)
    sky_patch, far = sky_patch[calm], far[calm]
    level = np.median(sky_patch[far])
    for _ in range(12):
        other = rng.permutation(len(sky_patch))
        fill = ~far & far[other]
        sky_patch, far = np.where(fill, sky_patch[other], sky_patch), far | fill
    sky_patch -= level
    print("VIS sky level", level, "rms", sky_patch[far].std(), "patches", len(sky_patch), flush=True)
    from predict_cfis import empty_sky
    cs = empty_sky(C, cxy[real & (mag < 25.5)], 4000, rng)
    rr = np.hypot(*np.mgrid[-32:33, -32:33])
    ap = np.array([s[rr <= 10].sum() - np.median(s) * (rr <= 10).sum() for s in cs])
    sigma = 1.4826 * np.median(np.abs(ap - np.median(ap))) / np.sqrt(np.pi / PIX**2)
    print("UNIONS noise per 0.187 pixel [uJy]", sigma, " 5 sigma, 2 arcsec:", 23.9 - 2.5 * np.log10(5 * sigma * np.sqrt(np.pi) / PIX), flush=True)

    side, fft = 65, 128
    J = np.broadcast_to(np.array([[PIX, 0], [0, PIX]], np.float32), (16, 2, 2))
    turn = [np.eye(2), np.array([[0.0, -1.0], [1.0, 0.0]])]
    shears = [galsim.Shear(g1=s, g2=0) for s in (SHEAR, -SHEAR)]
    f32 = lambda a: np.asarray(a, np.float32)
    jobs, truth = [], []
    for start in range(0, len(want), 16):
        ids = want[start : start + 16]
        pad = np.resize(ids, 16)
        psf = np.stack([native(i) for i in pad])
        cuts = []
        for i in pad:
            a, o = V.cut(*xy[i], S_VIS)
            k = np.flatnonzero(index == i)[0]
            ix, iy = np.rint(xy[i]).astype(int)
            a = a - level
            t, rest = split(a, ix, iy, xy[index], tree, k)
            # Beyond 1.5 Kron radii the target's light is lost in the noise.
            t = t * (np.hypot(*np.mgrid[-50:51, -50:51]) < np.clip(1.5 * kron[i], 12, 50))
            cuts.append((a, t, *o))
        full, target = (np.stack([x[k] for x in cuts]) for k in (0, 1))
        ox, oy = (np.array([x[k] for x in cuts]) for k in (2, 3))
        flux = col("FLUX_VIS_SERSIC")[pad]
        # Euclid's Sersic radius is the major axis's; its angle is a position angle, from North through East.
        ang = np.radians(col("SERSIC_ANGLE")[pad] + 90)
        qi, ni, hlr = q[pad], np.clip(ns[pad], 0.31, 6.0), re[pad] * np.sqrt(q[pad])
        gal = [galsim.Sersic(n=float(np.clip(a, 0.31, 6.0)), half_light_radius=float(h), flux=float(f)).shear(q=float(b), beta=float(t) * galsim.radians)
               for a, h, f, b, t in zip(ni, hlr, flux, qi, ang)]
        copy = np.stack([galsim.Convolve(g, vis_gs).drawImage(nx=S_VIS, ny=S_VIS, scale=SCALE, offset=(x, y), method="no_pixel", dtype=float).array for g, x, y in zip(gal, ox, oy)])
        copy = copy + sky_patch[rng.integers(len(sky_patch), size=16)] * (np.abs(target) > 0)
        bd = bulge_disk_parameters(hlr, ni, qi, np.degrees(ang))
        drawn = np.empty((16, len(ARMS), 2, 2, side, side))
        vis_p = np.broadcast_to(f32(stack), (16, *stack.shape))
        for a, T in enumerate(turn):
            for s, g in enumerate(shears):
                M = g.getMatrix() @ T
                def cut(im):
                    d = -M @ np.stack([ox, oy]) * SCALE / PIX  # where the cutout's middle falls when the galaxy is centered
                    return np.asarray(render_batch(f32(np.ones(16)), f32(d[0]), f32(d[1]), f32(psf), None, J, nx=side, ny=side, fft_size=fft,
                                                   cutouts=(f32(im), vis_p, np.broadcast_to(f32(M), (16, 2, 2)), np.float32(SCALE))))
                def sersic(fl, h, n_, e1, e2):
                    e = (e1 + 1j * e2) * (-1 if a else 1)
                    e = (e + g.g1) / (1 + g.g1 * e)
                    return np.asarray(render_batch(f32(fl), f32(np.zeros(16)), f32(np.zeros(16)), f32(psf), tuple(f32(v) for v in (h, n_, e.real, e.imag)), J, nx=side, ny=side, fft_size=fft))
                e = (1 - qi) / (1 + qi)
                drawn[:, 0, a, s], drawn[:, 1, a, s], drawn[:, 4, a, s] = cut(target), cut(full), cut(copy)
                drawn[:, 2, a, s] = sersic(flux, hlr, ni, e * np.cos(2 * ang), e * np.sin(2 * ang))
                drawn[:, 3, a, s] = (sersic(flux * bd["bulge_frac_r"], bd["bulge_hlr"], bd["bulge_n"], bd["bulge_e1"], bd["bulge_e2"])
                                     + sersic(flux * (1 - bd["bulge_frac_r"]), bd["disk_hlr"], bd["disk_n"], bd["disk_e1"], bd["disk_e2"]))
        div = galaxy_psf(psf)
        for k in range(len(ids)):
            noise = rng.normal(0, sigma, (side, side))
            clean = drawn[k].reshape(-1, side, side)
            jobs.append((np.concatenate([clean, clean + noise]), div[k], sigma, int(ids[k])))
        if start % 160 == 0:
            print("drawn", start, flush=True)
        if start == 0:
            np.savez(out.replace(".fits", "_stamps.npz"), drawn=drawn, vis=full, psf=psf, ids=ids, sigma=sigma)
    with Pool(procs) as pool:
        res = np.array(pool.map(fit, jobs, chunksize=4))
    res = res.reshape(len(want), 2, len(ARMS), 2, 2, 7)  # galaxy, noise, arm, orientation, shear, column
    t = Table(dict(row=want, mag=mag[want], re=re[want], q=q[want], n=ns[want], smooth=col("SMOOTHNESS")[want], asym=col("ASYMMETRY")[want], result=res))
    t["neighbour"] = tree.query(xy[want], k=2)[0][:, 1] * SCALE
    t.write(out, overwrite=True)
    print("ALLDONE", len(t))


if __name__ == "__main__":
    main(sys.argv[1], *(int(a) for a in sys.argv[2:3]))
