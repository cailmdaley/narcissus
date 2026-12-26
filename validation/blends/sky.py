"""Hidden companions on the real sky, on drawn images of the same galaxies, and by `merge_unresolved` on the catalogue alone.

``python validation/blends/sky.py FIELD OUT.npz`` with FIELD ``deep`` or a wide tile's number."""
import sys

import numpy as np
from scipy.spatial import cKDTree

from fields import Field, detect, fwhm
from narcissus.images.chip import stamp_index
from narcissus.observe.blends import merge_unresolved, split_probability
from pairs import drawer, noise, sky_power

BRIGHT, FAINT, RATIO, NEAR, FAR = (20.0, 24.0), 24.5, 0.1, 0.5, 2.0


def draw(f, psf, power, rng):
    """The field drawn by Narcissus from Euclid's Sersic fits, with the mosaic's PSF and sky noise."""
    s = f.sersic
    e = (1 - np.clip(s["q"], 0.05, 1)) / (1 + np.clip(s["q"], 0.05, 1))
    # Position angles run from North through East; the drawer's first axis points West.
    a = np.radians(90 + s["angle"])
    e = np.where(f.profile, e, 0)
    image = np.zeros((f.ny, f.nx))
    d = drawer(psf, f.nx, f.ny)
    size = stamp_index(f.mag, f.hlr)
    size[f.star & (f.mag < 21)] = 1
    size[f.star & (f.mag < 18)] = 2
    for k, sersic in ((f.star, None), (~f.star, True)):
        if sersic:
            sersic = tuple(np.nan_to_num(v[k]) for v in (f.hlr, np.where(f.profile, np.clip(s["n"], 0.5, 5.5), 1.0), e * np.cos(2 * a), e * np.sin(2 * a)))
        d.add(image, f.x[k] + 1, f.y[k] + 1, f.flux[k], size[k], sersic)
    return (image + noise(power, image.shape, rng)).astype(np.float32)


def pair_list(f):
    """Primaries and companions, away from bright stars, edges and third galaxies that outshine the primary."""
    xy = np.column_stack([f.x, f.y])
    star = cKDTree(xy[f.star & (f.mag < 18)])
    inside = (f.x > 60) & (f.y > 60) & (f.x < f.nx - 60) & (f.y < f.ny - 60)
    clean = inside & (star.query(xy)[0] > 200)
    p = cKDTree(xy).query_pairs(10 * FAR, output_type="ndarray")
    swap = f.flux[p[:, 0]] < f.flux[p[:, 1]]
    p[swap] = p[swap, ::-1]
    b, c = p.T
    s = np.hypot(*(xy[b] - xy[c]).T) / 10
    primary = clean & ~f.star & (f.mag > BRIGHT[0]) & (f.mag < BRIGHT[1])
    k = primary[b] & (s > NEAR) & (f.flux[c] > RATIO * f.flux[b])
    return primary, b[k], c[k], s[k]


def seen(f, d):
    """Whether each galaxy is the nearest one, among those brighter than r = 25.5, to a detection within 1.2"."""
    k = np.flatnonzero(f.mag < 25.5)
    dist, near = cKDTree(np.column_stack([f.x, f.y])[k]).query(np.column_stack([d["x"], d["y"]]))
    out = np.zeros(len(f.x), bool)
    row = np.full(len(f.x), -1)
    ok = dist < 12
    order = np.argsort(-dist[ok])
    out[k[near[ok]]] = True
    row[k[near[ok][order]]] = np.flatnonzero(ok)[order]
    return out, row


def share_hidden(primary, b, c, held, keep):
    """Share of detected primaries that hide at least one of the companions ``keep``."""
    hides = np.zeros(len(primary), bool)
    hides[b[held & keep]] = True
    return hides


def main(name, out):
    f, rng = Field(name), np.random.default_rng(7)
    psf, n_star = f.psf()
    seeing, power = fwhm(psf), sky_power(f)
    print(name, f"{f.nx * f.ny / 36e3**2:.4f} deg^2, r measured for {f.measured_r[f.mag < 24.5].mean():.2f}", "seeing %.3f from %d stars" % (seeing, n_star), len(f.x), "Euclid sources, sky rms", np.sqrt(power.mean()), flush=True)
    primary, b, c, s = pair_list(f)
    image = draw(f, psf, power, rng)
    host = merge_unresolved(f.x / 36000, f.y / 36000, f.mag, f.hlr, seeing, rng)
    got = {}
    for k, im in (("sky", f.image), ("drawn", image)):
        d = detect(im)
        saw, row = seen(f, d)
        got[k] = (saw, row, d)
        m = saw[primary].mean()
        print(k, len(d["x"]), "detections; primaries seen %.3f" % m, flush=True)
    bright = f.mag[c] < FAINT
    edges = np.array([0.5, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0])
    print("split fraction:  sep     sky          drawn        model   n")
    p = split_probability(s, f.mag[c], f.mag[c] - f.mag[b], f.hlr[b], seeing)
    for lo, hi in zip(edges, edges[1:]):
        k = bright & (s >= lo) & (s < hi)
        v = {q: got[q][0][c] & got[q][0][b] for q in got}
        use = {q: k & (got[q][0][b] | got[q][0][c]) for q in got}
        e = lambda q: (v[q][use[q]].mean(), (v[q][use[q]].mean() * (1 - v[q][use[q]].mean()) / max(1, use[q].sum())) ** 0.5)
        print(f"  {lo:.1f}-{hi:.1f}   %.3f+-%.3f  %.3f+-%.3f  %.3f   %d" % (*e("sky"), *e("drawn"), p[k].mean(), k.sum()))
    for label, keep in (("companions brighter than 24.5", bright), ("all with a tenth of the light", np.ones(len(b), bool))):
        line = []
        for q in ("sky", "drawn"):
            saw = got[q][0]
            hid = share_hidden(primary, b, c, ~(saw[b] & saw[c]), keep)
            use = primary & (saw | hid)
            line.append("%s %.4f +- %.4f" % (q, hid[use].mean(), (hid[use].mean() / use.sum()) ** 0.5))
        own = primary & (host == np.arange(len(host)))
        hid = share_hidden(primary, b, c, host[c] == b, keep)
        line.append("model %.4f" % hid[own].mean())
        print("share of detections hiding a companion,", label + ":", "; ".join(line), flush=True)
    # Flux of a detection that holds a pair, over the pair's r flux and over the primary's alone, against single galaxies.
    near_any = np.zeros(len(primary), bool)
    near_any[b] = True
    for q in ("sky", "drawn"):
        saw, row, d = got[q]
        ref = f.flux
        single = primary & ~near_any & (row >= 0) & f.measured_r
        g0 = np.nanmedian(d["flux"][row[single]] / ref[single])
        k = bright & ~(saw[b] & saw[c]) & (saw[b] | saw[c]) & (s < 1.2) & f.measured_r[b] & f.measured_r[c]
        r = np.where(row[b] >= 0, row[b], row[c])[k]
        print(q, "merged pairs within 1.2 arcsec: flux over the sum %.3f, over the brighter one %.3f (single = 1; n = %d)" % (
            np.nanmedian(d["flux"][r] / (ref[b] + ref[c])[k]) / g0, np.nanmedian(d["flux"][r] / ref[b][k]) / g0, k.sum()))
    np.savez(out, b=b, c=c, s=s, model=p, host=host, seeing=seeing, mag=f.mag, hlr=f.hlr, primary=primary, sky=got["sky"][0], drawn=got["drawn"][0], psf=psf)


if __name__ == "__main__":
    main(*sys.argv[1:])
