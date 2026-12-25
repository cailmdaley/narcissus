"""The VIS PSF with its wings: the archive's stamps end at 1.05" and leave out 3% of a star's light."""
import numpy as np
from scipy.ndimage import shift
from scipy.spatial import cKDTree


def centroid(s, sigma=2.0, steps=10):
    """Center of a star about the middle pixel, with a Gaussian weight that follows it."""
    half = s.shape[0] // 2
    yy, xx = np.mgrid[-half : half + 1, -half : half + 1]
    cx = cy = 0.0
    for _ in range(steps):
        w = s * np.exp(-0.5 * ((xx - cx) ** 2 + (yy - cy) ** 2) / sigma**2)
        cx, cy = cx + 2 * ((w * xx).sum() / w.sum() - cx), cy + 2 * ((w * yy).sum() / w.sum() - cy)
    return cx, cy


def star_rows(c, xy, lo=18.7, hi=21.0, clear=60, share=0.01):
    """Stars with no neighbour above ``share`` of their flux within ``clear`` pixels."""
    f, total = np.array(c["FLUX_VIS_PSF"]), np.array(c["FLUX_DETECTION_TOTAL"])
    mag, tree = 23.9 - 2.5 * np.log10(np.maximum(f, 1e-9)), cKDTree(xy)
    pick = np.flatnonzero((np.array(c["POINT_LIKE_PROB"]) > 0.9) & (mag > lo) & (mag < hi) & (np.array(c["SPURIOUS_FLAG"]) == 0))
    return np.array([i for i in pick if not any(total[j] > share * f[i] for j in tree.query_ball_point(xy[i], clear) if j != i)])


def vis_psf_stack(V, c, side=81):
    """Clipped mean of recentered stars, beyond 1.5" averaged around rings, unit sum."""
    xy = np.column_stack(V.pixel(c["RIGHT_ASCENSION"], c["DECLINATION"]))
    r = np.hypot(*np.mgrid[-50:51, -50:51])
    stars = []
    for i in star_rows(c, xy):
        s, _ = V.cut(*xy[i], 101)
        if s is None or not np.isfinite(s).all():
            continue
        cx, cy = centroid(s)
        s = shift(s, (-cy, -cx), order=5)
        s -= np.median(s[r > 45])
        stars.append(s / s[r <= 10].sum())
    stars = np.array(stars)
    middle = np.median(stars, 0)
    spread = 1.4826 * np.median(np.abs(stars - middle), 0)
    keep = np.abs(stars - middle) < 4 * spread + 1e-9
    m = (stars * keep).sum(0) / keep.sum(0)
    ring = np.rint(r).astype(int)
    rings = np.bincount(ring.ravel(), m.ravel()) / np.bincount(ring.ravel())
    m = np.where(r > 15, rings[ring], m)
    h = side // 2
    m = m[50 - h : 51 + h, 50 - h : 51 + h] * (r[50 - h : 51 + h, 50 - h : 51 + h] <= h)
    print(len(stars), "stars in the VIS PSF")
    return m / m.sum()
