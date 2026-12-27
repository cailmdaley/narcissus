"""Read Euclid DR1 from its public bucket, by byte ranges: listings, layering tables, and star stamps of single VIS exposures."""
from concurrent.futures import ThreadPoolExecutor
import io
import re
import threading

from astropy.io import fits
from astropy.wcs import WCS
import numpy as np
import requests

BUCKET = "https://nasa-irsa-euclid-dr1.s3.amazonaws.com/"
QUADRANT, HEADERS, HEADER = 50803200, 17280, 8640  # bytes of one quadrant with its noise and flag images, before the first, and of a header
NX, NY, HALF = 2048, 2066, 20
_local = threading.local()


def get(key, start, n):
    if not hasattr(_local, "session"):
        _local.session = requests.Session()
    for _ in range(4):
        try:
            r = _local.session.get(BUCKET + key, headers={"Range": f"bytes={start}-{start + n - 1}"}, timeout=40)
            if r.status_code in (200, 206):
                return r.content[:n]
        except requests.RequestException:
            pass
    raise OSError(f"{key} from byte {start}")


def keys(prefix):
    out, token = [], None
    while True:
        r = requests.get(BUCKET, params={"list-type": 2, "prefix": prefix, **({"continuation-token": token} if token else {})}, timeout=60)
        r.raise_for_status()
        out += re.findall(r"<Key>([^<]+)</Key>", r.text)
        token = re.search(r"<NextContinuationToken>([^<]+)<", r.text)
        if not token:
            return out
        token = token[1]


def exposure(name):
    """'OBSID-DD-E' of a single exposure's file name; E is 1 for the long exposures."""
    return name.split("SWL-DET-")[1][:11]


def quadrant(name):
    """0 to 143, the order of the quadrants in a single exposure's file, from an extension name such as '3-2.G.SCI'."""
    a, b, c = re.match(r"(\d)-(\d)\.([EFGH])", name).groups()
    return 24 * (int(a) - 1) + 4 * (int(b) - 1) + "EFGH".index(c)


def layers(tile):
    """Every quadrant in a tile's VIS mosaic: exposure, quadrant (0 to 143), seconds, and its corners on the sky (n, 4, 2), degrees.

    The corners are those of the pixel array, (-0.5, -0.5), (2047.5, -0.5), (2047.5, 2065.5), (-0.5, 2065.5)."""
    key = max((k for k in keys(f"dr1/MER/{tile}/VIS/") if "DETECTOR-LAYERING" in k), key=lambda k: k.split("_")[-2])
    r = requests.get(BUCKET + key, timeout=60)
    r.raise_for_status()
    d = fits.open(io.BytesIO(r.content))[1].data
    return dict(
        exposure=np.array([exposure(k) for k in d["CALIB_IMAGE"]]),
        quadrant=np.array([quadrant(k) for k in d["EXTNAME"]]),
        seconds=np.array(d["EXPTIME"], float),
        corners=np.degrees(np.array(d["POLYGON"], float)).reshape(-1, 4, 2),
    )


def exposure_key(name):
    """The bucket's key of a single exposure 'OBSID-DD-E', its newest version."""
    return max((k for k in keys(f"dr1/VIS_QUAD/{int(name[:6])}/") if f"SWL-DET-{name}" in k), key=lambda k: k.split("_")[-1])


def star_stamps(key, ra, dec):
    """Stamps of stars from one single exposure, 41 pixels wide, reading only the rows around each star: a dict.

    ``star`` indexes ``ra``, ``dec``; ``sci`` in ADU; ``bad`` pixels; ``x, y`` 0-based in the quadrant; ``gain`` and ``noise`` (ADU) of each star's quadrant."""
    with ThreadPoolExecutor(24) as pool:
        heads = list(pool.map(lambda q: fits.Header.fromstring(get(key, HEADERS + q * QUADRANT, HEADER).decode("latin1")), range(144)))
        jobs = []
        for q, h in enumerate(heads):
            near = np.flatnonzero(np.hypot(((ra - h["CRVAL1"] + 180) % 360 - 180) * np.cos(np.radians(h["CRVAL2"])), dec - h["CRVAL2"]) < 0.06)
            if len(near):
                x, y = WCS(h).all_world2pix(ra[near], dec[near], 0)
                inside = (x > HALF) & (x < NX - HALF - 1) & (y > HALF) & (y < NY - HALF - 1)
                jobs += [(q, *j) for j in zip(near[inside], x[inside], y[inside])]

        def cut(job):
            q, _, x, y = job
            ix, iy = round(x), round(y)
            start, n = HEADERS + q * QUADRANT + HEADER + (iy - HALF) * NX * 4, (2 * HALF + 1) * NX * 4
            part = lambda offset, kind: np.frombuffer(get(key, start + offset, n), kind).reshape(-1, NX)[:, ix - HALF : ix + HALF + 1]
            return part(0, ">f4").astype("f4"), (part(2 * 16934400, ">i4") & 1) > 0

        cuts = list(pool.map(cut, jobs))
    q = np.array([j[0] for j in jobs], int)
    of = lambda k: np.array([h[k] for h in heads], float)[q]
    return dict(
        star=np.array([j[1] for j in jobs], int), quadrant=q, x=np.array([j[2] for j in jobs]), y=np.array([j[3] for j in jobs]),
        sci=np.array([c[0] for c in cuts]).reshape(-1, 2 * HALF + 1, 2 * HALF + 1), bad=np.array([c[1] for c in cuts], bool).reshape(-1, 2 * HALF + 1, 2 * HALF + 1), gain=of("GAIN"), noise=of("RDNOISE") / of("GAIN"), seconds=float(heads[0]["EXPTIME"]),
    )
