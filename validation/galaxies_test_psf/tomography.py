"""Give each object of a tile Euclid's photometric redshift, a UNIONS-like cut, and one of UNIONS's four source bins."""
import io
import time
import urllib.parse
import urllib.request

from astropy.table import Table, vstack
import numpy as np

EDGES = (0.10, 0.38, 0.55, 0.75, 1.20)
NEFF, SIGMA = 1.62 * np.array([0.825, 0.866, 0.942, 1.446]), np.array([0.265, 0.262, 0.273, 0.277])  # v2.1.0-rc.2, per arcmin2 and per component
TAP = "https://eas.esac.esa.int/tap-server/tap/sync"


CAP = 50000  # the archive cuts a longer answer here without a word


def redshifts(ra, dec, low=0.55, high=1e9, radius=0.4):
    q = ("SELECT m.object_id, m.right_ascension, m.declination, p.phz_median FROM dr1.mer_catalogue_wide_survey AS m JOIN dr1.phz_photo_z_wide AS p ON p.object_id=m.object_id "
         f"WHERE 1=CONTAINS(POINT('ICRS',m.right_ascension,m.declination),CIRCLE('ICRS',{ra},{dec},{radius})) AND m.flux_detection_total > {low} AND m.flux_detection_total <= {high}")
    data = urllib.parse.urlencode(dict(REQUEST="doQuery", LANG="ADQL", FORMAT="csv", QUERY=q)).encode()
    for k in range(4):
        try:
            t = Table.read(io.BytesIO(urllib.request.urlopen(TAP, data, timeout=600).read()), format="ascii.csv")
            break
        except Exception as e:
            print("retry", e, flush=True)
            time.sleep(20)
    else:
        raise IOError("archive")
    if len(t) < CAP:
        return t
    middle = float(np.sqrt(low * min(high, 50 * low)))
    return vstack([redshifts(ra, dec, low, middle, radius), redshifts(ra, dec, middle, high, radius)])


def add_redshift(t):
    ra, dec = np.asarray(t["RIGHT_ASCENSION"], float), np.asarray(t["DECLINATION"], float)
    p = redshifts((ra.min() + ra.max()) / 2, (dec.min() + dec.max()) / 2)
    z = dict(zip(np.asarray(p["object_id"]).tolist(), np.asarray(p["phz_median"], float)))
    t["z"] = [z.get(i, np.nan) for i in np.asarray(t["OBJECT_ID"]).tolist()]
    return t


def r_mag(t):
    """UNIONS r: ``flux`` is the ratio of the UNIONS image to its prediction, whose flux is VIS's."""
    return 23.9 - 2.5 * np.log10(np.maximum(np.asarray(t["flux"], float) * np.asarray(t["FLUX_DETECTION_TOTAL"], float), 1e-9))


def source(t):
    """UNIONS-like source cut: a galaxy, r S/N above 10, r 20 to 24.5, and larger than about half the PSF after blurring."""
    r = r_mag(t)
    size = np.asarray(t["SERSIC_SERSIC_VIS_RADIUS"], float) * np.sqrt(np.clip(np.asarray(t["SERSIC_SERSIC_VIS_AXIS_RATIO"], float), 0.05, 1))
    s = np.asarray(t["s1_err"], float)
    return (np.asarray(t["POINT_LIKE_PROB"]) < 0.5) & (r > 20) & (r < 24.5) & (t["snr"] > 10) & (size > 0.12) & np.isfinite(s) & (s < 0.5)


def bins(t):
    return np.digitize(np.asarray(t["z"], float), EDGES) - 1  # -1 and 4 are outside


def weight(t):
    """Shape weight: intrinsic scatter 0.25 per component plus the noise."""
    return 1 / (0.25**2 + np.asarray(t["s1_err"], float) ** 2)
