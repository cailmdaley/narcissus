"""Real stars for image simulations: Gaia DR3 sources.

A simulated exposure whose stars are the sky's stars, at their positions and magnitudes,
selects PSF stars the way the data do. Gaia DR3 gives positions, proper motions,
magnitudes and colours to G ≈ 21, and keeps resolved pairs as two sources; its
``ruwe`` and ``ipd_frac_multi_peak`` mark the unresolved and marginally resolved
binaries.
"""

from __future__ import annotations

import io
import time
import urllib.error
import urllib.parse
import urllib.request

import numpy as np
import pyarrow as pa
import pyarrow.csv as pacsv

GAIA_TAP = "https://gea.esac.esa.int/tap-server/tap/sync"
GAIA_EPOCH_MJD = 57388.5  # J2016.0
GAIA_COLUMNS = (
    "source_id, ra, dec, pmra, pmdec, phot_g_mean_mag, phot_bp_mean_mag, phot_rp_mean_mag, "
    "bp_rp, ruwe, ipd_frac_multi_peak, non_single_star, classprob_dsc_combmod_star"
)
# Gaia DR3 G − r_SDSS as a polynomial in x = BP − RP (Riello et al. 2021, Table C.2; 0.0 < x < 4).
_G_MINUS_R = (-0.09837, 0.08592, 0.1907, -0.1701, 0.02263)


def fetch_gaia_dr3(
    ra_min: float, ra_max: float, dec_min: float, dec_max: float, g_max: float = 21.5, strip_deg: float = 0.25
) -> pa.Table:
    """Gaia DR3 sources in an RA/Dec box brighter than ``g_max``, from the ESA archive's TAP service.
    The synchronous service returns at most 50,000 rows, so the box is queried in Dec strips of
    ``strip_deg``; a strip that hits the cap raises."""
    parts = []
    for d0 in np.arange(dec_min, dec_max, strip_deg):
        d1 = min(d0 + strip_deg, dec_max)
        q = (
            f"SELECT {GAIA_COLUMNS} FROM gaiadr3.gaia_source "
            f"WHERE ra BETWEEN {ra_min} AND {ra_max} AND dec >= {d0} AND dec < {d1} "
            f"AND phot_g_mean_mag < {g_max}"
        )
        data = urllib.parse.urlencode(dict(REQUEST="doQuery", LANG="ADQL", FORMAT="csv", QUERY=q)).encode()
        for attempt in range(6):
            try:
                with urllib.request.urlopen(urllib.request.Request(GAIA_TAP, data=data), timeout=600) as r:
                    t = pacsv.read_csv(io.BytesIO(r.read()))
                break
            except urllib.error.HTTPError:
                if attempt == 5:
                    raise
                time.sleep(20 * (attempt + 1))
        if t.num_rows >= 50_000:
            raise RuntimeError(f"Gaia strip {d0:.2f}-{d1:.2f} hit the 50,000-row cap; use a smaller strip_deg")
        parts.append(t)
    return pa.concat_tables(parts)


def gaia_r_mag(g: np.ndarray, bp_rp: np.ndarray) -> np.ndarray:
    """SDSS r magnitude from Gaia G and BP − RP, by the G − r relation of Riello et al. (2021). Sources without
    a colour take the median relation at BP − RP = 1."""
    x = np.where(np.isfinite(bp_rp), np.clip(bp_rp, 0.0, 4.0), 1.0)
    g_minus_r = sum(c * x**i for i, c in enumerate(_G_MINUS_R))
    return np.asarray(g, float) - g_minus_r


def propagate(ra, dec, pmra, pmdec, mjd):
    """Positions at ``mjd`` from Gaia's J2016.0 positions and proper motions (mas/yr; missing as 0)."""
    dt = (mjd - GAIA_EPOCH_MJD) / 365.25
    pmra = np.nan_to_num(np.asarray(pmra, float))
    pmdec = np.nan_to_num(np.asarray(pmdec, float))
    dec2 = np.asarray(dec, float) + pmdec * dt / 3.6e6
    ra2 = np.asarray(ra, float) + pmra * dt / 3.6e6 / np.cos(np.radians(dec2))
    return ra2, dec2
