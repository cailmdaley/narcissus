"""Galactic foreground templates and extinction coefficients as HEALPix maps.

Foregrounds modulate what a survey detects independently of the
cosmological signal: dust dims and reddens galaxies, stars blend with them
and are mistaken for them, and the neutral hydrogen column traces the same
interstellar medium as dust. This module turns the public all-sky maps of
these quantities into HEALPix arrays at a requested resolution, and computes
the per-band extinction coefficients `R_b = A_b / E(B-V)` that convert a
reddening map into a magnitude of extinction.

Nothing is vendored: every reader takes the path of a public file whose
download is documented in `docs/tools/skymaps.md`.

- `fitzpatrick99` and `extinction_coefficient`: the Fitzpatrick (1999)
  extinction curve and its bandpass average, in JAX and differentiable in
  `R_V`.
- `sfd_ebv`: Schlegel, Finkbeiner & Davis (1998) reddening from the original
  polar ZEA maps, interpolated at arbitrary positions.
- `pixel_average`: any point-evaluated template averaged over HEALPix pixels.
- `read_healpix_template`: CSFD, Planck dust, HI4PI and other templates
  already distributed as HEALPix maps, brought to a requested `nside`.
- `star_density`: stellar surface density from star positions, and
  `gaia_star_density` from HEALPix-binned Gaia counts.
"""

from __future__ import annotations

from collections.abc import Callable
import hpgeom as hpg
import jax
import jax.numpy as jnp
import numpy as np

__all__ = [
    "fitzpatrick99",
    "extinction_coefficient",
    "sfd_ebv",
    "pixel_average",
    "read_healpix_template",
    "star_density",
    "gaia_star_density",
]

_SFD_A1UM_PER_EBV = (0.574 - 0.527 / 3.1) * 3.315 / 1.015
"""`A(1 micron) / E(B-V)_SFD` of the law SFD assumed: the O'Donnell (1994) / Cardelli et al. (1989)
curve at `R_V = 3.1`, `A(1 um) / A_V = 0.574 - 0.527 / 3.1`, times `A_V / E(B-V)_SFD = 3.315 / 1.015`.
SFD normalised reddening to the Landolt `B - V` colour of elliptical galaxies, for which their
Table 6 gives `A / E(B-V) = 3.315` and `A / A_V = 1.015` in Landolt V. The product is 1.3194."""

_F99_X0 = 4.596
_F99_GAMMA = 0.99
_F99_C3 = 3.23
_F99_C4 = 0.41
_F99_KNOTS = 1.0e4 / np.array([np.inf, 26500.0, 12200.0, 6000.0, 5470.0, 4670.0, 4110.0, 2700.0, 2600.0])


# @sc [decision:galaxies_and_survey.galactic_extinction_law]
def fitzpatrick99(wavelength: float | np.ndarray | jax.Array, *, r_v: float | jax.Array = 3.1) -> jax.Array:
    """Fitzpatrick (1999) extinction curve `A(lambda) / E(B-V)`.

    Ultraviolet (`lambda < 2700` Angstrom): the Fitzpatrick & Massa (1990)
    parametrisation with `c2 = -0.824 + 4.717 / R_V` and `c1 = 2.030 - 3.007 c2`.
    Optical and infrared: a natural cubic spline in inverse wavelength through
    the `R_V`-dependent anchor points of Fitzpatrick (1999, Table 3), anchored
    at zero extinction at infinite wavelength. Differentiable in `wavelength`
    and `r_v`.

    Parameters
    ----------
    wavelength
        Wavelength in Angstrom, valid from 1000 to 33,333 (`1/lambda` from 0.3 to 10 micron^-1).
    r_v
        Ratio of total to selective extinction `A_V / E(B-V)`.

    Returns
    -------
    jax.Array
        `A(lambda) / E(B-V)`, the shape of `wavelength`.
    """
    x = 1.0e4 / jnp.asarray(wavelength, dtype=float)
    r_v = jnp.asarray(r_v, dtype=float)
    c2 = -0.824 + 4.717 / r_v
    c1 = 2.030 - 3.007 * c2

    def uv(xx):
        drude = xx**2 / ((xx**2 - _F99_X0**2) ** 2 + (xx * _F99_GAMMA) ** 2)
        y = xx - 5.9
        far = jnp.where(xx >= 5.9, 0.5392 * y**2 + 0.05644 * y**3, 0.0)
        return c1 + c2 * xx + _F99_C3 * drude + _F99_C4 * far + r_v

    knots = jnp.asarray(_F99_KNOTS)
    anchors = jnp.stack(
        [
            jnp.zeros_like(r_v),
            0.26469 * r_v / 3.1,
            0.82925 * r_v / 3.1,
            -0.422809 + 1.00270 * r_v + 2.13572e-4 * r_v**2,
            -5.13540e-2 + 1.00216 * r_v - 7.35778e-5 * r_v**2,
            0.700127 + 1.00184 * r_v - 3.32598e-5 * r_v**2,
            1.19456 + 1.01707 * r_v - 5.46959e-3 * r_v**2 + 7.97809e-4 * r_v**3 - 4.45636e-5 * r_v**4,
            uv(knots[7]),
            uv(knots[8]),
        ]
    )
    optical = _natural_cubic_spline(knots, anchors, x)
    return jnp.where(x >= knots[7], uv(x), optical)


# @sc [decision:galaxies_and_survey.galactic_extinction_law]
def extinction_coefficient(
    wavelength: np.ndarray | jax.Array,
    throughput: np.ndarray | jax.Array,
    *,
    sed: np.ndarray | jax.Array | None = None,
    r_v: float | jax.Array = 3.1,
    ebv_sfd: float = 0.0,
    normalization: float = 0.78,
) -> jax.Array:
    """Band extinction coefficient `R_b = A_b / E(B-V)_SFD`, by the recipe of Schlafly & Finkbeiner (2011).

    SF11 (appendix) compute

    `A_b = -2.5 log10[ int W S 10^(-0.4 A(lambda) dm_1um) / int W S ]`

    with `W` the system throughput, `S` the source spectrum in photons per
    unit wavelength, `A(lambda)` the Fitzpatrick (1999) curve normalised to
    1 at 1 micron, and `dm_1um = N x 1.3194 x E(B-V)_SFD`: `N` times the
    1-micron extinction per unit SFD reddening that the SFD map itself
    assumed (the O'Donnell 1994 law at `R_V = 3.1`, with SFD's reddening
    normalised to the colours of elliptical galaxies; see `_SFD_A1UM_PER_EBV`).
    Their `N = 0.78` is the default. At `ebv_sfd = 0` the coefficient is the
    small-reddening limit, the `W S`-weighted mean of `A(lambda)` times `N x 1.3194`.
    Differentiable in all array arguments.

    Parameters
    ----------
    wavelength
        Wavelength grid in Angstrom, shape `(L,)`.
    throughput
        Total system throughput (photon response) on that grid, shape `(L,)`.
    sed
        Source flux density per unit wavelength, `f_lambda`, on the grid,
        shape `(L,)`; flat when omitted. SF11 used a 7000 K, `log g = 4.5`,
        `[M/H] = -1` model atmosphere.
    r_v
        `R_V` of the Fitzpatrick (1999) curve.
    ebv_sfd
        SFD reddening at which the coefficient is evaluated, mag.
    normalization
        SF11's `N`.

    Returns
    -------
    jax.Array
        Scalar `R_b`.
    """
    lam = jnp.asarray(wavelength, dtype=float)
    w = jnp.asarray(throughput, dtype=float) * lam  # photons per unit wavelength for f_lambda
    if sed is not None:
        w = w * jnp.asarray(sed, dtype=float)
    shape = fitzpatrick99(lam, r_v=r_v) / fitzpatrick99(jnp.asarray(1.0e4), r_v=r_v)
    a_1um = normalization * _SFD_A1UM_PER_EBV
    if ebv_sfd == 0.0:
        return a_1um * jnp.trapezoid(w * shape, lam) / jnp.trapezoid(w, lam)
    att = jnp.trapezoid(w * 10.0 ** (-0.4 * a_1um * ebv_sfd * shape), lam) / jnp.trapezoid(w, lam)
    return -2.5 * jnp.log10(att) / ebv_sfd


def sfd_ebv(
    ra: np.ndarray,
    dec: np.ndarray,
    *,
    ngp: str,
    sgp: str,
) -> np.ndarray:
    """Schlegel, Finkbeiner & Davis (1998) reddening `E(B-V)_SFD` at sky positions.

    Reads the two 4096 x 4096 Lambert zenithal-equal-area (ZEA) hemisphere maps
    (`SFD_dust_4096_ngp.fits`, `SFD_dust_4096_sgp.fits`) and interpolates them
    bilinearly, as the SFD reference code `dust_getval` does.

    Parameters
    ----------
    ra, dec
        ICRS positions in degrees, shape `(N,)`.
    ngp, sgp
        Paths of the northern and southern Galactic hemisphere maps.

    Returns
    -------
    np.ndarray
        `E(B-V)_SFD` in magnitudes, shape `(N,)`.
    """
    from astropy.coordinates import SkyCoord
    from astropy.io import fits
    from astropy.wcs import WCS
    from scipy.ndimage import map_coordinates

    gal = SkyCoord(ra=np.asarray(ra), dec=np.asarray(dec), unit="deg").galactic
    l, b = gal.l.deg, gal.b.deg
    out = np.empty(l.shape)
    for path, hemisphere in ((ngp, b >= 0.0), (sgp, b < 0.0)):
        with fits.open(path) as hdul:
            image = hdul[0].data.astype(np.float64)
            wcs = WCS(hdul[0].header)
        x, y = wcs.wcs_world2pix(l[hemisphere], b[hemisphere], 0)
        out[hemisphere] = map_coordinates(image, [y, x], order=1, mode="nearest")
    return out


def pixel_average(
    evaluate: Callable[[np.ndarray, np.ndarray], np.ndarray],
    nside: int,
    *,
    oversample: int = 4,
    pixels: np.ndarray | None = None,
    nest: bool = False,
) -> np.ndarray:
    """Average a point-evaluated template over HEALPix pixels.

    Evaluates `evaluate(ra, dec)` at the centres of the `oversample^2`
    sub-pixels of each pixel (at `nside * oversample`) and averages them,
    so the map is the template convolved with the pixel, not sampled at
    pixel centres.

    Parameters
    ----------
    evaluate
        Function of `(ra, dec)` in degrees returning values of the same shape.
    nside
        Output resolution.
    oversample
        Sub-pixels per pixel side; a power of two.
    pixels
        Pixels to evaluate (in the ordering set by `nest`); all when omitted.
    nest
        Ordering of `pixels` and of the output.

    Returns
    -------
    np.ndarray
        Shape `(len(pixels),)`, or `(12 nside^2,)` when `pixels` is omitted.
    """
    pix = np.arange(12 * nside * nside) if pixels is None else np.asarray(pixels)
    pix_nest = pix if nest else hpg.ring_to_nest(nside, pix)
    n_sub = oversample * oversample
    sub = (pix_nest[:, None] * n_sub + np.arange(n_sub)[None, :]).ravel()
    ra, dec = hpg.pixel_to_angle(nside * oversample, sub, nest=True)
    return np.asarray(evaluate(ra, dec)).reshape(-1, n_sub).mean(axis=1)


def read_healpix_template(
    path: str,
    *,
    nside: int,
    field: int | str = 0,
    hdu: int = 1,
    nest: bool = False,
    coord: str = "C",
) -> np.ndarray:
    """Read a HEALPix template and bring it to `nside` in equatorial coordinates.

    Reads one column of a HEALPix FITS table (any ordering, as declared by its
    `ORDERING` keyword), rotates it from Galactic to equatorial coordinates if
    its `COORDSYS` says so and `coord="C"`, and changes resolution: by area
    averaging when degrading, and by bilinear interpolation of the input map
    when upgrading. Pixels marked `UNSEEN` in the input are excluded from
    averages.

    Parameters
    ----------
    path
        HEALPix FITS file: the corrected SFD map (CSFD), Planck dust, HI4PI,
        or any other.
    nside
        Output resolution.
    field
        Column index or name.
    hdu
        Extension holding the table.
    nest
        Output ordering.
    coord
        Output frame, `"C"` (equatorial) or `"G"` (Galactic).

    Returns
    -------
    np.ndarray
        Shape `(12 nside^2,)`.
    """
    import fitsio

    with fitsio.FITS(path) as f:
        header = f[hdu].read_header()
        data = f[hdu].read(columns=[field] if isinstance(field, str) else None)
    values = data[field] if isinstance(field, str) else data[data.dtype.names[field]]
    values = np.asarray(values, dtype=np.float64).ravel()
    nside_in = hpg.npixel_to_nside(values.size)
    in_nest = str(header.get("ORDERING", "RING")).strip().upper().startswith("NEST")
    in_frame = str(header.get("COORDSYS", "G")).strip().upper()[:1]
    in_frame = "G" if in_frame == "G" else "C"

    def evaluate(ra, dec):
        if in_frame != coord:
            from astropy.coordinates import SkyCoord

            c = SkyCoord(ra, dec, unit="deg", frame="icrs" if coord == "C" else "galactic")
            c = c.galactic if in_frame == "G" else c.icrs
            lon, lat = (c.l.deg, c.b.deg) if in_frame == "G" else (c.ra.deg, c.dec.deg)
        else:
            lon, lat = ra, dec
        pix, w = hpg.get_interpolation_weights(nside_in, lon, lat, nest=in_nest)
        v = values[pix]
        good = v > -1.0e30
        return np.sum(np.where(good, v * w, 0.0), axis=1) / np.sum(np.where(good, w, 0.0), axis=1)

    if nside >= nside_in:
        return pixel_average(evaluate, nside, oversample=1, nest=nest)
    return pixel_average(evaluate, nside, oversample=nside_in // nside, nest=nest)


def star_density(
    ra: np.ndarray,
    dec: np.ndarray,
    *,
    nside: int,
    nest: bool = False,
) -> np.ndarray:
    """Surface density of stars per square degree on a HEALPix grid.

    Parameters
    ----------
    ra, dec
        Star positions in degrees, shape `(N,)`.
    nside
        Output resolution.
    nest
        Output ordering.

    Returns
    -------
    np.ndarray
        Stars per deg^2, shape `(12 nside^2,)`.
    """
    pix = hpg.angle_to_pixel(nside, np.asarray(ra), np.asarray(dec), nest=nest)
    counts = np.bincount(pix, minlength=12 * nside * nside)
    return counts / hpg.nside_to_pixel_area(nside, degrees=True)


def gaia_star_density(
    healpix: np.ndarray,
    counts: np.ndarray,
    *,
    level: int,
    nside: int,
    nest: bool = False,
) -> np.ndarray:
    """Stellar surface density from Gaia counts binned by HEALPix index.

    Gaia `source_id` encodes the NEST HEALPix index of a source at level 12
    (`source_id // 2**35`), so the Gaia archive can bin the whole catalogue
    server-side with `GAIA_HEALPIX_INDEX(level, source_id)`; the query is in
    `docs/tools/skymaps.md`. This function maps those counts onto `nside`.

    Parameters
    ----------
    healpix
        NEST pixel indices at `level` (`nside_in = 2**level`), shape `(M,)`.
    counts
        Number of stars in each, shape `(M,)`.
    level
        HEALPix level of `healpix`.
    nside
        Output resolution, at most `2**level`.
    nest
        Output ordering.

    Returns
    -------
    np.ndarray
        Stars per deg^2, shape `(12 nside^2,)`.
    """
    shift = 2 * (level - (int(nside).bit_length() - 1))
    parent = np.asarray(healpix, dtype=np.int64) >> shift
    dens = np.bincount(parent, weights=counts, minlength=12 * nside * nside)
    dens = dens / hpg.nside_to_pixel_area(nside, degrees=True)
    return dens if nest else dens[hpg.ring_to_nest(nside, np.arange(dens.size))]


def _natural_cubic_spline(xk: jax.Array, yk: jax.Array, x: jax.Array) -> jax.Array:
    """Natural cubic spline through `(xk, yk)` evaluated at `x` (extrapolating linearly)."""
    h = jnp.diff(xk)
    n = xk.shape[0]
    rhs = 6.0 * (jnp.diff(yk[1:]) / h[1:] - jnp.diff(yk[:-1]) / h[:-1])
    a = jnp.diag(2.0 * (h[:-1] + h[1:])) + jnp.diag(h[1:-1], 1) + jnp.diag(h[1:-1], -1)
    m = jnp.concatenate([jnp.zeros(1), jnp.linalg.solve(a, rhs), jnp.zeros(1)])
    i = jnp.clip(jnp.searchsorted(xk, x) - 1, 0, n - 2)
    t0 = xk[i + 1] - x
    t1 = x - xk[i]
    return (
        m[i] * t0**3 / (6.0 * h[i])
        + m[i + 1] * t1**3 / (6.0 * h[i])
        + (yk[i] / h[i] - m[i] * h[i] / 6.0) * t0
        + (yk[i + 1] / h[i] - m[i + 1] * h[i] / 6.0) * t1
    )

