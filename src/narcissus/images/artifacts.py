"""Opt-in sky and optical artifacts for five-band UNIONS image simulations.

Plain functions for four effects not drawn by default in the fiducial calibration pairs:
- `asteroids_in_exposure`: main-belt asteroids that move through the MegaCam `r` exposures of a night.
- `asteroid_trails`: the east-west trails that asteroids leave in single-visit Subaru `g`/`z` coadds.
- `subaru_bright_star_ghosts`: concentric HSC optical reflection rings around very bright stars (`mag < 10.5`).
- `cirrus_field`: diffuse filamentary optical scattered light from Milky Way dust, scaled by local `E(B-V)`.
- `perturb_ebv`: true dust `E(B-V)` that differs from the SFD98 map used for dereddening, by one draw per block.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from astropy.wcs import WCS
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.special import erf

__all__ = [
    "ASTEROID_DENSITY_DEG2",
    "ASTEROID_DENSITY_LAT_DEG",
    "ASTEROID_ECLIPTIC_RATE_DEG2",
    "ASTEROID_LAT_SCALE_DEG",
    "CIRRUS_BAND_COLORS",
    "CIRRUS_SB_R_AT_EBV01",
    "DUST_MISMATCH_FLOOR_RMS",
    "DUST_MISMATCH_FRAC_RMS",
    "SUBARU_GHOST_RINGS",
    "asteroid_trails",
    "asteroids_in_exposure",
    "cirrus_field",
    "ecliptic_latitude_deg",
    "perturb_ebv",
    "sample_cirrus_wcs",
    "subaru_bright_star_ghosts",
]

_OBLIQUITY_RAD = np.radians(23.4392911)
# Asteroids of 17 < r < 24.5 in one MegaCam exposure [deg^-2] at 10 degrees from the ecliptic, and the scale of their
# decline with latitude [deg]. SkyBoT lists 12.5 known ones per square degree with V < 21 at 10.7 degrees, 5.1 at 17, 2.4 at
# 24.5 and 0.6 at 33 (21 fields of the survey); the faint end extrapolates them with dN/dm ~ 10^(slope * m).
ASTEROID_DENSITY_DEG2 = 230.0
ASTEROID_DENSITY_LAT_DEG = 7.5
ASTEROID_DENSITY_MAG = (17.0, 24.5)
ASTEROID_DENSITY_SLOPE = 0.33
ASTEROID_BOX_DEG = 2.0  # half-width of the patch that a night's asteroids are drawn on
ASTEROID_SPEED_ARCSEC_HR = (20.0, 40.0)
# Asteroid trails that survive in a Subaru coadd [deg^-2] at the ecliptic, and the scale of their decline with latitude [deg].
ASTEROID_ECLIPTIC_RATE_DEG2 = 7.5
ASTEROID_LAT_SCALE_DEG = 12.0
ASTEROID_MAG_RANGE = (19.5, 24.5)
ASTEROID_MAG_SLOPE = 0.45

# Concentric HSC bright-star optical reflection rings calibrated on real WISHES z tile 288.290:
# (radius [px], rim_sigma [px], rim_amp [flux^-1 px^-1]).
SUBARU_GHOST_RINGS = (
    (750.0, 90.0, 1.2e-9),
    (1380.0, 80.0, 8.0e-10),
    (1750.0, 50.0, 2.0e-9),
)
SUBARU_GHOST_PLATEAU_RADIUS = 1750.0
SUBARU_GHOST_PLATEAU_AMP = 2.2e-10  # [flux^-1 px^-1] inside outer ring
SUBARU_GHOST_MIN_FLUX = 3.0e6  # ~mag 10.8 at ZP = 27.0

# Optical Galactic cirrus surface brightness [mag/arcsec^2] in r at E(B-V) = 0.10 (Ienaka+2013, Roman+2020, UNIONS IFN).
CIRRUS_SB_R_AT_EBV01 = 27.0
CIRRUS_BAND_COLORS = {"u": 1.10, "g": 0.55, "r": 0.0, "i": -0.30, "z": -0.45, "z2": -0.45}

# Error of the SFD98 map: a relative one, and an offset [mag]. Together 6 mmag over the survey, where DESI's stars in g-r and
# in r-z agree on 6.3 mmag between 1 and 3 degrees apart, falling to 1/e of that variance at 16 degrees.
DUST_MISMATCH_FRAC_RMS = 0.15
DUST_MISMATCH_FLOOR_RMS = 0.004


def ecliptic_latitude_deg(ra_deg: float | np.ndarray, dec_deg: float | np.ndarray) -> np.ndarray | float:
    """Ecliptic latitude ``beta`` [deg] from J2000 equatorial ``(ra_deg, dec_deg)``."""
    ra = np.radians(ra_deg)
    dec = np.radians(dec_deg)
    sin_b = np.sin(dec) * np.cos(_OBLIQUITY_RAD) - np.cos(dec) * np.sin(_OBLIQUITY_RAD) * np.sin(ra)
    out = np.degrees(np.arcsin(np.clip(sin_b, -1.0, 1.0)))
    return float(out) if np.ndim(out) == 0 else out


def asteroids_in_exposure(
    wcs: WCS,
    shape: tuple[int, int],
    mjd: float,
    exptime: float,
    plane: WCS,
    seed: Sequence[int],
    *,
    rate_scale: float = 1.0,
    margin: float = 40.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Main-belt asteroids on one chip, as rows of point sources ``(x, y, mag)`` along their paths while the shutter is open.

    A night (whole ``mjd``) has one population around the block's tangent ``plane`` (x toward West, y toward North, in
    degrees), so an asteroid moves from one exposure of the night to the next. All drift West along the ecliptic, as they do
    near opposition, with 15 degrees of scatter in direction. Pixel positions are 1-based; each row's flux adds up to the
    asteroid's magnitude.
    """
    ra0, dec0 = (float(v) for v in plane.wcs.crval)
    night = int(mjd)
    rng = np.random.default_rng([*seed, night])
    density = ASTEROID_DENSITY_DEG2 * np.exp((10.0 - abs(ecliptic_latitude_deg(ra0, dec0))) / ASTEROID_DENSITY_LAT_DEG)
    n = int(rng.poisson(rate_scale * density * (2 * ASTEROID_BOX_DEG) ** 2))
    u, v = rng.uniform(-ASTEROID_BOX_DEG, ASTEROID_BOX_DEG, (2, n))
    lo, hi = ASTEROID_DENSITY_MAG
    k = ASTEROID_DENSITY_SLOPE * np.log(10.0)
    mag = lo + np.log1p(rng.uniform(0.0, 1.0, n) * np.expm1(k * (hi - lo))) / k
    speed = rng.uniform(*ASTEROID_SPEED_ARCSEC_HR, n) / 3600.0  # degrees per hour
    # Direction of the ecliptic on the plane, from the gradient of the ecliptic latitude, which points to the ecliptic's pole.
    step = 0.01
    north = ecliptic_latitude_deg(ra0, dec0 + step) - ecliptic_latitude_deg(ra0, dec0 - step)
    west = ecliptic_latitude_deg(ra0 - step / np.cos(np.radians(dec0)), dec0) - ecliptic_latitude_deg(
        ra0 + step / np.cos(np.radians(dec0)), dec0
    )
    angle = np.arctan2(-west, north) + np.radians(rng.normal(0.0, 15.0, n))
    steps = max(1, int(np.ceil(ASTEROID_SPEED_ARCSEC_HR[1] * exptime / 3600.0 / 0.1857)))
    hours = 24.0 * (mjd - night - 0.4) + (np.arange(steps) + 0.5) / steps * exptime / 3600.0
    x = u[:, None] + (speed * np.cos(angle))[:, None] * hours
    y = v[:, None] + (speed * np.sin(angle))[:, None] * hours
    px, py = wcs.all_world2pix(plane.all_pix2world(np.stack([x.ravel(), y.ravel()], 1), 0), 1, quiet=True).T
    ny, nx = shape
    on = (px > -margin) & (px < nx + margin) & (py > -margin) & (py < ny + margin)
    return px[on], py[on], np.repeat(mag + 2.5 * np.log10(steps), steps)[on]


def _draw_trailed_source(
    out: np.ndarray,
    x0: float,
    y0: float,
    length: float,
    theta: float,
    sigma: float,
    flux: float,
) -> None:
    """Add a PSF-convolved uniform line segment of total ``flux`` centred at ``(x0, y0)``."""
    ny, nx = out.shape
    half_l = 0.5 * max(float(length), 0.0)
    cos_t, sin_t = float(np.cos(theta)), float(np.sin(theta))
    pad = int(np.ceil(half_l + 5.0 * sigma)) + 1
    ix0, ix1 = max(0, int(np.floor(x0)) - pad), min(nx, int(np.ceil(x0)) + pad + 1)
    iy0, iy1 = max(0, int(np.floor(y0)) - pad), min(ny, int(np.ceil(y0)) + pad + 1)
    if ix0 >= ix1 or iy0 >= iy1:
        return
    dx = np.arange(ix0, ix1, dtype=np.float64)[None, :] - x0
    dy = np.arange(iy0, iy1, dtype=np.float64)[:, None] - y0
    along = dx * cos_t + dy * sin_t
    across = -dx * sin_t + dy * cos_t
    inv_s = 1.0 / max(float(sigma), 0.5)
    perp = np.exp(-0.5 * (across * inv_s) ** 2) / (np.sqrt(2.0 * np.pi) * sigma)
    if half_l < 1e-3:
        prof = perp * np.exp(-0.5 * (along * inv_s) ** 2) / (np.sqrt(2.0 * np.pi) * sigma)
    else:
        s2 = np.sqrt(2.0) * sigma
        para = 0.5 * (erf((along + half_l) / s2) - erf((along - half_l) / s2)) / (2.0 * half_l)
        prof = perp * para
    out[iy0:iy1, ix0:ix1] += (flux * prof).astype(np.float32)


def asteroid_trails(
    shape: tuple[int, int],
    zp: float,
    exptime: float,
    ra_deg: float,
    dec_deg: float,
    rng: np.random.Generator,
    *,
    psf_sigma_px: float = 1.9,
    rate_scale: float = 1.0,
    east_west: bool = False,
    pixel_scale: float = 0.1857,
) -> np.ndarray | float:
    """Trails of main-belt asteroids [ADU] on one Subaru coadd tile.

    Returns ``0.0`` when no asteroid lands in ``shape``. Sky density declines exponentially with
    ecliptic latitude ``|beta|``. Magnitudes follow ``10^(0.45 m)`` on ``[19.5, 24.5]`` and apparent
    speeds are uniform in ``20–40 arcsec/hr``. When ``east_west=True`` (north-up Subaru coadds),
    trails align within ``+-12 deg`` of the horizontal (east-west) axis.
    """
    if rate_scale <= 0.0 or exptime <= 0.0:
        return 0.0
    ny, nx = shape
    area_deg2 = (ny * nx) * (pixel_scale / 3600.0) ** 2
    beta = abs(float(ecliptic_latitude_deg(ra_deg, dec_deg)))
    mean_n = ASTEROID_ECLIPTIC_RATE_DEG2 * np.exp(-beta / ASTEROID_LAT_SCALE_DEG) * area_deg2 * float(rate_scale)
    n = int(rng.poisson(mean_n))
    if n == 0:
        return 0.0
    m_lo, m_hi = ASTEROID_MAG_RANGE
    k = ASTEROID_MAG_SLOPE * np.log(10.0)
    u = rng.uniform(0.0, 1.0, n)
    mags = m_lo + np.log1p(u * np.expm1(k * (m_hi - m_lo))) / k
    fluxes = np.power(10.0, -0.4 * (mags - float(zp)))
    speeds = rng.uniform(*ASTEROID_SPEED_ARCSEC_HR, n) / 3600.0  # arcsec/s
    lengths = speeds * float(exptime) / float(pixel_scale)  # pixels
    xs = rng.uniform(0.0, nx, n)
    ys = rng.uniform(0.0, ny, n)
    if east_west:
        thetas = np.radians(rng.normal(0.0, 10.0, n))
    else:
        # Ecliptic PA in equatorial frame plus main-belt inclination scatter (~15 deg).
        thetas = np.radians(rng.normal(0.0, 15.0, n))
    out = np.zeros((ny, nx), dtype=np.float32)
    for x0, y0, length, theta, flux in zip(xs, ys, lengths, thetas, fluxes):
        _draw_trailed_source(out, float(x0), float(y0), float(length), float(theta), psf_sigma_px, float(flux))
    return out


def subaru_bright_star_ghosts(
    shape: tuple[int, int],
    x: np.ndarray,
    y: np.ndarray,
    flux: np.ndarray,
    rng: np.random.Generator | None = None,
    *,
    min_flux: float = SUBARU_GHOST_MIN_FLUX,
) -> np.ndarray:
    """Concentric HSC optical reflection ghosts [ADU] around very bright stars (``mag < ~10.8``).

    Matches the three-ring profile (radii 2.3', 4.3', 5.4') measured on real WISHES ``z`` tiles.
    Includes stars off the tile edge whose rings overlap ``shape``.
    """
    ny, nx = shape
    out = np.zeros((ny, nx), dtype=np.float32)
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    flux = np.asarray(flux, dtype=np.float64)
    max_r = SUBARU_GHOST_PLATEAU_RADIUS + 200.0
    keep = (
        (flux >= float(min_flux))
        & (x > -max_r)
        & (x < nx + max_r)
        & (y > -max_r)
        & (y < ny + max_r)
    )
    if not np.any(keep):
        return out
    gen = rng if rng is not None else np.random.default_rng(0)
    for sx, sy, fl in zip(x[keep], y[keep], flux[keep]):
        # Slight multi-visit dither offset of the reflection center relative to the star.
        gx = sx + float(gen.normal(0.0, 25.0))
        gy = sy + float(gen.normal(0.0, 25.0))
        phi0 = float(gen.uniform(0.0, 2.0 * np.pi))
        ix0, ix1 = max(0, int(np.floor(gx - max_r))), min(nx, int(np.ceil(gx + max_r)))
        iy0, iy1 = max(0, int(np.floor(gy - max_r))), min(ny, int(np.ceil(gy + max_r)))
        if ix0 >= ix1 or iy0 >= iy1:
            continue
        # Evaluate smooth ghost rings on a 4-pixel grid (~0.74") and upsample linearly.
        step = 4
        xs = np.arange(ix0, ix1 + step, step, dtype=np.float32)
        ys = np.arange(iy0, iy1 + step, step, dtype=np.float32)
        dx = (xs - np.float32(gx))[None, :]
        dy = (ys - np.float32(gy))[:, None]
        r = np.hypot(dx, dy)
        prof = np.zeros_like(r, dtype=np.float32)
        for radius, width, amp in SUBARU_GHOST_RINGS:
            dr = (r - np.float32(radius)) / np.float32(width)
            prof += np.float32(amp) * np.exp(-np.float32(0.5) * dr * dr)
        edge = np.float32(1.0) / (
            np.float32(1.0) + np.exp(np.clip((r - np.float32(SUBARU_GHOST_PLATEAU_RADIUS)) / np.float32(35.0), -20.0, 20.0))
        )
        prof += np.float32(SUBARU_GHOST_PLATEAU_AMP) * edge
        core_cut = np.clip((r - np.float32(100.0)) / np.float32(40.0), np.float32(0.0), np.float32(1.0))
        ang = np.arctan2(dy, dx)
        az = (
            np.float32(1.0)
            + np.float32(0.25) * np.cos(ang + np.float32(phi0))
            - np.float32(0.30) * np.exp(-np.float32(30.0) * np.sin(np.float32(2.0) * ang) ** 2)
        )
        coarse = np.where(r <= np.float32(max_r), np.float32(fl) * prof * core_cut * np.maximum(az, np.float32(0.1)), np.float32(0.0))
        yy = np.arange(iy1 - iy0, dtype=np.float32) / np.float32(step)
        xx = np.arange(ix1 - ix0, dtype=np.float32) / np.float32(step)
        y0 = np.clip(np.floor(yy).astype(np.intp), 0, len(ys) - 2)
        x0 = np.clip(np.floor(xx).astype(np.intp), 0, len(xs) - 2)
        wy = (yy - y0)[:, None]
        wx = (xx - x0)[None, :]
        top = (np.float32(1.0) - wx) * coarse[y0][:, x0] + wx * coarse[y0][:, x0 + 1]
        bot = (np.float32(1.0) - wx) * coarse[y0 + 1][:, x0] + wx * coarse[y0 + 1][:, x0 + 1]
        out[iy0:iy1, ix0:ix1] += (np.float32(1.0) - wy) * top + wy * bot
    return out


def cirrus_field(
    shape: tuple[int, int],
    ebv_mean: float,
    band: str,
    zp: float,
    rng: np.random.Generator,
    *,
    pixel_scale: float = 0.1857,
    grid_step: int = 10,
    high_pass_arcmin: float = 0.0,
) -> np.ndarray:
    """Filamentary Milky Way cirrus scattered light [ADU/pixel] on ``shape``.

    Generates a power-law (``P(k) ~ k^-2.9``) log-normal filamentary field on a coarse grid
    (``grid_step`` pixels) whose mean surface brightness scales linearly with ``ebv_mean``
    (``27.0 mag/arcsec^2`` in ``r`` at ``E(B-V) = 0.10``). Set ``high_pass_arcmin > 0`` to
    approximate mesh sky subtraction on coadds (e.g. ``2.5`` arcmin).
    """
    ny, nx = shape
    if ebv_mean <= 0.0:
        return np.zeros((ny, nx), dtype=np.float32)
    gy = max(16, int(np.ceil(ny / grid_step)) + 2)
    gx = max(16, int(np.ceil(nx / grid_step)) + 2)
    # Power-law k^-2.9 Gaussian field via FFT, then log-normal transform for wispy filaments.
    white = rng.standard_normal((gy, gx))
    ky = np.fft.fftfreq(gy)[:, None]
    kx = np.fft.rfftfreq(gx)[None, :]
    k = np.hypot(kx, ky)
    k[0, 0] = 1.0
    amp = k ** (-1.45)  # amplitude ~ k^(-2.9/2)
    amp[0, 0] = 0.0
    g = np.fft.irfft2(np.fft.rfft2(white) * amp, s=(gy, gx))
    g = (g - g.mean()) / max(float(g.std()), 1e-6)
    # Log-normal filamentary intensity with unit mean and ~0.65 fractional RMS.
    fil = np.exp(0.60 * g)
    fil /= float(fil.mean())
    if high_pass_arcmin > 0.0:
        sigma_cells = (high_pass_arcmin * 60.0) / (pixel_scale * grid_step)
        fil = fil - gaussian_filter(fil, sigma=sigma_cells, mode="reflect")
    # Convert surface brightness [mag/arcsec^2] at E(B-V) = 0.10 to ADU/pixel scaled by ebv_mean / 0.10.
    color = CIRRUS_BAND_COLORS.get(band, 0.0)
    sb_ref = CIRRUS_SB_R_AT_EBV01 + color
    pix_area = float(pixel_scale) ** 2
    adu_per_px = (float(ebv_mean) / 0.10) * pix_area * (10.0 ** (-0.4 * (sb_ref - float(zp))))
    coarse = (fil * adu_per_px).astype(np.float32)
    # Bilinear upsample onto (ny, nx).
    yy = np.arange(ny, dtype=np.float32) / np.float32(grid_step)
    xx = np.arange(nx, dtype=np.float32) / np.float32(grid_step)
    y0 = np.clip(np.floor(yy).astype(np.intp), 0, gy - 2)
    x0 = np.clip(np.floor(xx).astype(np.intp), 0, gx - 2)
    wy = (yy - y0)[:, None]
    wx = (xx - x0)[None, :]
    top = (np.float32(1.0) - wx) * coarse[y0][:, x0] + wx * coarse[y0][:, x0 + 1]
    bot = (np.float32(1.0) - wx) * coarse[y0 + 1][:, x0] + wx * coarse[y0 + 1][:, x0 + 1]
    return ((np.float32(1.0) - wy) * top + wy * bot).astype(np.float32)


def perturb_ebv(
    ebv_map: np.ndarray,
    seed: Sequence[int] | int,
    *,
    frac_rms: float = DUST_MISMATCH_FRAC_RMS,
    floor_rms: float = DUST_MISMATCH_FLOOR_RMS,
) -> np.ndarray:
    """True ``E(B-V)`` of a block where the map ``ebv_map`` that ShapePipe corrects with is wrong.

    The map's error is smooth over degrees, so a block of two tiles shares one relative error and one offset:
    ``ebv_true = max(0, ebv_map * (1 + frac_rms * a) + floor_rms * b)`` with normal ``a`` and ``b`` from ``seed``. Their mean
    over blocks is zero: the error makes counts and redshifts differ from block to block and shifts neither on average.
    """
    a, b = np.random.default_rng(seed).standard_normal(2)
    return np.maximum(0.0, np.asarray(ebv_map, dtype=np.float64) * (1.0 + frac_rms * a) + floor_rms * b)


def sample_cirrus_wcs(
    shape: tuple[int, int],
    wcs: object,
    plane: object,
    ebv_mean: float,
    band: str,
    zp: float,
    seed: Sequence[int] | int,
    *,
    pixel_scale: float = 0.1857,
    high_pass_arcmin: float = 0.0,
    box_arcmin: float = 90.0,
    n_grid: int = 1024,
) -> np.ndarray:
    """Sample a block-coherent filamentary cirrus sky field [ADU/pixel] onto any chip or tile WCS.

    Generates the filamentary field on a tangent-plane grid centred on ``plane`` (spanning
    ``[-box_arcmin/2, +box_arcmin/2]``) from ``seed`` so every exposure and band of a block shares
    the exact same Milky Way cirrus filaments on the sky.
    """
    ny, nx = shape
    if ebv_mean <= 0.0:
        return np.zeros((ny, nx), dtype=np.float32)
    rng = np.random.default_rng(seed)
    white = rng.standard_normal((n_grid, n_grid))
    ky = np.fft.fftfreq(n_grid)[:, None]
    kx = np.fft.rfftfreq(n_grid)[None, :]
    k = np.hypot(kx, ky)
    k[0, 0] = 1.0
    amp = k ** (-1.45)
    amp[0, 0] = 0.0
    g = np.fft.irfft2(np.fft.rfft2(white) * amp, s=(n_grid, n_grid))
    g = (g - g.mean()) / max(float(g.std()), 1e-6)
    fil = np.exp(0.60 * g)
    fil /= float(fil.mean())
    step_arcmin = float(box_arcmin) / float(n_grid)
    if high_pass_arcmin > 0.0:
        fil = fil - gaussian_filter(fil, sigma=float(high_pass_arcmin) / step_arcmin, mode="reflect")
    color = CIRRUS_BAND_COLORS.get(band, 0.0)
    sb_ref = CIRRUS_SB_R_AT_EBV01 + color
    adu_per_px = (float(ebv_mean) / 0.10) * (float(pixel_scale) ** 2) * (10.0 ** (-0.4 * (sb_ref - float(zp))))
    field = (fil * adu_per_px).astype(np.float32)
    # Map chip/tile pixel grid onto tangent-plane coordinates on a coarse stride (16 px) then upsample.
    stride = 16
    ys = np.arange(0, ny + stride, stride, dtype=np.float64)
    xs = np.arange(0, nx + stride, stride, dtype=np.float64)
    gx_m, gy_m = np.meshgrid(xs, ys)
    world = wcs.all_pix2world(np.column_stack([gx_m.ravel(), gy_m.ravel()]), 0)
    tp = plane.all_world2pix(world, 0) * 60.0  # arcmin
    half_box = 0.5 * float(box_arcmin)
    cy = np.clip((tp[:, 1] + half_box) / step_arcmin, 0.0, n_grid - 1.0)
    cx = np.clip((tp[:, 0] + half_box) / step_arcmin, 0.0, n_grid - 1.0)
    coarse = map_coordinates(field, [cy, cx], order=1).reshape(len(ys), len(xs)).astype(np.float32)
    yy = np.arange(ny, dtype=np.float32) / np.float32(stride)
    xx = np.arange(nx, dtype=np.float32) / np.float32(stride)
    y0 = np.clip(np.floor(yy).astype(np.intp), 0, len(ys) - 2)
    x0 = np.clip(np.floor(xx).astype(np.intp), 0, len(xs) - 2)
    wy = (yy - y0)[:, None]
    wx = (xx - x0)[None, :]
    top = (np.float32(1.0) - wx) * coarse[y0][:, x0] + wx * coarse[y0][:, x0 + 1]
    bot = (np.float32(1.0) - wx) * coarse[y0 + 1][:, x0] + wx * coarse[y0 + 1][:, x0 + 1]
    return ((np.float32(1.0) - wy) * top + wy * bot).astype(np.float32)

