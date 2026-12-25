"""One chip of sky from cosmology to a measured catalog, joining the lightcone to the pixel path.

    OMP_NUM_THREADS=2 python validation/demo_one_patch.py OUTDIR

Lognormal shells give the convergence of every shell; clustered blue and red galaxies are drawn from the
same shells, deflected, magnified, and sheared at their own redshifts, and drawn on one MegaCam-sized chip
by `observe.pixels.observe`, which detects and measures them with `sep`. `sep` is a stand-in for
ShapePipe: the catalog shows that the chain connects, and says nothing about shear bias.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time

from astropy.io import fits
from astropy.wcs import WCS
import ducc0
import galsim
import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

from narcissus.contracts import ExposureMetadata, ExposureTable, Spin2Convention
from narcissus.contracts.truth import ObjectType
from narcissus.cosmology import theory
from narcissus.fields import lensing, lognormal, sht
from narcissus.galaxies import clustering, population
from narcissus.images.bright_stars import add_stars, bleed
from narcissus.images.chip import ChipDrawer, stamp_index
from narcissus.images.delivered import CEILING, as_delivered, sky_level
from narcissus.observe import pixels
from narcissus.survey.surveys.unions_conditions import (
    OVERSCAN_X, InstrumentConfig, PsfExField, PsfExModel, UnionsTileConditions,
)

NT, NSIDE, LMAX = 2, 1024, 2048
NX, NY, SCALE, ZP = 2048, 4612, 0.187, 30.0
RA0, DEC0, FWHM, NOISE_VAR = 180.0, 30.0, 0.70, 31.5  # r = 24.5 at 5 sigma for a point source
BANDS = ("hsc2017-g", "cfht_megacam-r", "panstarrs-i")
MAG_DRAWN = 26.0
BRIGHT_STAR = (1500.0, 3300.0, 10.5)  # placed by hand: x, y [pixels], r

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
t0 = time.perf_counter()
clock = {}


def lap(name):
    clock[name] = round(time.perf_counter() - t0, 1)
    print(f"{clock[name]:7.1f} s  {name}", flush=True)


# ---- matter and lensing
cosmo = theory.Cosmology(omega_m=0.315, omega_b=0.049, h=0.674, n_s=0.965, sigma_8=0.811, A_s=None, m_nu=0.06)
shells = theory.linear_windows(theory.distance_grid(cosmo, 0.0, 2.0, num=15))
cls = theory.shell_cls_from_pk(cosmo, shells, LMAX, theory.nonlinear_matter_power)
latents = jax.random.normal(jax.random.key(2026), (len(shells), (LMAX + 1) ** 2))
delta = np.asarray(lognormal.lognormal_shells(cls, latents, NSIDE, lmax=LMAX, ncorr=3, nthreads=NT))
lap("matter shells")
z_eff = jnp.array([s.zeff for s in shells])
w_lens = jnp.array([lensing.shell_lensing_weight(s.za, s.wa, s.zeff) for s in shells])
chi = theory.comoving_distance(cosmo, z_eff) / (theory.C_KMS / (100.0 * cosmo.h))
kappa = lensing.born_convergence(jnp.asarray(delta), z_eff, w_lens, chi, theory.hubble_e(cosmo, z_eff), cosmo.omega_m)
to_alm = lambda m: np.stack([np.asarray(lensing.kappa_to_alm(jnp.asarray(k), lmax=LMAX, nthreads=NT)) for k in m])
kappa_alm, delta_alm = to_alm(kappa), to_alm(delta)
del kappa
lap("convergence")

# ---- the chip and its neighborhood
s = SCALE / 3600.0
header = fits.Header([
    ("NAXIS", 2), ("NAXIS1", NX), ("NAXIS2", NY), ("EQUINOX", 2000.0), ("RADESYS", "ICRS"),
    ("CTYPE1", "RA---TAN"), ("CUNIT1", "deg"), ("CRVAL1", RA0), ("CRPIX1", (NX + 1) / 2), ("CD1_1", -s), ("CD1_2", 0.0),
    ("CTYPE2", "DEC--TAN"), ("CUNIT2", "deg"), ("CRVAL2", DEC0), ("CRPIX2", (NY + 1) / 2), ("CD2_1", 0.0), ("CD2_2", s),
    ("PHOTZP", ZP), ("FSCALE", 1.0), ("GAIN", 1.6),
])
wcs = WCS(header)


def plane(width, n):
    """RA, Dec of an n x n grid ``width`` degrees wide, north up and east left."""
    w = WCS(naxis=2)
    w.wcs.ctype, w.wcs.crval, w.wcs.crpix, w.wcs.cdelt = ["RA---TAN", "DEC--TAN"], [RA0, DEC0], [(n + 1) / 2] * 2, [-width / n, width / n]
    x, y = np.meshgrid(np.arange(n), np.arange(n))
    return w.all_pix2world(x.ravel(), y.ravel(), 0)


ra, dec = plane(5.0, 220)
slab = [np.asarray(clustering._synthesis_at(a[None], 0, ra, dec, NT))[0].reshape(220, 220) for a in delta_alm]
at = lambda z, ra, dec: clustering.lens_galaxies(ra, dec, np.full(len(ra), z), kappa_alm, shells, nthreads=NT)
kmap = {z: at(z, ra, dec).kappa.reshape(220, 220) for z in (0.4, 0.8, 1.4)}
ra, dec = plane(5.0, 26)
sticks = at(0.8, ra, dec)
np.savez(out / "fields.npz", delta=np.array(slab), z=np.asarray(z_eff), **{f"kappa_{z}": k for z, k in kmap.items()},
         g1=sticks.gamma1.reshape(26, 26), g2=sticks.gamma2.reshape(26, 26))
lap("maps of the neighborhood")

# ---- galaxies from the same shells
params = population.default_params()
tables = population.sed_tables(BANDS, z_max=2.2, dz=0.005, omega_m=float(cosmo.omega_m), h=float(cosmo.h))
z_tab = np.asarray(tables.z)
nz = np.asarray(population.galaxy_nz(params.galaxies, tables, mag_limit=MAG_DRAWN, band=BANDS[1]))
hpx = ducc0.healpix.Healpix_Base(NSIDE, "RING")
ang = hpx.pix2ang(np.arange(12 * NSIDE**2))
px_ra, px_dec = np.degrees(ang[:, 1]), 90.0 - np.degrees(ang[:, 0])
near = (np.abs(px_dec - DEC0) < 0.22) & (np.abs(px_ra - RA0) * np.cos(np.radians(DEC0)) < 0.16)
parts, k_pos, k_prop = [], *jax.random.split(jax.random.key(11))
for pop, bias in enumerate((lambda z: 0.9 + 0.3 * z, lambda z: 1.4 + 0.5 * z)):
    ngal = sum(np.trapezoid(*clustering.restrict_nz(z_tab, nz[pop], sh)[::-1]) for sh in shells)
    c = clustering.sample_galaxies(delta, shells, z_tab, nz[pop], ngal, jax.random.fold_in(k_pos, pop), bias=bias,
                                   visibility=near.astype(float), delta_alm=delta_alm, nthreads=NT)
    parts.append((c.ra, c.dec, c.z, np.full(c.size, pop)))
ra, dec, z, pop = (np.concatenate(p) for p in zip(*parts))
prop = population.sample_galaxy_properties(params.galaxies, tables, jnp.asarray(z), jnp.asarray(pop), k_prop, mag_limit=MAG_DRAWN, band=BANDS[1])
lensed = clustering.lens_galaxies(ra, dec, z, kappa_alm, shells, nthreads=NT)
lap("galaxies")

area = NX * NY * SCALE**2 / 3600.0  # arcmin^2
stars = population.sample_population(params, tables, area / 3600.0, jax.random.key(5), mag_limit=24.5, band=BANDS[1])
is_star = stars.object_type == ObjectType.STAR
star_flux = np.asarray(stars.flux)[is_star]
rng = np.random.default_rng(3)
star_xy = rng.uniform((1, 1), (NX, NY), (len(star_flux), 2))
star_ra, star_dec = wcs.all_pix2world(star_xy, 1).T

# ---- the pixel path
eff = galsim.Convolve([galsim.Moffat(beta=3.5, fwhm=FWHM).shear(g1=0.02, g2=-0.01), galsim.Pixel(SCALE)])
psf = eff.drawImage(nx=65, ny=65, scale=SCALE, method="no_pixel", dtype=float).array
psf /= psf.sum()
text = header.tostring(sep="\n", endcard=False, padding=False)
corner = wcs.all_pix2world([[1, 1], [NX, 1], [1, NY], [NX, NY]], 1)
exposures = ExposureTable.from_columns(
    dict(exp_id=np.array([1]), ccd_id=np.array([0], np.int32), band=["r"], ra_min=corner[:, :1].min(0), ra_max=corner[:, :1].max(0),
         dec_min=corner[:, 1:].min(0), dec_max=corner[:, 1:].max(0), wcs_header=[text], naxis1=np.array([NX], np.int32),
         naxis2=np.array([NY], np.int32), pixel_scale=np.array([SCALE], np.float32), trim_offset_x=np.array([-float(OVERSCAN_X)], np.float32),
         trim_offset_y=np.zeros(1, np.float32), zeropoint=np.array([ZP], np.float32), exptime=np.array([200.0], np.float32),
         sky_bg=np.array([200.0], np.float32), noise_var=np.array([NOISE_VAR], np.float32), gain=np.array([1.6], np.float32),
         blank_sky_var_ratio=np.ones(1, np.float32), saturation_adu=np.array([50000.0], np.float32), airmass=np.array([1.1], np.float32),
         zenith_pa=np.zeros(1, np.float32), mjd=np.array([59000.0]), mask_flags=np.zeros(1, np.int32),
         image_path=[""], weight_path=[""], mask_path=[""], noise_corr_path=[""]),
    metadata=ExposureMetadata(spin2=Spin2Convention.IAU, seed_manifest={"shot_noise": 1, "background": 2}, survey="demo"))
field = PsfExField(exposures=exposures, models={(1, 0): PsfExModel(basis=psf[None], poldeg1=0, polzero1=0.0, polscal1=1.0, polzero2=0.0, polscal2=1.0, psf_samp=1.0)})
survey = UnionsTileConditions(
    tile_id="demo", tile_header=text, tile_naxis1=NX, tile_naxis2=NY, tile_center=(RA0, DEC0), exposure_ids=(1,), spin2=Spin2Convention.IAU,
    instrument=InstrumentConfig(name="demo", pixel_scale=SCALE, bands=("r",), detection_bands=("r",), edge_buffer_px=0),
    exposures=exposures, psf_true=field, psf_model=field)

flux = np.asarray(prop.flux)
# IAU shear for the catalog dict: the HEALPix second component changes sign.
c = dict(ra=lensed.ra, dec=lensed.dec, z_true=z, kappa=lensed.kappa, gamma=np.stack([lensed.gamma1, -lensed.gamma2], 1),
         e_int=np.stack([np.asarray(prop.e1), np.asarray(prop.e2)], 1), mag=22.5 - 2.5 * np.log10(flux[:, 1]),
         hlr=np.asarray(prop.hlr), sersic_n=np.asarray(prop.sersic_n), object_type=np.full(len(z), ObjectType.GALAXY, np.uint8))
print({k: v.shape for k, v in c.items()}, flush=True)
images = out / "images"
images.mkdir(exist_ok=True)
seen = pixels.observe(c, {"survey": survey, "band": "r", "coadd": "python", "measure": "sep", "images_dir": str(images)}, seed=4)
lap("drawn, detected, measured")

# ---- pictures: the same galaxies in three bands, sharp and through the PSF; and the chip as delivered
x, y = wcs.all_world2pix(lensed.ra, lensed.dec, 1)
g = (c["gamma"][:, 0] + 1j * c["gamma"][:, 1]) / (1 - c["kappa"])
e = c["e_int"][:, 0] + 1j * c["e_int"][:, 1]
shape = (e + g) / (1 + np.conj(g) * e)
hlr, n = c["hlr"] * np.sqrt(lensed.magnification), np.clip(c["sersic_n"], 0.3, 6.2)
adu = 10 ** (0.4 * (ZP - 22.5))
size = stamp_index(c["mag"], c["hlr"])
frame = (0.0, 1.0, 0.0, 1.0)


def draw(psf_image, head, px, py, band, sz):
    canvas = np.zeros((head["NAXIS2"], head["NAXIS1"]), np.float32)
    ChipDrawer(head, psf_image[None], frame).add(canvas, px, py, flux[:, band] * adu * lensed.magnification, sz, (hlr, n, shape.real, shape.imag))
    return canvas


blurred = np.stack([draw(psf, header, x, y, b, size) for b in range(3)])
star_canvas = np.zeros((3, NY, NX), np.float32)
drawer = ChipDrawer(header, psf[None], frame)
for b in range(3):
    drawer.add(star_canvas[b], *star_xy.T, star_flux[:, b] * adu, np.full(len(star_xy), 2))
bx, by, bm = BRIGHT_STAR
bright = np.zeros((NY, NX), np.float32)
add_stars(bright, drawer, [bx], [by], [10 ** (0.4 * (ZP - bm))], 120.0, 15.0, (5000.0, 3000.0))
np.savez_compressed(out / "chip.npz", gal=blurred, star=star_canvas)
rms1 = float(np.sqrt(NOISE_VAR * 3))
level = sky_level(rms1)
light = bleed(blurred[1] + star_canvas[1] + bright + level) - level
np.save(out / "delivered.npy", as_delivered(light, rms1, level, np.random.default_rng(8).normal(size=light.shape)))

zoom_x, zoom_y, zoom = 700.0, 1500.0, 320  # corner and side of the close-up, in chip pixels
fine = header.copy()
fine.update(NAXIS1=3 * zoom, NAXIS2=3 * zoom, CD1_1=-s / 3, CD2_2=s / 3)
xf, yf = (x - zoom_x) * 3 - 1, (y - zoom_y) * 3 - 1
sharp_psf = galsim.Gaussian(fwhm=0.22).drawImage(nx=31, ny=31, scale=SCALE / 3, dtype=float).array
np.save(out / "sharp.npy", np.stack([draw(sharp_psf / sharp_psf.sum(), fine, xf, yf, b, np.full(len(x), 2)) for b in range(3)]).astype(np.float32))

on = (x > 0.5) & (x < NX + 0.5) & (y > 0.5) & (y < NY + 0.5)
det = seen["p_det"] > 0
np.savez(out / "catalog.npz", x=x, y=y, x_true=wcs.all_world2pix(ra, dec, 1)[0], y_true=wcs.all_world2pix(ra, dec, 1)[1], z=z, pop=pop, mag=c["mag"],
         hlr=c["hlr"], gamma=c["gamma"], kappa=c["kappa"], mu=lensed.magnification, e=np.stack([shape.real, shape.imag], 1), det=det, on=on,
         e_hat=seen["e"], mag_hat=seen["mag"], star_xy=star_xy, star_mag=22.5 - 2.5 * np.log10(star_flux[:, 1]))
shift = np.hypot(x - wcs.all_world2pix(ra, dec, 1)[0], y - wcs.all_world2pix(ra, dec, 1)[1]) * SCALE
facts = dict(
    seconds=clock, shells=len(shells), nside=NSIDE, area_arcmin2=area, drawn_on_chip=int(on.sum()), stars=int(len(star_xy)), detected=int((det & on).sum()),
    completeness={f"{lo}-{lo + 0.5}": float(det[on & (c["mag"] > lo) & (c["mag"] <= lo + 0.5)].mean()) for lo in np.arange(21, 26, 0.5)},
    deflection_arcsec_median=float(np.median(shift[on])), gamma_median=float(np.median(np.hypot(*c["gamma"][on].T))), e_rms=float(np.sqrt((np.abs(e[on]) ** 2).mean() / 2)),
    mu_range=[float(v) for v in np.percentile(lensed.magnification[on], [5, 50, 95])], z_mean=float(z[on].mean()), sky_level=level, zoom=[zoom_x, zoom_y, zoom],
    bright_star=BRIGHT_STAR)
(out / "facts.json").write_text(json.dumps(facts, indent=1))
print(json.dumps(facts, indent=1))
