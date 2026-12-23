"""Check the white noise that `unions_conditions.sky_stats` measures on MegaCam chips as CFHT delivers them.

    validate_sky_noise.py real EXPOSURES 2236653 2236948        # every third chip of these exposures
    validate_sky_noise.py drawn EXPOSURES PSF SKILLS.feather    # one drawn chip, whose noise is known

EXPOSURES holds <exposure>p.fits.fz with its .weight and .flag, and PSF the exposures' PSFEx archives.
`real` compares the noise with the sky that explains it at one gain, with the noise from neighbors along
the rows, and with the scatter of the pixels. `drawn` puts SKiLLS galaxies, stars, sky, and noise on chip 10
of exposure 2368145, under its real mask. Each exposure takes about a minute on one core."""

import sys
from pathlib import Path

import numpy as np
from astropy.io import fits
from pyarrow import feather

from narcissus.images.chip import ChipDrawer, stamp_index
from narcissus.images.delivered import sky_level
from narcissus.survey.surveys import unions_conditions as uc


def chips(exposures, exp, ccds):
    """The header, the pixels, and which of them are good, of chips of an exposure."""
    image, flag, weight = (fits.open(Path(exposures) / f"{exp}p{kind}.fits.fz") for kind in ("", ".flag", ".weight"))
    for ccd in ccds:
        data, flags, weights = (uc.trim_megacam_array(f[ccd + 1].data) for f in (image, flag, weight))
        yield uc.trim_megacam_header(image[ccd + 1].header), data, (flags == 0) & (weights > 0)


def scatter(data, good, mesh=128):
    """Clipped rms of the good pixels about the median of each square of ``mesh`` pixels."""
    ny, nx = (n // mesh * mesh for n in data.shape)
    squares = np.where(good, data, np.nan)[:ny, :nx].reshape(ny // mesh, mesh, nx // mesh, mesh).swapaxes(1, 2)
    squares = squares.reshape(-1, mesh * mesh).astype(np.float32)
    squares = squares[np.isfinite(squares).any(1)]
    r = squares - np.nanmedian(squares, 1, keepdims=True)
    r = r[np.isfinite(r)]
    rms = 1.4826 * np.median(np.abs(r))
    for _ in range(5):
        rms = r[np.abs(r) < 3 * rms].std() / 0.986572
    return rms


def real(exposures, *exps):
    rows = []
    for exp in exps:
        for ccd, (_, data, good) in zip(range(0, 40, 3), chips(exposures, exp, range(0, 40, 3))):
            sky, rms = uc.sky_stats(data, good)
            along_rows = uc.sky_stats(data.T, good.T)[1]
            rows.append((sky_level(rms) / sky, along_rows**2 / rms**2, scatter(data, good) ** 2 / rms**2))
            print(exp, ccd, f"noise_var {rms**2:.2f};", *np.round(rows[-1], 4), flush=True)
    for name, v in zip(("predicted over measured sky", "variance from neighbors along rows, over noise_var", "variance of the pixels, over noise_var"), np.transpose(rows)):
        print(f"{name}: mean {v.mean():.4f}, sd {v.std():.4f}, {v.min():.4f} to {v.max():.4f}, {len(v)} chips")


def drawn(exposures, psf, skills, exp=2368145, ccd=10, sky=214.0, centre=(212.5, 0.0)):
    header, _, good = next(chips(exposures, exp, [ccd]))
    model = uc.PsfExField(exp_psf_dir=psf, nearest_passing=False).get_model(exp, ccd)
    drawer, light, zeropoint = ChipDrawer(header, model.basis, model.frame), np.zeros(good.shape, np.float32), header["PHOTZP"]
    names = {"ra": "ra", "dec": "dec", "r_SDSS_apparent_corr": "mag", "Re_arcsec": "re", "BA": "q", "shape/sersic_n": "n", "PA_random": "pa"}
    table = feather.read_table(skills, columns=list(names))
    g = {name: table[column].to_numpy() for column, name in names.items()}
    x, y = 1024 + (g["ra"] - centre[0]) * 3600 / 0.186, 2306 + (g["dec"] - centre[1]) * 3600 / 0.186
    on = (np.abs(x - 1024) < 1024 + 128) & (np.abs(y - 2306) < 2306 + 128) & (g["mag"] > 15) & (g["mag"] < 27)
    x, y, g = x[on], y[on], {k: v[on] for k, v in g.items()}
    hlr, e = g["re"] * np.sqrt(g["q"]), (1 - g["q"]) / (1 + g["q"]) * np.exp(2j * np.radians(g["pa"]))
    drawer.add(light, x, y, 10 ** (0.4 * (zeropoint - g["mag"])), stamp_index(g["mag"], hlr), (hlr, np.clip(g["n"], 0.3, 6.2), e.real, e.imag))
    rng = np.random.default_rng(2)
    n = 300  # stars, whose counts rise as 10^(0.13 r) between r = 17.5 and 25, on a chip at 11,000 per square degree
    mag = np.log10(rng.uniform(10 ** (0.13 * 17.5), 10 ** (0.13 * 25), n)) / 0.13
    drawer.add(light, rng.uniform(0, 2048, n), rng.uniform(0, 4612, n), 10 ** (0.4 * (zeropoint - mag)), np.zeros(n, int))
    print(f"{len(x)} galaxies to r = {g['mag'].max():.1f} and {n} stars", flush=True)

    truth = sky / uc.GAIN + (uc.READ_NOISE / uc.GAIN) ** 2 + 1 / 12  # the last term is the rounding to integers
    for name, source, mask in (
        ("no sources, real mask", 0 * light, good), ("sources, real mask", light, good), ("sources, no mask", light, good | True),
        ("three times the sources, real mask", 3 * light, good),
    ):
        electrons = rng.poisson((np.maximum(source, 0) + sky) * uc.GAIN) + uc.READ_NOISE * rng.standard_normal(light.shape)
        data = np.rint(electrons / uc.GAIN).astype(np.float32)
        print(f"{name}: noise_var {uc.sky_stats(data, mask)[1] ** 2 / truth:.4f} of the truth, variance of the pixels {scatter(data, mask) ** 2 / truth:.4f}", flush=True)


if __name__ == "__main__":
    {"real": real, "drawn": drawn}[sys.argv[1]](*sys.argv[2:])
