"""Build the spectral library shipped with narcissus.galaxies.population.

Collects, on a common footing, the inputs ``narcissus.galaxies.population.sed_tables`` integrates:

- the five Blanton & Roweis (2007) ``kcorrect`` v4 galaxy templates (rest frame, with
  nebular emission lines), from the ``kcorrect`` package;
- the solar-metallicity main sequence of the Pickles (1998) stellar library, A0 V to M6 V,
  from the STScI reference atlas;
- the Selsing et al. (2016) quasar composite (1000 to 11000 Angstrom, rest frame);
- bandpass curves from ``speclite`` (CFHT MegaCam, HSC, Pan-STARRS, DECam, SDSS, LSST,
  Euclid NISP, Bessell), converted to Angstrom;
- the Euclid VIS curve from the SVO Filter Profile Service (``Euclid/VIS.vis``, ASCII), which
  includes the telescope and the detector. The ``speclite`` curve stays flat to 9200 Angstrom.

Writes ``src/narcissus/galaxies/data/population_seds.npz``. Wavelengths are in Angstrom and spectra
are ``f_lambda`` in arbitrary units per template.

Run with ``python validation/build_population_seds.py <kcorrect dir> <pickles dir> <selsing file> <speclite filter dir> <SVO VIS file>``.
"""

from __future__ import annotations

from pathlib import Path
import sys

from astropy.io import fits
from astropy.table import Table
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

PICKLES_MAIN_SEQUENCE = {
    "A0V": 9, "A2V": 10, "A3V": 11, "A5V": 12, "A7V": 13, "F0V": 14, "F2V": 15, "F5V": 16,
    "F6V": 18, "F8V": 20, "G0V": 23, "G2V": 26, "G5V": 27, "G8V": 30, "K0V": 31, "K2V": 33,
    "K3V": 34, "K4V": 35, "K5V": 36, "K7V": 37, "M0V": 38, "M1V": 39, "M2V": 40, "M2.5V": 41,
    "M3V": 42, "M4V": 43, "M5V": 44, "M6V": 45,
}
FILTER_SETS = ("cfht_megacam", "hsc2017", "panstarrs", "decam2014", "sdss2010", "lsst2023", "Euclid", "bessell")


def main(kcorrect_dir: Path, pickles_dir: Path, selsing_file: Path, filter_dir: Path, vis_file: Path) -> None:
    out: dict[str, np.ndarray] = {}

    with fits.open(kcorrect_dir / "templates" / "kcorrect-default-v4.fits") as h:
        wave = np.asarray(h["FLUX"].data["wave"][0], dtype=np.float64)
        flux = np.asarray(h["FLUX"].data["flux"][0], dtype=np.float64)
    keep = (wave > 500.0) & (wave < 30000.0)
    out["galaxy_wavelength"] = wave[keep].astype(np.float32)
    out["galaxy_templates"] = (flux[:, keep] / flux[:, keep].max(axis=1, keepdims=True)).astype(np.float32)

    star_wave = None
    stars = []
    for idx in PICKLES_MAIN_SEQUENCE.values():
        with fits.open(pickles_dir / f"pickles_uk_{idx}.fits") as h:
            w = np.asarray(h[1].data["WAVELENGTH"], dtype=np.float64)
            f = np.asarray(h[1].data["FLUX"], dtype=np.float64)
        star_wave = w if star_wave is None else star_wave
        stars.append(np.interp(star_wave, w, f))
    stars = np.array(stars)
    out["star_wavelength"] = star_wave.astype(np.float32)
    out["star_templates"] = (stars / stars.max(axis=1, keepdims=True)).astype(np.float32)
    out["star_names"] = np.array(list(PICKLES_MAIN_SEQUENCE))

    q = np.loadtxt(selsing_file)
    out["quasar_wavelength"] = q[:, 0].astype(np.float32)
    out["quasar_template"] = (q[:, 1] / q[:, 1].max()).astype(np.float32)

    names = []
    for path in sorted(filter_dir.glob("*.ecsv")):
        name = path.stem
        if not name.startswith(FILTER_SETS) or "noatm" in name or "DR1" in name:
            continue
        t = Table.read(path, format="ascii.ecsv")
        out[f"bandpass:{name}:wavelength"] = t["wavelength"].quantity.to_value("Angstrom").astype(np.float32)
        out[f"bandpass:{name}:response"] = np.asarray(t["response"], dtype=np.float32)
        names.append(name)
    vis = np.loadtxt(vis_file)
    out["bandpass:Euclid-VIS:wavelength"] = vis[:, 0].astype(np.float32)
    out["bandpass:Euclid-VIS:response"] = vis[:, 1].astype(np.float32)
    out["bandpass_names"] = np.array(names)

    dest = ROOT / "src" / "narcissus" / "galaxies" / "data" / "population_seds.npz"
    dest.parent.mkdir(exist_ok=True)
    np.savez_compressed(dest, **out)
    print(f"wrote {dest} ({dest.stat().st_size / 1e6:.2f} MB): galaxy grid {keep.sum()} points "
          f"[{wave[keep].min():.0f}, {wave[keep].max():.0f}] A, {len(stars)} stars, "
          f"quasar [{q[0, 0]:.0f}, {q[-1, 0]:.0f}] A, {len(names)} bandpasses")


if __name__ == "__main__":
    main(*(Path(a) for a in sys.argv[1:6]))
