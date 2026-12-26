# Can photometry fake dust around galaxies?

Quasars behind galaxies look redder in DESI Legacy Surveys photometry than in SDSS or Gaia. These scripts compute what each survey would report with no dust at all.

| Script | What it does |
|---|---|
| `response.py` | Draws a quasar beside a galaxy, applies each survey's photometry, and sums over the galaxies that a lens's matter adds. Writes `../results/quasar_photometry_response.json`. About 20 minutes on one core. |
| `sky.py` | The share of faint light that a local sky estimate removes. Writes `../results/quasar_photometry_sky.json`. |
| `fiber.py` | The neighbor light expected inside a DESI fiber, to compare with Tractor's `FIBERTOTFLUX - FIBERFLUX`. |
| `lightcone.py` | Lenses, magnification, dust, and quasars on one lightcone, with a switch for every effect. |
| `footprint_sky.py` | A whole sky in front of real quasar positions: matter, lens galaxies with a given footprint, density, redshifts and bias, and the magnification and dust along each line of sight. A module: call `simulate`. About 70 seconds a sky. |

`quasar_magnitudes.npz` holds the magnitudes and redshifts of 20,000 random quasars per survey, all public: DESI DR1 with Legacy Surveys DR9 photometry, SDSS DR16Q, and Quaia (Gaia DR3). Run the scripts from the repository root with `PYTHONPATH=src:validation/quasar_photometry`.

The code that measures dust, on the data and on these simulations, is in `calumhrmurray/spherex-allsky` (private), `studies/quasar-reddening-model`.
