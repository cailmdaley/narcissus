# `neighbor_light`: light from nearby galaxies in point-source photometry

A galaxy beside a quasar or star adds light to it, and surveys remove that light in different ways.
`narcissus.observe.neighbor_light` draws the pair without noise and applies a stand-in for each survey's photometry.
Use it to find out how much of a small color or magnitude signal around galaxies comes from the photometry itself.

| Method | Stands for | What it does |
|---|---|---|
| `model_fit` | DESI Legacy Surveys (Tractor) | Fits a point source and a Sérsic galaxy together. One band sets the galaxy's shape for all bands. |
| `deblended` | SDSS | Shares the light between symmetric templates, then measures the quasar with the PSF. |
| `window` | Gaia BP and RP | Sums all light in a 3.54″ × 2.12″ window. |

A neighbor that the survey doesn't detect isn't removed.
These functions copy the principle of each method, not its code, so don't use them to measure real images.

## Usage

```python
from narcissus.observe import neighbor_light as nl

phot = nl.Photometry(
    "model_fit",
    fwhm=dict(g=1.3, r=1.2, z=1.1),       # arcsec
    depth=dict(g=24.7, r=24.1, z=23.2),   # 5 sigma, point source
)
galaxy = nl.Neighbor(
    bulge_flux=dict(g=0.2, r=0.6, z=1.1), disk_flux=dict(g=0.8, r=1.4, z=1.9),   # nanomaggies
    bulge_hlr=0.3, disk_hlr=0.8, bulge_n=4.0, disk_n=1.0, bulge_e=(0.0, 0.0), disk_e=(0.2, 0.1),
)
quasar = dict(g=1.0, r=1.2, z=1.4)
flux, is_point = nl.neighbor_flux(quasar, galaxy, (3.0, 0.4), phot)   # offset in arcsec
```

`flux` is what the survey reports for the quasar, and `is_point` tells you whether it still looks like a point source.
`sky_absorption` gives the share of undetected light that a local sky estimate removes.

To get the mean effect around lens galaxies, sum over the galaxies that the lens's matter adds at each distance.
`validation/quasar_photometry/response.py` does this, and `lightcone.py` there puts the result on a lightcone with magnification, dust, and calibration errors, each with its own switch.

## Validation

- Summed over all positions, a faint galaxy adds its flux times the effective area of the PSF, to 5%. In a window it adds its flux times the area of the window.
- A single Sérsic galaxy, which `model_fit` can describe exactly, is removed to 0.01% of its flux.
- A galaxy 15″ away changes nothing.
- `tests/test_neighbor_light.py` holds these checks.

## How much it matters

We computed the dust extinction $A_V$ that each survey would report 1 Mpc from a massive galaxy if there were no dust, from the light of the galaxies around it.

| Survey | Neighbors' light | Most that sky subtraction adds |
|---|---|---|
| Legacy south | −0.016 ± 0.002 mmag | −0.001 mmag |
| Legacy north | −0.029 ± 0.003 mmag | +0.040 mmag |
| SDSS | +0.008 ± 0.002 mmag | −0.003 mmag |
| Gaia | +0.070 ± 0.003 mmag | −0.124 mmag |

Published dust signals are about 0.5 mmag, so this light matters for Gaia and hardly for the others.
The errors are from sampling only.
In DESI fibers, Legacy photometry finds about twice the neighbor light that the model predicts, so double these numbers to be safe.

## Limitations

- The noise is left out, so biases that depend on it are too.
- Each quasar has one neighbor at a time. Effects are added, which holds only when they're small.
- The SDSS and Gaia methods are simplified. Gaia's background subtraction isn't modeled, only bounded.
- The quasar's host galaxy isn't included.
