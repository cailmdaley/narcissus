# Selection on the DESI Legacy Imaging footprint

On the DESI Legacy Imaging footprint, the expected spectra from [`selection`](../tools/selection.md) match mocks for contaminated galaxy densities, convergence, and shear.
Randoms drawn from the forward-model selection are unbiased.
A physical selection with no free parameter reproduces the DESI emission-line galaxy (ELG) depth trend, but not the other systematic trends.

## Setup

We work on the DR9 south footprint (DECaLS and DES, about 13,000 deg²).
We use the DR9 survey-property maps (stellar density, $E(B-V)$, and depths and point-spread function (PSF) sizes in $g, r, z$) as templates and observing conditions.
For the physical selection, we take the galaxy population from COSMOS2020 (Weaver et al. 2022): 72,000 galaxies and 3,400 stars over 1.59 deg².
We observe them under each pixel's DR9 depth, seeing, and extinction, and pass them through the DESI ELG cuts (Raichoor et al. 2023).

## Results

**Expected spectra.** Over 100 Gaussian mocks with 8 DR9 templates applied, `expected_cls` matches the pseudo-spectra with $\chi^2/\ell = 1.02$ for linear contamination and 1.09 for a product form with stellar obscuration and unclustered stars.
Leaving out the multiplicative cross-terms raises these to 2.08 and 2.56.
With a spatially varying $n(z)$ taken from the ELG selection, lognormal shell mocks match the lens, lens–convergence, and convergence spectra within 1.5% for $\ell \ge 50$.
The shear EE, BB, and lens–shear spectra agree with the expectation to 0.7%, averaged over wide $\ell$ ranges at `nside` 512.
If you assume the footprint-mean source $n(z)$ instead, the predicted shear EE is 2 to 7% too low, because deep regions contain both more sources and more distant ones.

**Physical selection.** The prediction matches the galaxy-depth trend in form and size (DECaLS: 2.9% observed, 5.2% predicted; DES: 4.4% and 2.7%).
Shallow regions gain targets because noise scatters the many faint galaxies over the fiber-magnitude limit.
The prediction doesn't match the trends with extinction, seeing, or stellar density.
DESI's density falls with stellar density, where contaminating stars would make it rise, so the dominant star effect in DR9 is a loss, from blending or unmasked halos.
DESI's density also falls by 7% with worse seeing; the likely missing piece there is Tractor's seeing-dependent choice of source model.

![DESI ELG density trends against the physical selection](../figures/selection_desi_elg_trends.png)

*DESI DR9 ELG target density in percentile bins of each survey property (points) against the physical prediction (lines): the galaxy-depth trend matches, and the others don't.*

**Randoms.** With randoms that `sample_randoms` draws from the forward-model selection, the Landy–Szalay $w(\theta)$ of a contaminated mock is within +1.7% of its clean twin below 0.5°, compared with +197% for uniform randoms and +7.5% for 100-group organized randoms.

## What it means for a user

- `expected_cls` predicts contaminated density, convergence, and shear spectra for a given selection, including a spatially varying $n(z)$.
  If you ignore that variation, the shear spectra are biased by several percent.
- Draw randoms from the forward-model selection, not from organized pixel groups.
- A physical selection built from imaging depth captures depth-driven trends, but misses stellar losses and seeing-dependent source modeling.

`validation/validate_selection.py` produces these numbers.
