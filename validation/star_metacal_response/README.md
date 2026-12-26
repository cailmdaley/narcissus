# Point-source and star-galaxy blend metacalibration response

This validation study measures why point sources that pass a weak-lensing size
cut ($T / T_{\mathrm{PSF}} > 0.2$ or $0.3$) can exhibit a nonzero
metacalibration shear response $R = R_\gamma + R_S$, and quantifies their true
cosmic-shear response $\partial g / \partial \gamma$ across four controlled
mechanisms:

1. **Isolated point sources with an exact PSF** (noise-only baseline).
2. **Isolated point sources with PSF-model mismatches** (PSF area
   underestimation up to $+5\%$, $9\,\mathrm{mas}$ astrometric jitter, and an
   extended $3.5\%$ power-law aureole).
3. **Unresolved binary stars** across separations $d = 0.15''\text{–}0.40''$
   and flux ratios $q = 0.3, 1.0$.
4. **Real Euclid Q1 EDF-N stars** ($18 \le r < 24.5$,
   `point_like_prob > 0.5`) rendered in their actual $0\text{–}3.5''$ Euclid Q1
   sky environments, with paired cosmic shear ($\gamma_1 = \pm 0.02$) applied
   strictly to background galaxies.

## Reproduce

Run from the repository root with an environment that provides `galsim`,
`ngmix`, `pyarrow`, `scipy`, and `matplotlib`:

```bash
python validation/star_metacal_response/run_star_response.py \
    --euclid-morph ~/data/public/euclid/q1/edfn_mer_morph.parquet \
    --out-json validation/results/star_metacal_response.json \
    --n-workers 2

python validation/star_metacal_response/run_precision_followup.py \
    --euclid-morph ~/data/public/euclid/q1/edfn_mer_morph.parquet \
    --out-json validation/results/star_metacal_precision.json \
    --n-workers 2

python validation/star_metacal_response/plot_star_response.py
```

Outputs are written to `validation/results/star_metacal_response.json`,
`validation/results/star_metacal_precision.json`, and
`validation/star_metacal_response/star_metacal_response.png`.
