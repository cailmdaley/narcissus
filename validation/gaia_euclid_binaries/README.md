# Gaia DR3 × Euclid Q1 EDF-N Binary Stars and Low-|b| UNIONS Shear Bias

Cross-matches Gaia DR3 (`74,667` sources) with Euclid Q1 EDF-N (`0.16″` VIS, `7.24 deg²` at $b = +29.93^\circ$) to:
1. Measure the real-sky close binary star rate (`0.15–3.0″`, $\Delta m \le 3$) against Narcissus `726e67d` (`split_into_pairs`).
2. Test whether Gaia DR3 astrometric/IPD flags (UNIONS Cut A, Cut C, `ipd_frac_multi_peak`, Riello+21 $C^*$) separate unresolved binaries from `<2″` star–galaxy blends.
3. Forward-model real-sky EDF-N populations (`5,817` `ngmix` metacalibration fits) to predict UNIONS low-$|b|$ and high-$|b|$ shear bias $\Delta m_{\rm star}$ before and after Gaia binary vetoes and `T/T_PSF > 0.3`.

## Reproduce

```bash
python validation/gaia_euclid_binaries/verify_unsat_populations.py
python validation/gaia_euclid_binaries/run_gaia_euclid_metacal.py --n-workers 2
python validation/gaia_euclid_binaries/plot_gaia_euclid_binaries.py
```

Outputs: `validation/results/gaia_euclid_unsat_stats.json`, `validation/results/gaia_euclid_metacal_bias.json`, and `validation/gaia_euclid_binaries/gaia_euclid_binaries.png`.
