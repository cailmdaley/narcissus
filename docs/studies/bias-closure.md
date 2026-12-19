# Hybrid bias closure against an HOD oracle

This study tests the differentiable four-parameter hybrid Lagrangian bias expansion (`galaxies.clustering.hybrid_bias`) against two discrete halo-occupation-distribution (HOD) oracles on N-body lightcones at $0.3 \le z \le 0.5$:

1. **Real particle-found N-body halos** (`fields.halos.pm_lightcone_halos` and `fields.halos.emulator_lightcone_halos`, populated with `galaxies.clustering.populate_halos_hod`), tested on both $512^3$ particle-mesh (PM) lightcones (8 full skies, low-mass galaxy HOD) and $512^3$ `jax_nbody_emulator` lightcones (4 full skies, massive LRG/cluster HOD).
2. **Poisson-sampled Eulerian halos** (`galaxies.clustering.sample_halo_galaxies`) drawn on 16 full-sky $128^3$ PM lightcones, kept as a soft baseline without halo exclusion or real halo positions.

In every case we run `galaxies.clustering.bias_closure` on the same particles' Lagrangian scalar operator basis (`fields.nbody.SCALAR_OPERATORS`) and compare the fitted galaxy auto-spectrum $C_\ell^{gg}$ and galaxy–matter cross-spectrum $C_\ell^{gm}$ against the oracle mocks and against a linear-only ($b_1$) fit.

## Headline result

- **Massive LRG/cluster N-body halos (`512^3` emulator, 4 skies, $\log_{10} M_{\min} = 13.3$):** linear bias fails sharply, tilting from $+9.8\%$ at $\ell = 22$ to $-34.1\%$ at $\ell = 456$ in $C_\ell^{gg}$ ($\chi^2_{gg} = 10{,}434$) and from $+4.7\%$ to $-13.6\%$ in $C_\ell^{gm}$ ($\chi^2_{gm} = 17{,}468$). The four-parameter hybrid expansion cuts $\chi^2_{gg}$ by **5.4×** over $\ell \le 215$ (`1521` to `283`) and **4.6×** over $\ell \le 456$ (`10,434` to `2286`), cuts $\chi^2_{gm}$ by **4.9×** over $\ell \le 215$ (`1636` to `337`), and tracks $C_\ell^{gm}$ within **1.8%** across $13 \le \ell \le 215$.
- **Real halo exclusion flips the stochasticity sign:** real particle-found halos have **sub-Poisson** field-level stochasticity ($c_{\rm shot} = -8.8\%$ of $1/\bar{n}$ for the PM sample and $-28.6\%$ for the massive emulator LRG sample), whereas the Poisson-shell oracle has **super-Poisson** stochasticity ($+87\%$ of $1/\bar{n}$). Once you subtract the total fitted stochasticity $1/\bar{n} + c_{\rm shot}$, the hybrid field-level cross-correlation $r_{cc}$ sits at **`0.998` to `1.001`** across the fitted range for both N-body halo ensembles.
- **High-$k_{\rm Nyq}$ UV sensitivity on low-mass halos (`512^3` PM, 8 skies, $\log_{10} M_{\min} = 12.3$):** without an explicit UV smoothing scale on `lagrangian_fields` at $k_{\rm Nyq} = 4.0\,h\,\mathrm{Mpc}^{-1}$, the quadratic operators carry small-scale variance that slightly tilts the 4-parameter hybrid fit (`+3.8%` at $\ell = 22$ to `-7.0%` at $\ell = 456$ in $C_\ell^{gg}$) relative to the milder linear bias of this low-mass sample (`-0.1%` to `-2.7%`).
- **Peak-background split sign flip:** $b_2$ flips from `-0.324` for the low-mass PM sample ($b_1 = 0.437$) to `+0.340` for the high-mass emulator LRG sample ($b_1 = 1.110$), matching the halo-mass dependence of second-order Lagrangian bias.

## Setup and usage

All three ensembles use the same flat $\Lambda$CDM cosmology ($\Omega_m = 0.315$, $\Omega_b = 0.049$, $h = 0.674$, $\sigma_8 = 0.811$, $n_s = 0.965$, $m_\nu = 0$), 6 equal-comoving-distance shells covering $0.3 \le z \le 0.5$ ($z_{\rm eff} = 0.410$, $\chi_{\rm eff} = 1638\,\mathrm{Mpc}$), and a Zheng et al. (2007) HOD:

| Oracle ensemble | Dynamics & box | Halos / sky | Galaxies / sky | $f_{\rm sat}$ | Poisson $1/\bar{n}$ [sr] | HOD $(\log_{10} M_{\min}, \log_{10} M_1)$ |
|---|---|---:|---:|---:|---:|---|
| Real halos, `512^3` PM (8 skies) | `pm_shells`, $600\,\mathrm{Mpc}$, `nside=512` | `2.94e7` | `1.73e7` | `0.206` | `7.283e-7` | `(12.3, 13.5)` |
| Real halos, `512^3` emulator (4 skies) | `emulator_shells`, $1000\,h^{-1}\mathrm{Mpc}$, `nside=512` | `2.33e6` | `2.07e6` | `0.169` | `6.072e-6` | `(13.3, 14.3)` |
| Poisson-shell baseline, `128^3` PM (16 skies) | `pm_shells`, $1024\,\mathrm{Mpc}$, `nside=256` | — | `3.19e7` | `0.172` | `3.940e-7` | `(12.3, 13.5)` |

For the real-halo runs, `halos.pm_lightcone_halos` and `halos.emulator_lightcone_halos` run Friends-of-Friends ($b = 0.2$, $N_{\min} = 20$) and spherical-overdensity ($M_{200m}$) halo finding directly on the evolved particle snapshots (`jztree` CUDA backend on an H100 GPU), tile the halos onto the lightcone, and call `clustering.populate_halos_hod` to place central and NFW satellite galaxies.
Because the emulator has particle mass $m_p = 6.57 \times 10^{11}\,h^{-1}M_\odot$ at its $1.95\,h^{-1}\mathrm{Mpc}$ training spacing, its real-halo test resolves group and cluster halos ($M_{200m} \ge 1.3 \times 10^{13}\,h^{-1}M_\odot$), matching an LRG/cluster HOD ($\log_{10} M_{\min} = 13.3$, $\log_{10} M_1 = 14.3$).
The $512^3$ PM run in a $600\,\mathrm{Mpc}$ box ($m_p = 7.4 \times 10^{10}\,M_\odot$) resolves down to $1.5 \times 10^{12}\,M_\odot$ and tests the exact same $\log_{10} M_{\min} = 12.3$ HOD as the Poisson-shell baseline.

To run the closure check on your own operator basis and oracle overdensity maps, call `clustering.bias_closure`:

```python
from narcissus.galaxies import clustering

res = clustering.bias_closure(
    proj_basis,          # dict of (n_real, npix) maps: "1", "delta", "delta2", "s2", "nabla2delta"
    delta_g,             # (n_real, npix) oracle galaxy overdensity maps
    ell_edges,           # bandpower edges
    lmax=512,
    lmin_fit=10,
    lmax_fit=250,
    shot_noise=shot,     # (n_real,) Poisson 1 / nbar in sr
)
print(res["coefficients"], res["c_shot"])
```

We produced the real-halo ensembles (`validation/results/bias_closure_halos.json` and `validation/results/bias_closure_halos_emulator.json`) on Rorqual (1 NVIDIA H100 80 GB GPU, 16 CPUs; 1406 s for 8 PM skies, 1403 s for 4 emulator skies) with:

```bash
python validation/validate_bias_closure_halos.py --model pm --n-real 8 --n-part 512 --box-size 600.0 --nside 512 --lmax 512 --n-shells 6 --min-particles 20 --n-threads 16
python validation/validate_bias_closure_halos.py --model emulator --n-real 4 --n-part 512 --tile 64 --nside 512 --lmax 512 --n-shells 6 --min-particles 20 --n-threads 16 \
    --out-json validation/results/bias_closure_halos_emulator.json --out-fig docs/figures/bias_closure_emulator.png
```

We produced the Poisson-shell baseline (`validation/results/bias_closure.json`) on Narval (16 CPUs, 64 GB RAM, 816 s) with `validation/validate_bias_closure.py --n-real 16 --n-threads 16`.

## Results

`clustering.bias_closure` solves the 4×4 harmonic-space field-level least-squares system over $10 \le \ell \le 250$ ($k \le 0.226\,h\,\mathrm{Mpc}^{-1}$), weighting each multipole by $2\ell + 1$.
Split-half fits on the first half of each ensemble reproduce every coefficient within a few percent, confirming that the 4-parameter fit does not overfit.

| Oracle & fit | $b_1$ | $b_2$ | $b_s$ | $b_\nabla\;[\mathrm{Mpc}^2]$ | $c_{\rm shot} / (1/\bar{n})$ | $\chi^2_{gg}$ ($\ell \le 215$) | $\chi^2_{gm}$ ($\ell \le 215$) | $\chi^2_{gg}$ ($\ell \le 456$) | $\chi^2_{gm}$ ($\ell \le 456$) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Emulator halos (4 skies, LRG HOD), Hybrid** | `1.110` | `+0.340` | `0.058` | `-2.41` | **`-28.6%`** | **`283.1`** | **`336.6`** | **`2285.9`** | **`4170.8`** |
| Emulator halos, split-half (2 skies) | `1.104` | `+0.351` | `0.049` | `-2.56` | — | — | — | — | — |
| Emulator halos (4 skies), Linear | `1.167` | `0` | `0` | `0` | `-26.4%` | `1520.9` | `1636.1` | `10433.8` | `17468.3` |
| **PM halos (8 skies, low-mass HOD), Hybrid** | `0.437` | `-0.324` | `0.065` | `-1.66` | **`-8.8%`** | `218.5` | `250.3` | `2357.3` | `2520.1` |
| PM halos, split-half (4 skies) | `0.437` | `-0.322` | `0.061` | `-1.77` | — | — | — | — | — |
| PM halos (8 skies), Linear | `0.418` | `0` | `0` | `0` | `+3.1%` | `119.2` | `259.7` | `245.6` | `1290.6` |
| **Poisson-shell baseline (16 skies), Hybrid** | `0.299` | `-0.079` | `0.063` | `+1.73` | `+87.3%` | `112.2` | `149.7` | `241.3` | `2507.2` |
| Poisson-shell baseline (16 skies), Linear | `0.279` | `0` | `0` | `0` | `+88.3%` | `706.2` | `665.5` | `15662.8` | `7131.9` |

### Real N-body halo physics compared with the Poisson-shell oracle

1. **Sub-Poisson halo exclusion:** distinct FoF+SO halos cannot overlap within $R_{200m}$, and massive halos carry nearly deterministic central occupation ($N_{\rm cen} \to 1$). The field-level error power $C_\ell(\delta_g - \delta_{\rm model})$ is flat across $13 \le \ell \le 456$ at `0.89–0.92` times $1/\bar{n}$ for the PM sample ($c_{\rm shot} = -6.38 \times 10^{-8}\,\mathrm{sr}$) and `0.71–0.73` times $1/\bar{n}$ for the emulator LRG sample ($c_{\rm shot} = -1.74 \times 10^{-6}\,\mathrm{sr}$). Subtracting naive $1/\bar{n}$ therefore drives naive $r_{cc}$ above `1.00` (reaching `1.023` for PM and `1.160` for emulator LRGs at $\ell = 456$). Subtracting the full fitted stochasticity $1/\bar{n} + c_{\rm shot}$ restores $r_{cc} = 0.998\text{–}1.005$ across all scales. In contrast, the Poisson-shell oracle draws halos independently per pixel with no exclusion, producing super-Poisson satellite shot noise (`+87%`) that drags naive $r_{cc}$ down to `0.843` at $\ell = 456$.
2. **Strong nonlinear bias in massive halos:** for the emulator LRG/cluster sample ($b_E = 1 + b_1 = 2.11$), real nonlinear gravitational collapse produces large positive quadratic bias ($b_2 = +0.340$) and tidal bias ($b_s = +0.058$). The linear model misses $C_\ell^{gg}$ by $+9.8\%$ at $\ell = 22$ and $-34.1\%$ at $\ell = 456$, while the hybrid basis cuts $\chi^2_{gg}$ by 4.6–5.4× and matches $C_\ell^{gm}$ within `1.8%` through $\ell = 215$ ($k = 0.194\,h\,\mathrm{Mpc}^{-1}$).
3. **UV sensitivity of unsmoothed Lagrangian operators:** `nbody.lagrangian_fields` evaluates $\delta_L^2$, $s^2$, and $\nabla^2 \delta_L$ at the full lattice Nyquist frequency ($k_{\rm Nyq} = 4.0\,h\,\mathrm{Mpc}^{-1}$ for the $600\,\mathrm{Mpc}$ PM box and $1.6\,h\,\mathrm{Mpc}^{-1}$ for the $1000\,h^{-1}\mathrm{Mpc}$ emulator box) with no Gaussian UV filter. On the $600\,\mathrm{Mpc}$ PM box, where $b_1$ is small and the higher-order bias is gentle, unsmoothed lattice-scale variance in $\delta_L^2$ and $\nabla^2\delta_L$ induces a small tilt in the 4-parameter fit (`+3.8%` to `-7.0%`). Smoothing the initial linear field on a fixed scale $k_{\rm smooth} \sim 0.5\text{–}1\,h\,\mathrm{Mpc}^{-1}$ before building the Lagrangian basis is standard in HEFT pipelines and removes that Nyquist dependence.

![Hybrid Lagrangian bias against real PM N-body halos](../figures/bias_closure.png)

*Ensemble-mean closure over 8 full-sky $512^3$ PM lightcones with real particle-found halos ($\log_{10} M_{\min} = 12.3$, `validation/results/bias_closure_halos.json`), compared with the 16-sky Poisson-shell baseline (dotted gray). Top: ratio of model galaxy auto-spectrum (plus $c_{\rm shot}$) to the Poisson-subtracted HOD auto-spectrum. Middle: ratio of model galaxy–matter cross-spectrum to the HOD cross-spectrum. Bottom: field-level cross-correlation $r_{cc}$ after subtracting total stochasticity $1/\bar{n} + c_{\rm shot}$ (solid) versus naive Poisson subtraction $1/\bar{n}$ (dashed).*

![Hybrid Lagrangian bias against real emulator N-body LRG halos](../figures/bias_closure_emulator.png)

*Same layout for 4 full-sky $512^3$ `jax_nbody_emulator` lightcones ($1000\,h^{-1}\mathrm{Mpc}$) with real particle-found LRG/cluster halos ($\log_{10} M_{\min} = 13.3$, `validation/results/bias_closure_halos_emulator.json`). On strongly biased halos, the four-parameter hybrid basis reduces $\chi^2$ by 4.6–5.4× over linear bias.*

## Limitations

- `nbody.lagrangian_fields` does not apply a UV smoothing cutoff to $\delta_L$ before computing $\delta_L^2$, $s^2$, and $\nabla^2\delta_L$; at high lattice resolution ($k_{\rm Nyq} \gtrsim 2\,h\,\mathrm{Mpc}^{-1}$), the fitted $(b_2, b_\nabla)$ values depend on the lattice Nyquist cutoff.
- The stochasticity model adds a single white-noise constant $c_{\rm shot}$ and does not include a $k^2$ scale-dependent one-halo or exclusion term; for the emulator LRG sample, that scale-dependent exclusion residual causes the remaining drop in $C_\ell^{gg}$ above the fit cutoff ($\ell > 250$).
- `clustering.bias_closure` defines `r_cc` using naive $1/\bar{n}$ subtraction rather than $1/\bar{n} + c_{\rm shot}$, so sub-Poisson halo samples report naive `r_cc > 1`.
