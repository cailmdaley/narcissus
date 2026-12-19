# Millimeter foregrounds in CMB lensing × galaxies

The CIB, radio sources, and tSZ at 150 GHz bias a temperature-only CMB-lensing reconstruction.
We run the end-to-end pipeline on two lightcone suites at 150 GHz (8 realizations each, 30° polar cap, $30 \le \ell \le 2500$, $L \le 1500$):

1. **Real N-body particle-halo lightcones (`validation/study_mm_foreground_bias_halos.py`):** $512^3$ particle-mesh (PM) lightcones (`fields.nbody.pm_shells`) with real FoF+SO halos (`fields.halos.pm_lightcone_halos`), where every halo's tSZ, CIB, radio emission, and HOD galaxies sit directly on the collapsed dark-matter peaks that lens the CMB.
2. **Lognormal-shell baseline (`validation/study_mm_foreground_bias.py`):** lognormal matter shells with Poisson-drawn linear-bias halos (`galaxies.clustering.sample_halo_galaxies`).

Over $100 \le L < 1000$ on the real N-body halo lightcones, the combined 150 GHz foregrounds lower $C_L^{\hat\kappa g}$ by **$1.79 \pm 0.13\%$** for a Euclid-like galaxy sample and **$1.92 \pm 0.17\%$** for real HOD galaxies hosted by the same N-body halos (matching the lognormal baseline's $1.85 \pm 0.44\%$ within errors, with 3× smaller scatter).
Three physical effects emerge clearly once real collapsed N-body halos drive the lightcone:

- **150 GHz CIB–tSZ cross-bispectrum cancellation:** CIB ($\Delta T > 0$) and tSZ ($\Delta T < 0$) inhabit the same collapsed halos, so their cross-term $2Q(\mathrm{CIB}, \mathrm{tSZ}) \times g$ contributes **$+0.78 \pm 0.03\%$** (Euclid $g$) and **$+0.71 \pm 0.02\%$** (HOD $g$), cancelling roughly 30% of the sum of the individual CIB and tSZ biases.
- **Extended-profile residual after point-source hardening:** point-source hardening cuts $Q(f, f) \times g$ by 84%, but leaves a statistically significant residual (**$-0.27 \pm 0.07\%$** for Euclid $g$ and **$-0.32 \pm 0.05\%$** for HOD $g$ over $100 \le L < 1000$, rising to **$-0.54 \pm 0.10\%$** and **$-0.59 \pm 0.07\%$** at $L = 1225$) because resolved 1-halo tSZ pressure profiles and clustered 1-halo CIB sub-halos are not delta-function point sources.
- **Exact parity cancellation of $2Q(T, f) \times g$:** because the lensed primary CMB $T(\hat{n}) = T_u(\hat{n} + \nabla\phi)$ is odd under $T_u \to -T_u$ while $\phi$, $f$, and $g$ are even, $\langle 2Q(T, f) \times g \rangle$ vanishes identically in expectation to all orders in lensing—even when every halo lenses the CMB directly. Both galaxy samples verify this to $<0.7\sigma$ ($-0.11 \pm 0.16\%$ for Euclid $g$, $-0.02 \pm 0.17\%$ for HOD $g$).

This study joins [`nbody`](../tools/nbody.md), [`halos`](../tools/halos.md), [`extragalactic`](../tools/extragalactic.md), [`baryonify`](../tools/baryonify.md), [`cmb`](../tools/cmb.md), [`cmb_hardening`](../tools/cmb_hardening.md), and [`clustering`](../tools/clustering.md) end to end, and serves as a demonstration at $\ell_{\max} = 2500$ rather than a survey forecast.

## Setup

Each of the 8 real N-body halo realizations contains:

1. **Particle-mesh lightcone:** $512^3$ particles in a $700\,\mathrm{Mpc}$ periodic box (`mesh_factor = 2`, 14 equal-comoving-distance shells to $z = 4$, painted at `nside = 2048` and downgraded to `1024`), Born CMB convergence $\kappa$ from the same shells, plus a Gaussian high-$z$ tail beyond $z = 4$.
2. **Real N-body halos:** `halos.pm_lightcone_halos` finds distinct FoF+SO halos directly in the evolved particles (`min_particles = 12`, $M_{200m} \ge 1.4 \times 10^{12}\,M_\odot$) and tiles them in a $30°$ polar cap ($f_{\rm sky} = 0.067$), yielding **$6.41 \times 10^7$ halos** per realization (**$2.28 \times 10^6$ clusters** with $M_{200c} > 10^{13}\,M_\odot$).
3. **Extragalactic millimeter maps at 150 GHz:** CIB and radio emission from `extragalactic` with every source brighter than 5 mJy removed (perfect masking), and tSZ from `baryonify.paint_shell` with the S19 gas model for $M_{200c} > 10^{13}\,M_\odot$ through `extragalactic.y_to_temperature`, mean-subtracted in the cap. At $\ell = 2500$, the spectra are $D_\ell = 13.53$ (CIB), $1.33$ (tSZ), and $0.52$ (radio) $\mu\mathrm{K}^2$. Direct foreground–$\kappa_{\rm true}$ correlation coefficients $r(L) = C_L^{f\kappa} / \sqrt{C_L^{ff} C_L^{\kappa\kappa}}$ reach **`+0.89`** ($L = 42$) to **`+0.60`** ($L = 1225$) for CIB, **`-0.32`** to **`-0.29`** for tSZ, and **`+0.45`** to **`+0.08`** for radio.
4. **Lensed CMB and quadratic estimators:** lensed CMB with a 1.4 arcmin beam and $6\,\mu\mathrm{K}\text{-arcmin}$ white noise, reconstructed with the plain TT quadratic estimator and the point-source-hardened estimator over $30 \le \ell \le 2500$ out to $L = 1500$. Without foregrounds, the plain estimator recovers $C_L^{\kappa g}$ to `1.0003` (Euclid $g$) and `0.9976` (HOD $g$) over $100 \le L < 1000$.
5. **Two galaxy tracers in the same cap:** (a) a Euclid-like sample from `clustering.sample_galaxies` with $b(z) = 1 + 0.8z$ (`9.96e6` galaxies), and (b) real halo-hosted HOD galaxies from `clustering.populate_halos_hod` ($\log_{10} M_{\min} = 12.2$, $\log_{10} M_1 = 13.5$, $z < 2.0$, `2.41e7` galaxies) sitting inside the exact same N-body halos as the CIB, tSZ, and radio emission.

The bias of a foreground $f$ is $\hat\kappa[T + f] \times g - \hat\kappa[T] \times g$ on the same CMB, noise, and galaxies, cancelling $\kappa \times g$ cosmic variance.
We split each bias into $Q(f, f) \times g$ (reconstruction from foregrounds alone) and the remainder $2Q(T, f) \times g$.

## Results

![Correlated N-body halo foreground bias by component, cross-cancellation, and hardening](../figures/extragalactic_bias_halos.png)

*8-realization mean and standard error of $\Delta C_L^{\hat\kappa g} / C_L^{\kappa g}$ on $512^3$ N-body particle-halo lightcones (`validation/results/extragalactic_bias_halos.json`). Left: each 150 GHz foreground alone, all together, and all with the point-source-hardened estimator (Euclid-like $g$). Center: plain TT $Q(f, f)$ decomposed into CIB, tSZ, their opposite-sign cross-term $2Q(\mathrm{CIB}, \mathrm{tSZ})$ (`+0.78%`), and the zero-mean parity term $2Q(T, f)$. Right: plain and point-source-hardened $Q(f, f)$ for Euclid-like $g$ versus real halo-hosted HOD $g$, showing the rising high-$L$ extended-profile residual after hardening.*

Fractional bias of $C_L^{\hat\kappa g}$ summed over $100 \le L < 1000$:

| Foreground & term | N-body halos, Euclid $g$ | N-body halos, HOD $g$ | Lognormal baseline, Euclid $g$ |
|---|---:|---:|---:|
| CIB (plain TT) | $-1.84 \pm 0.14\%$ | $-2.06 \pm 0.16\%$ | $-1.97 \pm 0.49\%$ |
| CIB, $Q(f, f)$ | $-1.78 \pm 0.07\%$ | $-2.02 \pm 0.06\%$ | — |
| tSZ, S19 (plain TT) | $-0.72 \pm 0.10\%$ | $-0.56 \pm 0.09\%$ | $-0.74 \pm 0.08\%$ |
| tSZ, $Q(f, f)$ | $-0.68 \pm 0.03\%$ | $-0.59 \pm 0.03\%$ | — |
| Radio, $S < 5$ mJy (plain TT) | $-0.09 \pm 0.04\%$ | $-0.08 \pm 0.04\%$ | $-0.10 \pm 0.05\%$ |
| $2Q(\mathrm{CIB}, \mathrm{tSZ})$ cross cancellation | **$+0.78 \pm 0.03\%$** | **$+0.71 \pm 0.02\%$** | — |
| **All (plain TT)** | **$-1.79 \pm 0.13\%$** | **$-1.92 \pm 0.17\%$** | **$-1.85 \pm 0.44\%$** |
| All, $Q(f, f)$ term | $-1.68 \pm 0.06\%$ | $-1.90 \pm 0.05\%$ | $-1.80 \pm 0.07\%$ |
| All, $2Q(T, f)$ term (parity zero) | $-0.11 \pm 0.16\%$ | $-0.02 \pm 0.17\%$ | $-0.05 \pm 0.40\%$ |
| **All (point-source hardened TT)** | **$-0.31 \pm 0.19\%$** | **$-0.38 \pm 0.15\%$** | **$-0.32 \pm 0.35\%$** |
| Hardened, $Q(f, f)$ extended-profile residual | **$-0.27 \pm 0.07\%$** | **$-0.32 \pm 0.05\%$** | — |
| Hardened, $2Q(T, f)$ term (parity zero) | $-0.05 \pm 0.22\%$ | $-0.06 \pm 0.18\%$ | — |

The $Q(f, f)$ term is negative because the quadratic estimator reads excess small-scale power as negative convergence: galaxies sit in the same halos as CIB and tSZ sources, so the modulated source power anti-correlates with $g$.
At 150 GHz, positive CIB emission and negative tSZ decrements occupy the same halos, so the mixed term $2Q(\mathrm{CIB}, \mathrm{tSZ}) \times g$ is positive ($+0.71\%$ to $+0.78\%$), partially offsetting the auto-bispectra.
Point-source hardening projects out a white point-source power modulation and removes the bulk of $Q(f, f)$, but leaves an extended-profile residual that grows with $L$ (`-0.21%` at $L = 200$ to `-0.54%` at $L = 1225$ for Euclid $g$; `-0.26%` to `-0.59%` for HOD $g$).

For reference, the earlier lognormal-shell figure (`validation/results/extragalactic_bias.json`) is retained below:

![Lognormal baseline foreground bias](../figures/extragalactic_bias.png)

We produced the 8 real N-body halo realizations (`validation/results/extragalactic_bias_halos.json`) on Rorqual (1 NVIDIA H100 80 GB GPU + 16 CPUs, 16.4 minutes per realization: 283 s PM lightcone, 297 s FoF+SO halo finding, 381 s foreground painting, 28 s CMB lensing and QE) with:

```bash
python validation/study_mm_foreground_bias_halos.py --n-seeds 8 --n-part 512 --box-size 700.0 --nside-paint 2048 --min-particles 12 --n-threads 16
```

`validation/study_mm_foreground_bias.py run 0 8` produces the lognormal baseline in about 40 minutes per realization on 2 CPU threads under 4 GB.

## Survey-scale study (`nside = 2048`, $\ell_{\max} = 3000$, calibrated Battaglia tSZ)

To test SPT-3G / ACT / Euclid multipoles with realistic tSZ amplitude, `validation/study_mm_foreground_bias_2048.py` upgrades the same pipeline to `nside = 2048`, $\ell_{\rm CMB} \in [30, 3000]$, $L_{\max} = 2000$ on a $25°$ cap ($f_{\rm sky} = 0.047$, $5.78 \times 10^7$ halos per realization, 4 realizations, 12 CPU threads, 23.8 GiB peak RSS), paints tSZ with `baryonify.halo_table(..., model="battaglia")` (matching Battaglia 2012 AGN pressure), and compares five temperature estimators: plain TT, point-source hardened (PSH), profile hardened (PRH, with $u_\ell \propto \sqrt{C_\ell^{\rm tSZ}}$), ideal tSZ-free cleaned gradient (GC ideal), and realistic 217 GHz tSZ-nulled cleaned gradient (GC 217 GHz, $12\,\mu\mathrm{K}$-arcmin noise, carrying 217 GHz CIB + radio).

At $\ell = 3000$, the painted foreground power is $D_{3000} = 11.42\,\mu{\rm K}^2$ (tSZ 150 GHz), $30.37\,\mu{\rm K}^2$ (CIB 150 GHz), $1.07\,\mu{\rm K}^2$ (radio $< 5$ mJy, 150 GHz), and $202.06\,\mu{\rm K}^2$ (CIB 217 GHz).

![Survey-scale foreground bias and mitigation at nside 2048 and lmax 3000](../figures/mm_foreground_bias_2048.png)

*Fractional bias on $C_L^{\hat\kappa g}$ at `nside = 2048`, $\ell_{\max}^{\rm CMB} = 3000$, 150 GHz (4 realizations, mean and standard error). Left: plain TT by component. Center: mitigation on calibrated Battaglia tSZ alone. Right: mitigation on all foregrounds combined.*

Integrated fractional bias over $100 \le L < 1500$ (and $N_L^{(0)} / N_L^{(0),\rm TT}$ noise penalty at $L = 500$):

| Estimator | $N_{500}^{(0)} / N_{500}^{(0),\rm TT}$ | tSZ alone | All foregrounds (tSZ + CIB + radio) |
|---|---:|---:|---:|
| Plain TT | 1.00 | $-11.34 \pm 1.11\%$ | $-11.94 \pm 1.03\%$ |
| Point-source hardened (PSH) | 1.23 | $-1.04 \pm 0.37\%$ | $-0.69 \pm 0.34\%$ |
| Profile hardened (PRH, $u_\ell^{\rm tSZ}$) | 1.33 | $+0.75 \pm 0.35\%$ | $+1.35 \pm 0.25\%$ |
| Cleaned gradient (ideal tSZ-free) | 1.00 | $-0.36 \pm 1.57\%$ | $-4.53 \pm 1.49\%$ |
| Cleaned gradient (217 GHz leg) | 1.24 | $-0.35 \pm 0.78\%$ | $-7.86 \pm 3.49\%$ |

Raising $\ell_{\max}$ from 2500 to 3000 and calibrating tSZ to Battaglia (2012) increases the plain TT bias from $-1.85\%$ to $-11.94\%$ (CIB alone is $-6.29 \pm 0.61\%$, radio is $-0.33 \pm 0.06\%$; partial cancellation between negative tSZ and positive CIB at 150 GHz makes the combined bias smaller than the sum of components; $Q(f, f)$ accounts for $-12.34 \pm 1.21\%$ and $2Q(T, f)$ for $+0.40 \pm 0.37\%$).
All four mitigation methods suppress tSZ alone by $11\text{–}32\times$.
On combined foregrounds, however, point-source hardening performs best ($-0.69 \pm 0.34\%$) because it projects out compact high-$z$ tSZ and point-like CIB simultaneously; a raw 217 GHz tSZ-nulled gradient leg cancels tSZ ($-0.35\%$) but leaves a $-7.86 \pm 3.49\%$ bias from the $6.7\times$ stronger 217 GHz CIB unless CIB is also deprojected or hardened.
Results are stored in `validation/results/mm_foreground_bias_2048.json`.

## Limitations

- **Parity and auto-spectrum terms:** the exact $T_u \to -T_u$ parity cancellation of $\langle 2Q(T, f) \times g \rangle$ holds for lensed primary CMB $T$; secondary anisotropies correlated with large-scale structure (ISW, Rees-Sciama, or kSZ) break that symmetry and are omitted here. Likewise, the one-halo foreground–lensing correlation $\langle \kappa f f \rangle$ enters the lensing **auto-spectrum** $C_L^{\hat\kappa\hat\kappa}$ (primary bispectrum $2\langle \kappa Q(f, f)\rangle$) and secondary bispectrum $\langle Q(T, f) Q(T, f)\rangle$, which are even in $T_u$ and not shown in $C_L^{\hat\kappa g}$.
- **S19 vs Battaglia gas & halos:** the real N-body halo suite uses S19 tSZ at `nside = 1024`, $\ell_{\max} = 2500$ (lower tSZ power than Battaglia 2012), whereas the `nside = 2048`, $\ell_{\max} = 3000$ survey-scale suite uses calibrated Battaglia tSZ on linearly biased Poisson halos (`sample_halo_galaxies`). Combining both (Battaglia tSZ on $512^3$ N-body halos at `nside = 2048`, $\ell_{\max} = 3000$) will sharpen the high-$L$ extended-profile hardened residual.
- **Masking and foreground omissions:** source masking above 5 mJy is perfect (real masks and inpainting add their own response), and kSZ, galactic dust, and multi-frequency ILC combinations are not included.
