# Pre-Measurement Physical Prediction & Pass Lines

Written **before** fetching or measuring DES Y6 star residuals or Gaia DR4/DR3 matches.

## 1. Data Availability
- **DES Y6 reserve PSF stars** (`piff_y6a2_v3_public_final.h5`, 109.8M rows, 54.0 GB on OSN mirror) are **public** with contiguous uncompressed HDF5 datasets readable by HTTP byte-range requests (`T_DATA/MODEL`, `G1/G2_DATA/MODEL`, `T4_DATA/MODEL`, `G41/G42_DATA/MODEL`, `G/R/I/Z_MAG`, `GAIA_STAR`, `GAIA_SOURCE_ID`, `COADD_OBJECT_ID`, `EXPNUM`, `CCDNUM`, `BAND`, `RA`, `DEC`).
- **Gaia DR4** (`gaiadr4.gaia_source`, `gaiadr4.all_source_flags`) and **Gaia DR3** (`gaiadr3.gaia_source`) are **public** and live on ESA TAP (`gea.esac.esa.int/tap-server/tap`).
- To stay well under epona's 2 GB download cap and 40 GB free-disk floor, we range-read the first 10,000,000 rows (~1.13 GB HTTP transfer) of `/reserve` and retain three sky boxes (~205 deg² total) spanning Galactic latitude $|b| \approx 40^\circ, 60^\circ, 85^\circ$ (~477,000 star-exposures, ~50 MB on disk), plus complete Gaia DR4 and DR3 tables over the same three boxes (~50 MB total).

## 2. First-Principles Prediction from Binary Demographics
For an unresolved binary of angular separation $s$ and flux ratio $q = F_2/F_1 \le 1$, the second-moment excess along the binary axis is $\Delta Q_\parallel = \eta(q)\,s^2$ with $\eta(q) = q/(1+q)^2 \le 1/4$. In DES Y6's HSM shear convention ($g \approx e_{\rm dist}/2$), convolved with a typical DECam PSF ($T_{\rm PSF} \approx 0.33\text{ arcsec}^2$, $\text{FWHM} \approx 0.95''$, which is $\sim 2.2\times$ larger in $T$ than UNIONS MegaCam's $0.15\text{ arcsec}^2$):
$$\frac{\delta T}{T_{\rm PSF}} \approx \frac{\eta s^2}{T_{\rm PSF}}, \qquad |\delta g_2| \approx \frac{1}{2}\frac{\eta s^2}{T_{\rm PSF}}.$$
- Because DES Y6's `GAIA_STAR == 1` selection already removes >1″ EDR3 multiples (`GAIA_STAR == 5`) and extreme sizes (`GAIA_STAR == 3`), surviving binaries are concentrated at $s \lesssim 0.6''$ (`~0.5–1.5%` sub-`0.16''` + `~0.5–1.0%` `0.16–0.5''`).
- Scaling from UNIONS (`T_PSF ≈ 0.15 arcsec²`, where Gaia DR4 Cut A removed `2.26 × 10⁻⁶` repeating variance and `RUWE > 1.4` gave $|E_+| = 14.6 \times 10^{-3}$) by $T_{\rm UNIONS}/T_{\rm DES} \approx 0.45$ (linear in $\delta g$) and $(T_{\rm UNIONS}/T_{\rm DES})^2 \approx 0.21$ (quadratic in variance):
  1. **Directional IPD alignment** (`E+ = <δg1 cos 2φ_IPD + δg2 sin 2φ_IPD>`):
     - `RUWE > 1.4`: $|E_+| \approx 3\text{–}7 \times 10^{-3}$ (opposite sign in DR4 vs DR3 due to the 90° scan-angle phase convention flip).
     - `ipd_frac_multi_peak > 2`: $|E_+| \approx 8\text{–}15 \times 10^{-3}$.
     - `sep2_dr4 < 0.8''`: $|E_+| \approx 10\text{–}25 \times 10^{-3}$ and $\delta T/T \approx +2\text{–}8\%$.
  2. **Repeating star-attached variance** $\sigma_{\rm att,g}^2$: Calibrated Gaia DR4 Cut A (`~0.7–1.5%` stars) should remove $\Delta \sigma_{\rm att,g}^2 \approx 0.3\text{–}1.0 \times 10^{-6}$ (rms `0.55–1.0 × 10⁻³`), or `~15–40%` of DES's star-attached repeating floor.
  3. **Fourth-moment residuals (`q4 = G4_data - G4_model`) & DES Y6 $\beta_4$ mismatch (`1.94 ± 0.28` vs `0.07 ± 0.13`):**
     - Binaries should also show strong directional alignment in `q4` ($|\delta g_4 / \delta g_2| \sim 1.5\text{–}2.5$) and excess per-star `Var(q4)`.
     - **Crucially, binaries should NOT explain DES Y6's large-scale $\beta_4$ mismatch:** binary position angles are uncorrelated across the sky, so removing binaries can only change $\rho(q_4, q_4)$ at zero-lag and small CCD-fit scales ($\theta < 5'$), NOT the $\theta > 10'$–$100'$ correlation where $\beta_4$ lives (predicted $|\Delta \rho(q_4, q_4)| < 10^{-7}$ at $\theta > 10'$).
  4. **Faint (`m_r >= 16.5`) vs bright (`m_r < 16.5`) stars & negative $\gamma_t$ (`-1.5e-5` at `3–10'`):**
     - Faint stars (`m_r >= 16.5`, 97.9% of reserve stars) reach past Gaia's $G \approx 20.5$ completeness cliff; Gaia-flagged binaries should drive a measurable share of repeating PSF residuals in `16.5 <= m_r < 20.5`, while `m_r >= 20.5` remains unvetoed.
     - Because binaries are ~1–3% of stars with random orientations, they **cannot** explain an isotropic negative $\gamma_t = -1.5 \times 10^{-5}$ at `3–10'` around all faint stars unless selection mimics stellar-density weighting (tested via our `(m_r, g-i, RA/Dec)` matched control).

## 3. Detection Power & Pass Lines
With ~477,000 DES Y6 star-exposures (~3,000–6,000 `RUWE > 1.4` star-exposures, single-epoch $\sigma_g \approx 0.015$):
- Expected error on `E+` for `RUWE > 1.4`: $\sigma(E_+) \approx 2.4 \times 10^{-4}$ → **12–30σ detection power**.
- **Pass line (binary imprint in DES Y6 PSF residuals):** $|E_+| > 5\sigma$ with opposite sign between Gaia DR3 and DR4, null $45^\circ$ B-mode $|B_+| < 3\sigma$, null opposite-chirality $|E_-| < 3\sigma$, and null clean-single-star control $|E_+^{\rm ctrl}| < 3\sigma$.
- **Pass line (binaries explaining faint-star PSF variance or $\beta_4$):** Matched-control-subtracted reduction in $\sigma_{\rm att,g}^2$, $\rho_1$, or $\rho(q_4, q_4)$ at $> 3\sigma$ (sky jackknife) accounting for $> 20\%$ of the target excess.
