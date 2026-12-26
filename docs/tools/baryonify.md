# `baryonify`: baryonification and gas painting of shells around halos

`baryonify` corrects an N-body shell for baryons at the map level, halo by halo, and paints the hot gas of the same halos onto maps.
It reimplements in JAX the map-level algorithm of BaryonForge (Anbajagane, Pandey & Chang 2024), with three halo profile sets:

- Schneider et al. (2019) (`model="s19"`, `S19_PARAMS`, and the Battaglia-calibrated tSZ preset `S19_TSZ_PARAMS`);
- Schneider et al. (2025, [arXiv:2507.07892](https://arxiv.org/abs/2507.07892); `model="s25"`, `S25_PARAMS`, used for map-level SZ painting in Kovač et al. 2026, [arXiv:2611.21733](https://arxiv.org/abs/2611.21733));
- Battaglia et al. (2012, 2016) AGN gas profiles (`model="battaglia"`, `BATTAGLIA_PARAMS`), matching Websky and XGPaint for Compton-$y$ and optical depth $\tau$ with zero matter displacement.

`halo_table` tabulates three quantities on a grid of redshift, $M_{200c}$, and concentration from one parameter set:

- the radial displacement that turns the projected mass of a dark-matter-only halo into the baryonified one,
- the projected Compton-$y$ from hydrostatic or Battaglia thermal pressure,
- the projected Thomson optical depth $\tau$.

In `model="s25"`, total matter includes relaxed collisionless matter (non-iterative relaxation), central and satellite stars, hot gas, and cold inner gas, while $y$ and $\tau$ use only the ionized hot-gas phase.

`baryonify_shell` moves the content of each pixel by the summed displacements of the halos around it (redistributing in checkpointed pixel chunks so `nside = 4096` stays within GPU memory), and conserves mass exactly.
`paint_shell` sums projected profiles at pixel centers (with optional signed per-halo `weights`).
`paint_ksz` paints the kinetic Sunyaev-Zel'dovich (kSZ) temperature shift $\Delta T_{\rm kSZ} = -T_{\rm CMB} \sum_h \tau_h(\theta) v_{{\rm los}, h} / c$ (default output in $\mu\text{K}$, positive $v_{\rm los}$ receding).
For lightcones without particle velocities, `linear_velocity_cls` computes exact non-Limber linear-theory angular spectra $(C_\ell^{\delta\delta}, C_\ell^{v\delta}, C_\ell^{vv})$ from the linear continuity equation, `linear_velocity_shells` draws constrained Gaussian line-of-sight velocity maps (in $\text{km}\,\text{s}^{-1}$) correlated with the matter shells, `linear_velocity_rms` returns the 3D linear-theory one-dimensional velocity RMS $\sigma_{v,\mathrm{lin}}(z)$ (optionally filtered with a spherical top hat at the halo Lagrangian radius $R_L(M)$ when you pass `M`), and `halo_velocities` interpolates a velocity map at halo positions.
Because radial shell averaging and the multipole cut remove part of the variance, pass `cosmo`, `z`, `M`, `cl_vv[i, i]`, and standard-normal per-halo `latents` to `halo_velocities` to add an independent residual of variance $\max(\sigma_{v,\mathrm{lin}}(z, M)^2 - \sum_\ell \frac{2\ell+1}{4\pi} C_\ell^{vv}, 0)$, restoring the finite-size halo linear-theory variance without altering the cross-correlation with the density shells.
This velocity field is strictly a linear-theory approximation; it omits correlations of the unresolved residual between neighboring halos, nonlinear bulk-flow damping, and small-scale nonlinear velocity dispersion.
Everything from the profile parameters (and `v_los`) to the maps is differentiable, and the reverse pass doesn't store per-pair intermediates.
[`baryons`](baryons.md) suppresses the power spectrum; `baryonify` also changes the peaks and the one-point probability density function (PDF), but it needs halos.

**`narcissus` has no halo finder.**
For both operations, use an external halo lightcone from the same simulation as the shell.
Halos from [`sample_halo_galaxies`](clustering.md) are linearly biased Poisson draws, not the collapsed structures of the shell itself.
They're fine for painting $y$ and $\tau$.
Don't pass them to `baryonify_shell`, which would push mass out of places that contain no halo.
Their cross-correlation with the matter also lacks the one-halo term.
Their masses are $M_{200m}$, so convert them to $M_{200c}$.

## Usage

```python
from narcissus.fields import baryonify as bfy

pairs = bfy.halo_pairs(cosmo, nside, theta, phi, z, M)               # host, once per catalog
paint_pairs = bfy.halo_pairs(cosmo, nside, theta, phi, z, M, min_pixels=0)
table = bfy.halo_table(bfy.S25_PARAMS, cosmo, z_nodes, M_nodes, c_nodes,
                       proj_cutoff=(chi_hi - chi_lo) / 2, model="s25")  # or S19_PARAMS, S19_TSZ_PARAMS, BATTAGLIA_PARAMS
shell_bary = bfy.baryonify_shell(shell, pairs, table, z, M, c)
y = bfy.paint_shell(paint_pairs, table, z, M, c, field="y")
ksz = bfy.paint_ksz(paint_pairs, table, z, M, c, v_los)              # microkelvin; v_los in km/s

# Optional linear-theory velocities when the lightcone lacks particle velocities
cl_dd, cl_vd, cl_vv = bfy.linear_velocity_cls(cosmo, windows, lmax=192)
v_maps = bfy.linear_velocity_shells(delta_shells, cl_dd, cl_vd, cl_vv, latents, lmax=192)
eta = jax.random.normal(key, theta.shape)
v_los_lin = bfy.halo_velocities(v_maps[i], theta, phi, cosmo=cosmo, z=z, M=M, cl_vv=cl_vv[i, i], latents=eta)

# What a disc-minus-ring aperture on a CMB map measures for halo h, microkelvin arcmin^2;
# iz, im, ic are its nodes in the table and chi_h its comoving distance in Mpc
signal = -bfy.T_CMB_UK * v_los[h] / 299792.458 * bfy.aperture_photometry(
    table.r, table.tau[iz, im, ic], chi_h, theta_arcmin, beam_fwhm_arcmin=1.4)
```

`aperture_photometry` integrates a projected profile inside a disc and subtracts the ring of equal area around it, after a Gaussian beam.
It treats the beam exactly on a flat sky.
Compare it with stacked kinetic or thermal Sunyaev-Zel'dovich (tSZ) measurements to constrain the gas parameters; it's linear in the profile and differentiable.

Units are comoving Mpc and $M_\odot$ without $h$.
`baryonify_shell` and `paint_shell` interpolate the table multilinearly and clamp at its edges, so choose nodes that cover the catalog.
For the validation below, 2 redshifts × 20 masses × 6 concentrations per shell were enough.

## Validation

We compared `baryonify` with BaryonForge (c0326f6) on the BaryonForge example particle shell at `nside` 1024 ($0.213 < z < 0.240$), with 18,512 halos above $10^{14}\,M_\odot$ and 50.4 million halo–pixel pairs within $20 R_{200c}$.

- The pixel disks match `healpy.query_disc` exactly.
- Against BaryonForge run to convergence, the displacement tables agree to $5.1\times10^{-5} R_{200c}$ (displacements reach $0.20 R_{200c}$), $y$ to $4.6\times10^{-4}$, and $\tau$ to $1.5\times10^{-4}$.
  At its default precision, BaryonForge itself is 0.9% off in $y$.
- End to end, the two baryonified maps differ by $2.2\times10^{-4}$ rms, against a 0.60 rms change from baryonification.
  $C_\ell^{\rm bary}/C_\ell^{\rm orig}$ (0.82 at $\ell = 2000$) agrees to $1.3\times10^{-5}$ for $100 \le \ell \le 2000$.
  Peak counts above $\nu = 2$ agree to 0.34%, where baryons change them by 13%.
  The PDF agrees to $5.7\times10^{-4}$, and the $y$ map to $5.8\times10^{-5}$ of its maximum.
- Gradients with respect to $\log_{10} M_c$, $\theta_{\rm ej}$, and $\eta$ match central finite differences with a step of $3\times10^{-5}$, to $2.5\times10^{-5}$ for the map and $10^{-7}$ for $y$.
  The bilinear redistribution is piecewise linear, so a $10^{-3}$ step is 0.8% off.
- On 2 CPU threads, a new parameter set takes 4.5 s for the tables and 6.5 s for the map, against 32 s and 19 s for BaryonForge.
  Painting $y$ takes 1.8 s against 12 s, and pair finding adds 18 s once per catalog.
  Peak memory is 2.8 GB against 1.4 GB for BaryonForge, because `baryonify` stores every pair.

We computed these Schneider et al. (2019) numbers with `validation/validate_baryonify.py`, `validation/baryonify_reference.py` for the BaryonForge side, and `validation/bench_baryonify.py`.

`aperture_photometry` matches the closed form for a Gaussian profile to 0.01% on the default 1,024 radii, with and without a beam, and an independent Hankel-space kSZ prediction to 0.25% between 1 and 6 arcmin (`tests/test_baryonify.py`).

We validated `model="s25"`, `paint_ksz`, and the linear-theory velocity field on the same `nside` 1024 shell and on a 6-shell Gaussian ensemble (`validation/validate_baryonify_s25_ksz.py` and `validation/baryonify_s25_reference.py`, 2 CPU threads):

- Against converged BaryonForge `Schneider25` tables ($0.01 < R/R_{200c} < 10$), displacements agree to $1.16\times10^{-4} R_{200c}$ max ($3.3\times10^{-6}$ median; displacements reach $0.135 R_{200c}$), $y$ to $8.6\times10^{-4}$ max ($5.0\times10^{-5}$ median), and $\tau$ to $2.9\times10^{-4}$ max ($3.0\times10^{-5}$ median).
- End to end on the 18,512 halos, the S25 baryonified map differs by $2.0\times10^{-4}$ rms (against a 0.362 rms change from baryonification, exact mass conservation), the $y$ map by $4.9\times10^{-5}$ of its maximum ($2.5\times10^{-5}$ in sum), and the $\tau$ map by $2.8\times10^{-5}$ of its maximum ($1.7\times10^{-5}$ in sum).
- For 6 contiguous tophat shells ($0.2 \le z \le 0.8$, $\ell_{\max} = 192$, `nside` 128), `linear_velocity_cls` matches `theory.shell_cls(..., nonlinear=False)` to $1.3\times10^{-3}$ in $C_\ell^{\delta\delta}$, and matches direct `scipy.special.spherical_jn` quadrature to $1.2\times10^{-4}$–$5.2\times10^{-3}$ in $C_\ell^{vv}$ and $1.1\times10^{-5}$–$8.1\times10^{-4}$ in $C_\ell^{v\delta}$ for $\ell \in \{2, 10, 30, 80\}$.
  Across 24 Gaussian realizations, the mean $\hat{C}_\ell^{vv}/C_\ell^{vv}$ over $5 \le \ell \le 100$ is $0.995$ ($\chi^2/\text{dof} = 0.84$), with the expected infall signs ($C_\ell^{v_i \delta_{i+1}} > 0$ and $C_\ell^{v_i \delta_{i-1}} < 0$).
- Painting kSZ on the single shell with uncorrelated velocities at the 3D linear RMS ($\sigma_v = 315.8\,\text{km}\,\text{s}^{-1}$) matches the exact one-halo Hankel prediction for the same halos to a mean ratio of $0.971$ (max deviation $5.3\%$) over $300 \le \ell \le 1000$, giving $\mathcal{D}_{1000}^{\rm kSZ} = 8.20\times10^{-3}\,\mu\text{K}^2$ (one-halo model $8.43\times10^{-3}\,\mu\text{K}^2$) and $\mathcal{D}_{2000}^{\rm kSZ} = 1.39\times10^{-3}\,\mu\text{K}^2$.
  This single thin, high-mass slice is a small fraction of the full-lightcone late-time kSZ ($\mathcal{D}_{3000}^{\rm kSZ} \sim 1.5\text{–}3\,\mu\text{K}^2$, e.g. Shaw et al. 2012; Stein et al. 2020), which is dominated by lower-mass halos and higher redshifts.
  With the single-shell correlated linear velocity map alone ($\sigma_v = 202.5\,\text{km}\,\text{s}^{-1}$, $42.6\%$ of the linear variance, reduced by radial averaging over the $105.7\,\text{Mpc}$ shell), $\mathcal{D}_{1000}^{\rm kSZ} = 3.53\times10^{-3}\,\mu\text{K}^2$, scaling with $\sigma_v^2$.
  Adding the per-halo residual in `halo_velocities` (`validation/validate_ksz_velocity_variance.py`, 2 CPU threads, 4 GB cap) restores the RMS to $314.4\,\text{km}\,\text{s}^{-1}$ (matching uncorrelated 3D linear draws at $314.4\,\text{km}\,\text{s}^{-1}$, against $316.6\,\text{km}\,\text{s}^{-1}$ theory) and restores $\mathcal{D}_{1000}^{\rm kSZ} = 8.20\times10^{-3}\,\mu\text{K}^2$ (against $8.24\times10^{-3}\,\mu\text{K}^2$ uncorrelated and $8.87\times10^{-3}\,\mu\text{K}^2$ analytic one-halo at the same catalog redshifts; $\mathcal{D}_{2000}^{\rm kSZ} = 1.39\times10^{-3}\,\mu\text{K}^2$).
- Across the 6-shell Gaussian ensemble ($0.2 \le z \le 0.8$, $\Delta z = 0.1$, 24 realizations, 20,000 halos per shell), the shell maps alone carry $35.6\%\text{–}43.5\%$ of the 3D linear RMS ($112.5\text{–}129.2\,\text{km}\,\text{s}^{-1}$ against $296.8\text{–}316.1\,\text{km}\,\text{s}^{-1}$).
  With the residual added, the ensemble RMS matches the 3D linear value to a ratio of $0.996\text{–}1.001$ in every shell, while the adjacent-shell covariance $\langle v_i \delta_{i+1} \rangle$ shifts by only $-0.7\%$ to $+1.3\%$ (consistent with sampling noise; mean shift $+0.3\%$).
  On 2 CPU threads, `halo_velocities` takes $23.2\,\text{ms}$ with residuals versus $20.9\,\text{ms}$ without (20,000 halos, compiled), and gradients with respect to $\Omega_m$ and $\sigma_8$ match central finite differences to $2.2\times10^{-9}$ and $9.5\times10^{-12}$.
- To quantify what the independent per-halo residual still omits on the $105.7\,\text{Mpc}$ shell ($M_{200c} > 10^{14}\,M_\odot$, $z \approx 0.23$), we summed the exact linear two-halo kSZ term over all 623,878 halo pairs within $120\,\text{Mpc}$ using the 3D linear velocity correlation functions ($\Psi_\perp(10\,\text{Mpc})/\sigma_v^2 = 0.88$, $\Psi_\parallel(10\,\text{Mpc})/\sigma_v^2 = 0.75$).
  The full two-halo term is $13.8\%$ of total kSZ power at $\ell = 100$ and $6.4\%$ at $\ell = 200$; the shell map captures $1.1\%$ and $1.7\%$, leaving $12.7\%$ and $4.7\%$ omitted in residual-pair correlations.
  At $\ell = 300$ the omitted share drops to $0.9\%$, and for $500 \le \ell \le 2000$ it stays below $0.8\%$ in magnitude ($-0.2\%$ at $\ell = 1000$, slightly negative because of halo exclusion).
  Lower-mass halo samples have a larger two-halo-to-one-halo ratio, so their omitted two-halo share is correspondingly larger.
  For nonlinear velocities, $24.2\%$ of the linear $\sigma_v^2$ lies above $k = 0.1\,\text{Mpc}^{-1}$ ($11.5\%$ above $0.2\,\text{Mpc}^{-1}$, $3.6\%$ above $0.5\,\text{Mpc}^{-1}$): damping $P_{\theta\theta}(k) = P_{\rm lin}(k) e^{-k/k_\theta}$ reduces $\sigma_v^2$ to $72.5\%$ ($k_\theta = 0.2\,\text{Mpc}^{-1}$) or $79.0\%$ ($k_\theta = 0.3\,\text{Mpc}^{-1}$), whereas integrating the nonlinear matter spectrum raises $\int P\,dk$ to $142.5\%$.
- To compare against an external simulation, we painted a 20-shell synthetic Tinker et al. (2008) halo lightcone ($0.05 < z < 4.55$, 644,979 halos on a $f_{\rm sky} = 0.015$ polar cap at `nside` 2048, 3.59 GB peak RSS) at the WebSky cosmology ($\Omega_m = 0.31$, $\Omega_b = 0.049$, $h = 0.68$, $n_s = 0.965$, $\sigma_8 = 0.81$) and WebSky halo cut ($M_{200c} > 10^{13}\,M_\odot$, $\theta_{200c} > 0.5'$) with `S25_PARAMS` and full-variance `halo_velocities`.
  The painted cap agrees with the analytic one-halo Hankel integral for the same catalog to $0.2\%\text{–}4.5\%$ over $1000 \le \ell \le 3000$ ($\mathcal{D}_{1000} = 0.210$ vs $0.220\,\mu\text{K}^2$, $\mathcal{D}_{2000} = 0.268$ vs $0.266\,\mu\text{K}^2$, $\mathcal{D}_{3000} = 0.244$ vs $0.239\,\mu\text{K}^2$).
  Against WebSky Halo (Stein et al. 2020, [arXiv:2001.08787](https://arxiv.org/abs/2001.08787), Fig. 6: $\mathcal{D}_{1000} = 0.195\,\mu\text{K}^2$, $\mathcal{D}_{2000} = 0.382\,\mu\text{K}^2$, $\mathcal{D}_{3000} = 0.507\,\mu\text{K}^2$), the painted spectrum agrees within $7\%$ at $\ell = 1000$ and turns over to $0.70\times$ at $\ell = 2000$ and $0.48\times$ at $\ell = 3000$.
  The profile shape accounts for the turnover.
  With the Battaglia et al. (2016) AGN density that WebSky painted (`model="battaglia"`, times $f_b$) and WebSky's compensation (an overdensity-3 sphere carrying the same optical depth, subtracted), the unfiltered point-particle `linear_velocity_rms(cosmo, z)` gives 1.24, 1.32, 1.28, 1.25, and 1.20 times WebSky Halo at $\ell =$ 500, 1000, 1500, 2000, and 3000 (mean 1.26×; `validation/diagnose_ksz_tsz.py` and `validation/plot_ksz_tsz_calibration.py`).
  Measuring halo velocities directly from WebSky's Peak Patch catalog (`halos.pksc`) reveals the exact cause: the $M^2$-weighted (kSZ-weighted) halo velocity variance is $0.80\text{–}0.82\times$ the unfiltered linear point-particle variance at $z < 1$ because halos move with the velocity field smoothed on their Lagrangian radius $R_L(M) = (3M/(4\pi\bar\rho_m))^{1/3}$.
  Passing `M` to `linear_velocity_rms(cosmo, z, M=M)` applies the spherical top-hat filter $W_{\rm TH}^2(k R_L(M))$, matching WebSky's catalog velocities to $0.5\%$ and bringing the compensated Battaglia 2016 one-halo kSZ spectrum to 0.995, 1.083, 1.066, 1.052, and 1.032 times WebSky Halo (mean $1.046\times$, and $1.028\times$ with WebSky's `nside = 4096` pixel window; `validation/results/ksz_tsz_calibration.json`).
  For tSZ, default `S19_PARAMS` ejects gas to $4 R_{200c}$ with a shallow inner slope $\beta \approx 1.5\text{–}1.6$, giving only $0.11\text{–}0.22\times$ Battaglia (2012) one-halo $C_\ell^{yy}$.
  `S19_TSZ_PARAMS` (`M_c = 1.6783e13`, `mu_beta = 0.6545`, `theta_ej = 4.0163`, `theta_co = 0.1327`, `gamma = 1.8314`, `alpha_nt = 0.23`) matches `model="battaglia"` one-halo $C_\ell^{yy}$ to $0.2\text{–}2.1\%$ across $\ell = 300\text{–}3000$ ($0.998, 0.994, 0.993, 0.991, 0.987, 0.979\times$).
  `model="battaglia"` matches direct analytic Battaglia (2012/2016) projections to better than $0.5\%$ and passes reverse-mode finite-difference gradient checks (`tests/test_baryonify.py`).

![tSZ power spectrum calibration and kSZ Lagrangian velocity-filter resolution against WebSky](../figures/ksz_tsz_calibration.png)

*Left: one-halo tSZ power from `baryonify` (`S19_PARAMS`, `S25_PARAMS`, `S19_TSZ_PARAMS`, and `model="battaglia"`) against WebSky `tsz_2048.fits` (which rolls off above $\ell \approx 1500$ from its `nside = 2048` pixel window). Middle: WebSky Peak Patch halo velocity variance over unfiltered linear theory versus the Lagrangian top-hat filter $W_{\rm TH}^2(k R_L)$. Right: compensated Battaglia 2016 kSZ over WebSky Halo before and after Lagrangian velocity filtering.*

- **High-resolution GPU scaling to `nside = 4096`** (`validation/bench_baryonify_4096.py`, `validation/results/baryonify_4096_gpu.json`, NVIDIA H100 80 GB HBM3, 18,512 halos within $20 R_{200c}$, `float64`):

| `nside` | Pairs | Pair arrays | `halo_pairs` (CPU) | `baryonify_shell` (GPU) | `paint_shell` / `paint_ksz` (GPU) | Peak GPU VRAM | Mass rel. err |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1024 | 50.4 M | 0.72 GiB | 8.4 s | 0.007 s | 0.002 s | 2.07 GiB | $0$ |
| 2048 | 201.8 M | 2.87 GiB | 29.2 s | 0.029 s | 0.006 s | 6.81 GiB | $0$ |
| 4096 | 807.2 M | 11.47 GiB | 136.2 s | 0.163 s | 0.022 s | 26.39 GiB | $-1.1\times 10^{-16}$ |

On the H100, `halo_table` runs in 0.084 s (`s19`), 0.051 s (`s25`), and 0.001 s (`battaglia`) steady-state (0.45 GiB VRAM).
Chunked pixel redistribution (`pix_chunk = 4_194_304`) and `int32` pixel indices keep `nside = 4096` (201.3 M pixels, 180.3 M touched) within 26.4 GiB peak VRAM and preserve exact mass conservation and identical power/peak suppression to `nside = 1024`.

![GPU scaling and power/peak suppression consistency from nside 1024 to 4096 on NVIDIA H100](../figures/baryonify_4096_gpu.png)

*Left: H100 steady-state GPU wall time and CPU host `halo_pairs` time from `nside = 1024` to `4096`. Middle: S19 and S25 power suppression at `nside = 1024` and `4096` (extending to $\ell = 3500$). Right: 10 arcmin peak-count ratio at `nside = 1024` and `4096`.*
  Raising the mass cut to $M_{200c} > 10^{14}\,M_\odot$ cuts the S25 one-halo $\mathcal{D}_{3000}$ to $0.065\,\mu\text{K}^2$; lowering it to $M_{200c} > 10^{12}\,M_\odot$ (without the angular cut) raises it to $0.373\,\mu\text{K}^2$.
- Velocity-weighted stacking around 1,500 halos ($2\text{–}5\times10^{14}\,M_\odot$) recovers the mean input $\tau(R)$ to $2.2\%$ median relative difference over $1.5\text{–}6\,\text{Mpc}$ with uncorrelated velocities; with correlated shell-map velocities it matches the core and sits above the one-halo profile beyond $3\,\text{Mpc}$ due to the coherent two-halo bulk flow ($30.9\%$ median difference).
  With residual variance added, that coherent two-halo excess is attenuated by $\sigma_{v,\mathrm{shell}}^2 / \sigma_{v,\mathrm{lin}}^2 \approx 0.43$ ($15.7\%$ median difference), because the residual is uncorrelated between neighboring halos.
- On the 500 most massive halos, S25 gradients match central finite differences to $6.0\times10^{-11}$–$2.9\times10^{-8}$ for $y$, $4.7\times10^{-11}$–$4.9\times10^{-10}$ for kSZ with respect to profile parameters ($0$ for $q_2$, which doesn't enter $\tau$), $6.6\times10^{-9}$ for kSZ with respect to $v_{\rm los}$, and $4.6\times10^{-6}$–$1.6\times10^{-4}$ for `baryonify_shell` (except $\theta_c$ at $2.6\times10^{-2}$, where the random-weight projection is tiny, $2.1\times10^{-8}$, near a piecewise-linear HEALPix boundary at step $10^{-6}$).
- On 2 CPU threads, S25 tables take 3.6 s (against 37.9 s converged and 10.0 s default in BaryonForge), baryonifying takes 6.7 s (against 11.4 s), painting $y$ or $\tau$ takes 1.9 s (against 8.9 s), painting kSZ takes 1.8 s, `linear_velocity_cls` takes 13.6 s (including compilation), and `linear_velocity_shells` takes 0.55 s for 6 shells.
  Peak RSS for the full validation script is 4.08 GB (against 1.50 GB for BaryonForge).

![Schneider et al. 2025 table residuals, linear-theory velocity spectra, single-shell kSZ power spectrum, and stacked kSZ optical-depth recovery](../figures/baryonify_s25_ksz_validation.png)

*Top: S25 table residuals against converged BaryonForge at median $(M, c)$, and ensemble-mean linear-theory velocity auto- and cross-spectra. Bottom: painted kSZ power against the exact one-halo prediction for the same halos, and velocity-weighted stacked $\tau(R)$ recovery.*

![Single-shell kSZ power with residual velocity variance, two-halo kSZ budget, and lightcone kSZ comparison against WebSky Halo](../figures/baryonify_ksz_variance_external.png)

*Left: single-shell kSZ power ($M_{200c} > 10^{14}\,M_\odot$, $z \approx 0.23$) before and after restoring the missing velocity variance in `halo_velocities`. Center: fraction of total linear kSZ power in the two-halo term (total, captured by the shell map, and omitted by drawing residuals independently per halo). Right: painted 20-shell `S25_PARAMS` lightcone (`nside` 2048 polar cap) and analytic one-halo predictions compared with WebSky Halo (Stein et al. 2020, arXiv:2001.08787).*

![Displacement and y tables against BaryonForge, shell power-spectrum ratio, the most massive halo's cutout before and after, and peak and PDF ratios](../figures/baryonify_validation.png)

*The tables, spectrum ratio, peaks, and PDF agree with BaryonForge's; in both codes the spectrum ratio turns up above $\ell \approx 1500$, probably from shot noise at two particles per pixel.*

## Limitations

- `aperture_photometry` predicts the signal of one centered halo. It leaves out neighboring halos, satellite galaxies, and centering errors, which change stacks on real galaxies.
- We validated `baryonify` end-to-end against BaryonForge at `nside` 1024 on one shell at $z \approx 0.23$ with halos above $10^{14}\,M_\odot$, and benchmarked scaling on an NVIDIA H100 GPU to `nside = 4096` (807 M pairs, 26.4 GiB peak VRAM, 34.8 GiB host RSS for `halo_pairs`).
  `halo_pairs` still runs on the CPU host and dominates one-time setup (136 s at `nside = 4096`).
- Both codes use the linear correlation function from `narcissus`, so the comparison doesn't check the two-halo term independently.
- `baryonify` evaluates profiles at pixel centers, without a pixel window.
  For halos smaller than four pixels, it baryonifies the four pixels around the halo center.
- We checked gradients only with respect to model parameters; `halo_pairs` fixes the halo positions.
- `model="s25"` matches BaryonForge's `Schneider25` normalization cutoff of `10 Mpc` and drops the constant-mass origin offset in `m_clm` caused by differentiating and re-integrating $\ln M_{\rm clm}$.
- `linear_velocity_shells` and `halo_velocities` use linear perturbation theory only.
  Even with residual variance restored, `halo_velocities` draws the unresolved velocity independently per halo, omitting its spatial correlation between neighboring halos (which attenuates the two-halo kSZ power at $\ell \lesssim 300$ and the two-halo tail of stacked profiles) and omitting nonlinear velocity damping and dispersion.
  They don't replace particle or halo velocities from an N-body simulation.
- `baryonify` doesn't paint the cosmic infrared background (CIB), radio sources, or per-frequency tSZ.
