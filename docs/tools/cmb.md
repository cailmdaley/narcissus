# `cmb`: CMB-lensing maps, lensed CMB maps, and the quadratic estimator

`cmb` gives a lightcone mock its CMB lensing, at either of two levels:

| You need | Use |
|---|---|
| A reconstructed convergence map for cross-correlations, with an experiment's noise, filter, and mask | `observe_cmb` on the true convergence |
| Lensed temperature and polarization maps, foregrounds, or the biases of the reconstruction itself | `cmb_alm`, `lens_cmb`, `observe_cmb_maps`, `reconstruct_cmb_lensing` |

Both start from the convergence $\kappa_{\rm CMB}$ to last scattering, which [`lensing`](lensing.md) computes from the matter shells.
Shells to $z = 6$ miss 12.9% of its power at $\ell = 100$ and 24.7% at $\ell = 1000$; `lensing` adds that part as an independent Gaussian map, the *tail*.
If you need the tail to correlate with the last shells, use [`extend`](extend.md) instead.

## A reconstructed convergence map

```python
from narcissus.fields import cmb, lensing

res = lensing.born_lensing(delta, z_eff, w_lens, chi, h_over_h0, cosmo.omega_m,
                           nz_weights=nz, chi_sources=chi_src, chi_cmb=chi_cmb,
                           cl_cmb_full=cl_kk_full, shell_cls=cls_shells,
                           ncorr=3, ncorr_full_below_ell=50, tail_latents=z_tail)
kappa_obs = cmb.observe_cmb(res.kappa_cmb, nside=nside, lmax=lmax,
                            response_ell=R_ell, filter_ell=F_ell, mask=mask,
                            noise_cl=N_ell, noise_latents=z_noise)
```

- **Tail.** `cl_cmb_full` is the full convergence spectrum. Pass the `ncorr` settings you drew the shells with, or the total power is wrong.
- **Distances** are in units of $c/H_0$. Get `chi_cmb` from `theory.distance_and_hubble`.
- **Total matter.** Make the shell spectra with `lensing.camb_matter_shell_cls(target="delta_tot")`; otherwise the lensing is biased.
- **What `observe_cmb` returns:** $M\,\mathcal Y[F_\ell(R_\ell \kappa_{\ell m} + n_{\ell m})]$, with mask $M$, synthesis $\mathcal Y$, filter $F_\ell$, response $R_\ell$, and noise $n$ of power $N_\ell$. `noise_mask` gives the noise its own envelope. There's no pixel window unless you put it in `response_ell`.

## Lensed maps and reconstruction

```python
alm_unl = cmb.cmb_alm(cl_tt, cl_ee, cl_te, cl_bb, key=k_cmb, lmax=lmax_unl)
lensed = cmb.lens_cmb(alm_unl, res.kappa_cmb, nside=nside)
obs = cmb.observe_cmb_maps(lensed, beam_ell=bl, foreground=fg_map,
                           noise_cl=nl_t, noise_cl_pol=nl_p, key=k_noise)
resp, n0 = cmb.qe_response_n0(cls_weight, cls_total, lmax_cmb=lmax, lmin_cmb=20,
                              lmax_out=lmax_out, estimator="gmv")
kappa_hat = cmb.reconstruct_cmb_lensing(obs, cls_weight, cls_total, lmax_cmb=lmax, lmin_cmb=20,
                                        lmax_out=lmax_out, estimator="gmv", beam_ell=bl, response=resp)
```

- **Estimator.** `"tt"` uses temperature, `"pol"` polarization, and `"gmv"` both. For correlated foregrounds in temperature, see [`cmb_hardening`](cmb_hardening.md).
- **`cls_weight`.** At $\ell_{\max} \gtrsim 2500$, pass CAMB's lensed-gradient spectra (`get_lensed_gradient_cls`). Ordinary lensed spectra bias `tt` low by 1.7% at $\ell_{\max} = 3500$.
- **`cls_total`** is the beam-deconvolved total, $C_\ell + N_\ell / B_\ell^2$.
- **`lmax_unl`.** Draw the unlensed CMB several hundred multipoles beyond the band you need. With unlensed input to $\ell = 1200$, `BB` at $\ell$ = 50 to 850 is only 0.852 of CAMB's.
- **Gradients** reach the convergence, the CMB, the foregrounds, and the latents. Compute `resp` beforehand, as here: `qe_response_n0` isn't differentiable.

## Validation

![Quadratic-estimator noise against plancklens, cross-spectrum closure, and the bias from a correlated foreground](../figures/cmb_qe_validation.png)

*Left: reconstruction noise against `plancklens` and simulations. Middle: recovery of the input convergence. Right: a toy foreground correlated with the convergence biases `tt` low by 39.7% and `gmv` by 2.6%.*

| Check | Reference | Result |
|---|---|---|
| $\kappa_{\rm CMB}$ power, $\ell$ = 10 to 2048 | CAMB | 0.99955 ± 0.00020 |
| Cross-spectra with three source bins | CAMB | within 0.05% |
| `lens_cmb` maps | `lenspyx` | $1.7 \times 10^{-11}$ relative RMS or better |
| Estimator response and noise | `plancklens` | $1.5 \times 10^{-8}$ or better |
| Reconstruction × input, $\ell_{\max} = 3500$, $L$ = 30 to 1500 | input power | 1.0006 ± 0.0006 (`tt`), 1.0000 ± 0.0006 (`gmv`) |

At `nside` 2048 and $\ell_{\max} = 3500$ on 12 CPU threads, `lens_cmb` takes 4.46 s and a reconstruction 0.60 s (`tt`) or 1.66 s (`gmv`).

`validate_cmb.py`, `validate_cmb_lensing_qe.py`, and `bench_cmb_qe_2048.py` in `validation/` reproduce these numbers.

## Limitations

- The estimator assumes the full sky and isotropic noise: there's no survey mask, mean-field subtraction, or realization-dependent $N_0$.
- Below $\ell = 12$ the shells alone have more power than CAMB, by 1.0% at $\ell = 10$, and the tail is zero. Without `ncorr_full_below_ell=50`, the excess is 6.3%.
- Lensing uses the Born approximation, and `lens_cmb` and the estimator run on the CPU only.
