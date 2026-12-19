# `cmb`: CMB-lensing convergence, lensed CMB maps and the quadratic estimator

In a lightcone mock, the CMB lensing convergence $\kappa_{\rm CMB}$ has two parts:

- the simulated matter shells lensed to the last-scattering surface at $z_* \approx 1090$, which [`lensing`](lensing.md) computes with its usual Born weights;
- everything beyond the last shell.

`cmb` adds the second part, the "tail": an uncorrelated Gaussian map with the power the shells miss.
With shells out to $z = 6$, that's still 12.9% of the power at $\ell = 100$ and 24.7% at $\ell = 1000$.
`observe_cmb` then turns the true map into what an experiment reports, $\hat\kappa_{\rm obs} = M\,\mathcal Y[F_\ell(R_\ell \kappa_{\ell m} + n_{\ell m})]$, with a harmonic response $R_\ell$, analysis filter $F_\ell$, mask $M$, harmonic synthesis $\mathcal Y$, and reconstruction noise drawn from $N_\ell$.
For lensing reconstruction at the field level, `cmb` also does the following:

- draws unlensed CMB harmonic coefficients (`cmb_alm`);
- lenses them into temperature and polarization maps (`lens_cmb`);
- adds foregrounds, beam, and noise (`observe_cmb_maps`);
- runs the full-sky quadratic estimator with its analytic response and noise (`qe_response_n0`, `reconstruct_cmb_lensing`) for the `tt`, `pol`, and `gmv` (joint temperature and polarization) estimators, plus point-source/profile bias hardening and two-map gradient cleaning for `tt` (see [`cmb_hardening`](cmb_hardening.md)).

Every random draw takes explicit latents or a key, and everything is differentiable, including with respect to the latents.

## Usage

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

If you pass `cl_cmb_full` and `shell_cls`, with the `ncorr` settings you drew the shells with, `born_lensing` or `stream_born_lensing` computes the power-matched tail; `cl_tail` overrides it.
`chi_cmb` is the comoving distance to last scattering in units of $c/H_0$; get it from `lensing.flat_lcdm_background`.
To apply a separate envelope to the noise alone, such as an SPT- or ACT-like noise map, pass `noise_mask=`.
`observe_cmb` applies no pixel window unless you put it in `response_ell`.
To keep the correlation between the last shells and the matter beyond them, use [`extend`](extend.md) instead of the tail.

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

Pass the beam-deconvolved total spectra $C_\ell + N_\ell / B_\ell^2$ as `cls_total`.
The reconstruction is differentiable with respect to the observed maps, and so with respect to the convergence, the unlensed CMB, and the foregrounds.

## Validation

We used 56 total-matter shells of 150 Mpc to $z = 6$ and a Planck-like cosmology, and compared with CAMB; ratios are band averages over the ensemble.

- Shells plus tail close analytically on CAMB's $\kappa_{\rm CMB}$ spectrum to 1.00000 for every $\ell$ from 12 to 2048.
- Over 16 realizations at `nside = 1024`, the auto-spectrum is 0.99955 ± 0.00020 of CAMB for $\ell$ 10 to 2048.
- The observed auto-spectrum is 0.99992 ± 0.00021 of $F_\ell^2(R_\ell^2 C_\ell + N_\ell)$ at `nside = 1024`.
- Cross-spectra with three source bins ($z \approx 0.45, 0.95, 1.65$) are within 0.05% of CAMB on every bin.
- The tail's correlation with the shells, galaxies, and sources is $|r| \le 0.0025$ at `nside = 1024`.
- CMB Born weights match GLASS to 2.77e-10 relative RMS at `nside` 1024.

For lensed maps and the quadratic estimator, we used `nside = 512` with CMB multipoles 20 to 1024:

- `lens_cmb` matches `lenspyx` to 1.0e-11 (`T`), 1.7e-11 (`Q`), and 1.4e-11 (`U`) relative RMS.
- The response and noise from `qe_response_n0` match `plancklens` to 1.5e-8 or better for all three estimators, and the reconstructed harmonic coefficients match `plancklens` to 1.8e-12 relative RMS or better on the same HEALPix quadrature.
- Over 24 lensed simulations, the cross-spectrum of the reconstruction with the input convergence is 1.0022 ± 0.0052 (`tt`) and 1.0006 ± 0.0013 (`gmv`) of the input auto-spectrum for $L$ 20 to 400.
- The `gmv` reconstruction takes 0.92 s on two threads, against 5.0 s for `plancklens`, and uses about twice the memory (0.84 against 0.38 GiB).

At survey scale (`nside = 2048`, $\ell_{\rm CMB} \in [30, 3000]$ and $[30, 3500]$, $L_{\max} = 2000$, 1.4-arcmin beam, $6\,\mu\mathrm{K}$-arcmin white noise, 12 CPU threads; `validation/bench_cmb_qe_2048.py`, `validation/results/cmb_qe_2048_bench.json`):

- On the default Gauss-Legendre grid (`grid="gl"`), a compiled reconstruction at $\ell_{\max} = 3000$ takes 0.44 s (`tt`, 1.58 GiB RSS) or 1.19 s (`gmv`, 3.15 GiB); at $\ell_{\max} = 3500$ it takes 0.60 s (`tt`, 2.52 GiB) or 1.66 s (`gmv`, 4.39 GiB)—nearly $2\times$ faster and $0.5\text{–}1.2$ GiB lighter than `grid="healpix"`. `lens_cmb` takes 4.08 s (`TQU`, $\ell_{\max} = 3000$) to 4.46 s ($\ell_{\max} = 3500$) at 1.2–1.8 GiB RSS; `qe_response_n0` takes 0.02 s (`tt`) and 1.77–2.21 s (`gmv`).
- Using CAMB's lensed-gradient CMB spectra (`get_lensed_gradient_cls`, Lewis, Challinor & Hanson 2011) in `cls_weight` over 8 clean lensed simulations at $\ell_{\max} = 3500$ ($L \in [30, 1500]$), cross-spectrum closure is $1.0006 \pm 0.0006$ (`tt`) and $1.0000 \pm 0.0006$ (`gmv`); using ordinary lensed spectra `lensed_scalar` instead biases `tt` low to $0.9832 \pm 0.0006$ ($-1.7\%$) because $C_\ell^{\rm grad, TT} / C_\ell^{\rm len, TT}$ falls to $0.843$ at $\ell = 3500$. Over 6 null Gaussian simulations, simulated noise matches analytic $N_L^{(0)}$ to $1.0002 \pm 0.0004$ (`tt`) and $1.0003 \pm 0.0005$ (`gmv`).

Numbers from `validation/validate_cmb.py`, `validation/validate_cmb_lensing_qe.py`, and `validation/bench_cmb_qe_2048.py`.

![Analytic N0 and clean-sky closure at nside 2048 and lmax 3500 for plain, GMV, hardened, and gradient-cleaned QEs](../figures/cmb_qe_2048_validation.png)

*Left: analytic $N_L^{(0)}$ and 6 null simulations at `nside = 2048`, $\ell_{\max} = 3500$. Right: clean-sky closure over 8 realizations with lensed-gradient weights $C_\ell^{\rm grad}$ (all five estimators on $1.000$), compared with ordinary lensed weights $C_\ell^{\rm len}$ (dashed grey, $-1.7\%$). *

![Quadratic-estimator noise against plancklens, cross-spectrum closure, and the bias from a correlated foreground](../figures/cmb_qe_validation.png)

*Left: the analytic reconstruction noise agrees with `plancklens` and with simulations. Middle: the reconstruction recovers the input convergence. Right: a toy foreground correlated with the convergence biases `tt` low by 39.7% and `gmv` by 2.6%, where a Gaussian foreground with the same spectrum leaves `tt` unbiased.*

## Limitations

- The tail matches power only and drops its correlation with the last shells; to keep that correlation, use [`extend`](extend.md).
- Below $\ell = 12$, the Born projection of synchronous-gauge $\delta_{\rm tot}$ exceeds CAMB's Weyl-potential spectrum (+1.0% at $\ell = 10$), so `cmb` clips the tail to zero there.
  Without `ncorr_full_below_ell = 50`, banded shells overshoot further (+6.3% at $\ell = 10$).
- For unbiased lensing, shell spectra must be total matter: use `lensing.camb_matter_shell_cls(target="delta_tot")`.
- `observe_cmb` is linear and isotropic apart from the masks; for foreground biases, use the `lens_cmb`, `observe_cmb_maps`, `reconstruct_cmb_lensing` path.
- The quadratic estimator assumes full sky and isotropic filtering, with no survey masks, anisotropic noise, mean-field subtraction, or realization-dependent $N_0$.
- Lensed $B$ modes draw power from unlensed $E$ modes well above their own multipole: with unlensed input to $\ell = 1200$, `BB` at $\ell$ 50 to 850 is 0.852 of CAMB's.
  Pass unlensed coefficients several hundred multipoles beyond the band you need.
- At $\ell_{\max} \gtrsim 2500$, pass lensed-gradient spectra ($C_\ell^{\rm grad}$) rather than total lensed spectra ($C_\ell^{\rm len}$) as `cls_weight` to avoid a $\sim 1.7\%$ response bias.
- The lensing and reconstruction transforms run on the CPU (`ducc0` via `jaxbind`); at `nside = 2048` and $\ell_{\max} = 3500$, 12 CPU threads run `gmv` in 1.66 s and `tt` in 0.60 s under 4.5 GiB RSS.
- `cmb` uses the Born approximation, as [`lensing`](lensing.md) does.
