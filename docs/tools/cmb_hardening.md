# Foreground-robust CMB lensing estimators

Extragalactic foregrounds correlated with the matter distribution—such as the thermal Sunyaev-Zeldovich (tSZ) effect, CIB, and point sources—bias the plain temperature-only (`tt`) quadratic estimator (QE) in [`cmb`](cmb.md).
`narcissus.fields.cmb` provides two differentiable, full-sky alternatives for temperature maps:

- **Bias-hardened TT** (`qe_hardened_response_n0`, `reconstruct_cmb_lensing_hardened`): forms the $2\times 2$ response matrix coupling lensing convergence $\kappa$ and a point-source (`profile_ell=None`; Namikawa et al. 2013; Osborne et al. 2014) or extended-profile (`profile_ell`; Sailer et al. 2020) trispectrum template, then projects out the source term.
- **Gradient-cleaned TT** (`qe_response_n0`, `reconstruct_cmb_lensing` with `grad_map` and `cls_total_grad`): feeds a separate foreground-deprojected temperature map into the gradient leg of the unsymmetrized `tt` estimator while keeping the low-noise map in the other leg (Madhavacheril & Hill 2018).

## Usage

```python
from narcissus.fields import cmb

# Point-source hardening (pass profile_ell=u_l for profile hardening)
r_mat, r_bh, n0_bh = cmb.qe_hardened_response_n0(
    cls_weight, cls_total, lmax_cmb=lmax, lmin_cmb=20, lmax_out=lmax_out,
)
kappa_bh = cmb.reconstruct_cmb_lensing_hardened(
    t_obs, cls_weight, cls_total, lmax_cmb=lmax, lmin_cmb=20,
    lmax_out=lmax_out, beam_ell=bl, response_matrix=r_mat,
)

# Two-map gradient-cleaned TT
r_gc, n0_gc = cmb.qe_response_n0(
    cls_weight, cls_total, lmax_cmb=lmax, lmin_cmb=20, lmax_out=lmax_out,
    estimator="tt", cls_total_grad=cls_total_grad, cls_total_cross=cls_total_cross,
)
kappa_gc = cmb.reconstruct_cmb_lensing(
    t_obs, cls_weight, cls_total, grad_map=t_clean, cls_total_grad=cls_total_grad,
    lmax_cmb=lmax, lmin_cmb=20, lmax_out=lmax_out, estimator="tt",
    beam_ell=bl, beam_grad_ell=bl_clean, response=r_gc,
)
```

`r_mat` has shape `(2, 2, lmax_out + 1)` matching `plancklens.qresp` (`s` / `stt`) conventions, with `norm = 1 / r_bh`.
To differentiate through either reconstruction with respect to the input maps or upstream fields, pass precomputed `response_matrix` or `response`.
Set `profile_ell` to a beam-deconvolved harmonic profile $u_\ell$; overall scaling cancels out of `r_bh`, `n0_bh`, and `kappa_bh`.

## Validation

We ran `validation/validate_cmb_qe_hardening.py` at `nside = 512`, $\ell_{\rm CMB} \in [20, 1024]$, $L_{\max} = 512$, $2$-arcmin beam, $10\,\mu\mathrm{K}$-arcmin noise ($20\,\mu\mathrm{K}$-arcmin independent noise on the clean gradient leg), and two CPU threads, on the same 24-simulation setup and $15\,\mu\mathrm{K}$ RMS correlated toy tSZ foreground as `cmb`:

- Against `plancklens`, point-source-hardened (matched and unmatched), 5-arcmin Gaussian profile-hardened, and two-map gradient-cleaned responses and $N_L^{(0)}$ agree to $3.0 \times 10^{-8}$ relative error or better; point-source-hardened `alm` outputs agree to $7.0 \times 10^{-11}$ relative RMS on the same HEALPix quadrature.
- On the default Gauss-Legendre grid, hardening suppresses a single exact point source or 5-arcmin Gaussian profile to $5.6 \times 10^{-10}$ and $5.8 \times 10^{-10}$ of the plain `tt` output.
- Over 24 clean simulations ($L \in [20, 400]$), all four estimators remain unbiased: $1.0012 \pm 0.0036$ (plain), $1.0004 \pm 0.0038$ (point-source hardened), $1.0005 \pm 0.0038$ (profile hardened), and $1.0010 \pm 0.0038$ (gradient cleaned).
- With the toy tSZ foreground, plain `tt` drops to $0.6044 \pm 0.0039$ ($-39.6\%$). Point-source hardening gives $1.0008 \pm 0.0039$ overall (with a $+3.9\%$ to $-6.2\%$ residual tilt across bins from $L \approx 43$ to $372$), profile hardening with $u_\ell \propto \sqrt{\langle C_\ell^{\rm fg}\rangle}$ gives $0.9909 \pm 0.0039$ (flat within $1.2\%$ for $L < 280$, $-4.1\%$ at $L \approx 372$), and gradient cleaning gives $1.0019 \pm 0.0047$ across all bins.
- Over 12 unlensed Gaussian simulations ($L \in [20, 400]$), simulated auto-spectra match analytic $N_L^{(0)}$ to within $0.02\%$ for all four estimators; the broad-band noise penalties over plain `tt` are $+4.2\%$ (point-source hardened), $+3.8\%$ (profile hardened), and $+0.9\%$ (gradient cleaned, rising to $+76.5\%$ at $L = 20$ where uncorrelated noise breaks the low-$L$ cancellation).
- Point-source-hardened reconstruction takes 0.376 s (0.56 GiB peak RSS) on two threads, against 1.759 s (0.29 GiB) for `plancklens`; profile-hardened takes 0.433 s (0.58 GiB) and gradient-cleaned takes 0.364 s (0.56 GiB).
- End-to-end reverse-mode gradients in `tests/test_cmb_lensing_qe.py` match central finite differences to better than $10^{-7}$.

At survey scale (`nside = 2048`, $\ell_{\rm CMB} \in [30, 3500]$, $L_{\max} = 2000$, 1.4-arcmin beam, $6\,\mu\mathrm{K}$-arcmin noise, $12\,\mu\mathrm{K}$-arcmin gradient leg, 12 CPU threads; `validation/bench_cmb_qe_2048.py`, `validation/results/cmb_qe_2048_bench.json`):

- With lensed-gradient weights $C_\ell^{\rm grad}$, 8 clean lensed simulations ($L \in [30, 1500]$) close on $1.0000 \pm 0.0008$ (point-source hardened), $1.0000 \pm 0.0008$ (2.5-arcmin profile hardened), and $0.9999 \pm 0.0010$ (gradient cleaned). Over 6 null simulations, simulated noise matches analytic $N_L^{(0)}$ to $1.0004 \pm 0.0003$, $1.0005 \pm 0.0003$, and $0.9995 \pm 0.0007$; broad-band $N_L^{(0)} / N_L^{(0),\rm TT}$ penalties are $+11.1\%$, $+16.3\%$, and $+30.7\%$.
- On `grid="gl"`, compiled wall times at $\ell_{\max} = 3000$ / $3500$ are 0.50 s / 0.66 s (point-source hardened, 1.65 / 2.58 GiB RSS), 0.59 s / 0.79 s (profile hardened, 1.81 / 2.89 GiB), and 0.45 s / 0.60 s (gradient cleaned, 1.63 / 2.61 GiB); analytic normalizations take 0.03–0.05 s.
- For realistic millimeter foregrounds (calibrated Battaglia tSZ + CIB + radio below 5 mJy) at `nside = 2048` and $\ell_{\max} = 3000$, see [Millimeter foregrounds in CMB lensing](../studies/mm-foreground-bias.md): point-source hardening cuts total `tt` bias from $-11.94 \pm 1.03\%$ to $-0.69 \pm 0.34\%$.

![Noise, clean closure, and toy tSZ bias for plain, hardened, and gradient-cleaned TT estimators](../figures/cmb_qe_hardening.png)

*Left: analytic $N_L^{(0)}$ and 12 unlensed simulations. Middle: clean cross-spectrum closure. Right: cross-spectrum ratio with the $15\,\mu\mathrm{K}$ RMS correlated toy tSZ foreground.*

## Limitations

- Both extensions cover `tt` only, assume full sky and isotropic filtering, and omit masks, mean-field subtraction, and realization-dependent $N_0$.
- Bias hardening projects out a single profile $u_\ell$ at a time (no simultaneous multi-profile hardening).
- Transforms run on the CPU (`ducc0` via `jaxbind`); at `nside = 2048` and $\ell_{\max} = 3500$, 12 CPU threads take 0.60–0.79 s per hardened or gradient-cleaned map under 2.9 GiB RSS.
