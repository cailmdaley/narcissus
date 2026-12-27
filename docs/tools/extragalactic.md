# `extragalactic`: CIB, radio sources, and tSZ at millimeter wavelengths

`extragalactic` paints the extragalactic millimeter-wave foregrounds of a halo catalog at a chosen observed frequency, as temperature maps you can add to a lensed CMB:

- the cosmic infrared background (CIB) of the Shang et al. (2012) halo model with Websky's parameters (Stein et al. 2020): a central galaxy per halo, Poisson satellites on an NFW profile, log-normal luminosities, and a modified-blackbody spectrum;
- the FR-I and FR-II radio galaxies of Sehgal et al. (2010) in halos above $10^{13}\,M_\odot$;
- the thermal Sunyaev-Zel'dovich (tSZ) temperature of a Compton-$y$ map from [`baryonify.paint_shell`](baryonify.md).

We reimplemented in JAX the CIB and radio models of XGPaint.jl, the Julia code that made Websky's maps.
`cib_sources` and `radio_sources` make the discrete draws once, on the host; `cib_flux` and `radio_flux` are JAX functions of the luminosity and spectral parameters and of the drawn latents, so the maps are differentiable in those.
The parameters that set the draws stay fixed (see [Limitations](#limitations)).

## Usage

```python
from narcissus.fields import extragalactic as eg

src = eg.cib_sources(key, cosmo, ra, dec, z, M)                  # host, once per catalog
pix = eg.point_pixels(nside, src.ra, src.dec)
I = eg.paint_points(nside, pix, eg.cib_flux(eg.CIB_PARAMS, src, 150.0))   # Jy/sr, differentiable
T_cib = eg.intensity_to_temperature(I, 150.0)                       # K

rad = eg.radio_sources(key, cosmo, ra, dec, z, M)
T_rad = eg.intensity_to_temperature(
    eg.paint_points(nside, eg.point_pixels(nside, rad.ra, rad.dec), eg.radio_flux(eg.RADIO_PARAMS, rad, 150.0)), 150.0)

T_tsz = eg.y_to_temperature(y_map, 150.0)                           # y from baryonify.paint_shell
```

Positions are `ra`, `dec` in degrees. Units are comoving Mpc, $M_\odot$ without $h$, GHz, Jy, Jy/sr, and K; halo masses are $M_{200m}$.
Pass the sum of the maps as `foreground` to [`cmb.observe_cmb_maps`](cmb.md), after removing sources above your flux cut.
The study [Millimeter foregrounds in CMB lensing](../studies/mm-foreground-bias.md) uses all three.

## Validation

We ran XGPaint.jl 0.4.0 on a 1-in-400 subsample of the Websky halo catalog (2.16 million halos, `nside` 1024):

- Fed XGPaint's own draws, the CIB maps at 143, 150, and 545 GHz agree to $2.5\times10^{-7}$ and the radio maps to $4\times10^{-8}$; the residual is XGPaint's older physical constants.
- With independent draws, the mean bandpower for $100 \le \ell \le 1500$ of 8 narcissus draws over 4 XGPaint draws is $1.000 \pm 0.006$ (CIB, 143 GHz), $1.000 \pm 0.016$ (CIB, 545 GHz), and $1.04 \pm 0.04$ (radio below 5 mJy, 150 GHz).
- Reverse-mode gradients with respect to 6 CIB and 7 radio parameters match finite differences to $4\times10^{-8}$.
- `tests/test_extragalactic.py` checks the intensity and Compton-$y$ conversions against the Websky paper's table from 27 to 857 GHz to $10^{-4}$, the fluxes of 64 CIB and 64 radio sources against XGPaint to $10^{-6}$, and the gradients of painted maps in all 8 CIB and 12 radio flux parameters against finite differences.

We then painted the full Websky catalog (863 million halos, 3.9 billion satellites) at `nside` 2048, in 3.4 hours on 2 threads under 4 GB, against the public Websky v0.4 maps:

- We fit the CIB normalization `L0` to the Websky means, which then agree to 1.8%, 0.1%, and 1.6% at 143, 353, and 545 GHz.
  The fit is XGPaint's normalization `XGPAINT_L0` divided by 1.18; Stein et al. (2020) fit `L0` freely to Planck's 545 GHz spectrum, and XGPaint's `shang_I0 = 92` reproduces it only roughly.
  Bandpower ratios fall from 1.02 to 0.96 over $100 \le \ell < 6000$ at 143 GHz and from 0.95 to 0.88 at 545 GHz; since the port matches XGPaint, this residual lies between XGPaint's model and the Websky maps.
- The radio mean at 143 GHz agrees to 0.6%, and the spectrum below 5 mJy to $1.00 \pm 0.01$; a few Jy sources set the unmasked spectrum.
- The tSZ map with default `S19_PARAMS` has 0.18 to 0.22 of Websky's $C_\ell$ ($0.11\text{–}0.22\times$ Battaglia 2012 one-halo power) because default S19 pushes gas out to $4 R_{200c}$ with a shallow inner slope $\beta \approx 1.5\text{–}1.6$.
  For survey-realistic tSZ amplitude matching Websky and Battaglia (2012), pass `baryonify.BATTAGLIA_PARAMS` with `model="battaglia"` or `baryonify.S19_TSZ_PARAMS` with `model="s19"` (both agree with Battaglia 2012 one-halo $C_\ell^{yy}$ to $0.2\text{–}2.1\%$ across $\ell = 300\text{–}3000$; see [`baryonify`](baryonify.md)).

`validation/validate_extragalactic.py` and `validation/xgpaint_reference.jl` produce these numbers.

![Spectra against XGPaint.jl on the same halos, radio source counts, and full-sky spectra against Websky](../figures/extragalactic_validation.png)

*Left: narcissus against XGPaint on 1/400 of the Websky halos. Middle: 150 GHz radio source counts. Right: full-sky spectra over Websky's; the tSZ ratio reflects S19 gas against Websky's B12 pressure.*

## Limitations

- The draws fix the subhalo mass function and `m_min` (`JIANG14_SHMF`), the satellite radial profile, the radio occupation parameters (`min_mass`, `N0`, `M0`, `alpha`, `delta`, `z_p`, `sigma_l`, `sigma_h`), and the core-spectrum coefficient ranges; maps have no gradient in these, and `radio_flux` ignores the occupation entries of the parameters you pass it.
- The CIB spectrum is a modified blackbody at all frequencies, as in XGPaint, without the Shang et al. (2012) power law above the rest frequency where the slope reaches $-1.7$; that matters above about 700 GHz observed, for example at 857 GHz for $z > 3.2$.
- `paint_points` puts each source at its pixel center, as XGPaint does, and the sources are point-like.
- The CIB model is Websky's fit to Planck 2013 spectra; we haven't refit it to newer CIB data.
- Drawing is on the host, at about $2.7\times10^5$ CIB sources per second on 2 threads.
- Halos from [`sample_halo_galaxies`](clustering.md) trace the matter only linearly, with no one-halo correlation with the lensing field; use an N-body halo lightcone for that.
- We validated on CPU at `nside` 1024 and 2048; Websky's maps go to `nside` 8192.
