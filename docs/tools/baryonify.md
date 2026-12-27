# `baryonify`: baryons and hot gas around halos

`baryonify` moves the matter of an N-body shell to where baryons would put it, halo by halo, and paints the hot gas of the same halos: Compton-$y$, optical depth $\tau$, and the kinetic Sunyaev-Zel'dovich (kSZ) temperature.
It reimplements the map-level algorithm of BaryonForge (Anbajagane, Pandey & Chang 2024) in JAX, so maps are differentiable with respect to the profile parameters.
[`baryons`](baryons.md) suppresses the power spectrum only; `baryonify` also changes peaks and the one-point distribution, but it needs halos.

## Choose a profile

| `model` | Parameters | Use it for |
|---|---|---|
| `"s19"` | `S19_PARAMS` | matter, after Schneider et al. (2019); its $y$ power is only 0.1 to 0.25 times that of Battaglia et al. (2012) |
| `"s19"` | `S19_TSZ_PARAMS` | matter and $y$ from one model: matches the $y$ power of Battaglia et al. to 2% for $300 \le \ell \le 3000$ |
| `"s25"` | `S25_PARAMS` | matter, stars, and hot and cold gas, after Schneider et al. ([2025](https://arxiv.org/abs/2507.07892)); its $y$ power falls from 0.9 times Battaglia's at $\ell = 300$ to 0.5 times at $\ell = 3000$ |
| `"battaglia"` | `BATTAGLIA_PARAMS` | $y$ and $\tau$ as in WebSky; moves no matter |

## Usage

```python
from narcissus.fields import baryonify as bfy

pairs = bfy.halo_pairs(cosmo, nside, ra, dec, z, M)               # on the CPU, once per catalog
paint_pairs = bfy.halo_pairs(cosmo, nside, ra, dec, z, M, min_pixels=0)
table = bfy.halo_table(bfy.S25_PARAMS, cosmo, z_nodes, M_nodes, c_nodes,
                       proj_cutoff=(chi_hi - chi_lo) / 2, model="s25")
shell_bary = bfy.baryonify_shell(shell, pairs, table, z, M, c)    # conserves mass
y = bfy.paint_shell(paint_pairs, table, z, M, c, field="y")
ksz = bfy.paint_ksz(paint_pairs, table, z, M, c, v_los)           # kelvin; v_los in km/s, positive away from us
```

Lengths are comoving Mpc and masses are $M_{200c}$ in $M_\odot$, without $h$.
The table is interpolated and clamped at its edges, so choose nodes that cover the catalog: 2 redshifts × 20 masses × 6 concentrations per shell are enough for the accuracy below.

**Take the halos from the shell's own simulation.** [`halos`](halos.md) finds them in a particle-mesh lightcone.
Halos drawn by [`sample_halo_galaxies`](clustering.md) are fine for $y$ and $\tau$ once you convert their $M_{200m}$, but `baryonify_shell` would push mass out of places that hold no halo.

**If the lightcone has no velocities,** draw them from linear theory, correlated with the shells:

```python
cl_dd, cl_vd, cl_vv = bfy.linear_velocity_cls(cosmo, windows, lmax=192)
v_maps = bfy.linear_velocity_shells(delta_shells, cl_dd, cl_vd, cl_vv, latents, lmax=192)
v_los = bfy.halo_velocities(v_maps[i], ra, dec, cosmo=cosmo, z=z, M=M, cl_vv=cl_vv[i, i], latents=eta)
```

A shell map alone holds about 40% of the velocity's rms.
Given the arguments after `dec`, `halo_velocities` adds the rest halo by halo, for the velocity field smoothed on each halo's Lagrangian radius.

## Validation

![Displacement and y tables against BaryonForge, shell power-spectrum ratio, the most massive halo's cutout before and after, and peak and PDF ratios](../figures/baryonify_validation.png)

*Shell of $0.213 < z < 0.240$ at `nside` 1024, with 18,512 halos above $10^{14}\,M_\odot$, model `"s19"`.*

- **Against BaryonForge,** maps with and without baryons differ by 0.60 rms, and the two codes by $2 \times 10^{-4}$. The power ratio agrees to $1.3 \times 10^{-5}$ for $100 \le \ell \le 2000$, and peak counts to 0.3%. `"s25"` agrees as well (`validate_baryonify.py`, `validate_baryonify_s25_ksz.py`).
- **Against WebSky,** `"battaglia"` with linear velocities gives 1.00 to 1.08 times its kSZ power from halos for $500 \le \ell \le 3000$ (`diagnose_ksz_tsz.py`).
- **Gradients** of $y$ and kSZ match finite differences to $10^{-7}$. Those of `baryonify_shell`, which is piecewise linear in the displacement, match to $2 \times 10^{-4}$, except for the weak dependence on $\theta_c$ in `"s25"` (3%).
- **Cost.** At `nside` 4096, an H100 GPU baryonifies this shell in 0.16 s with 26 GB of its memory, after 136 s of `halo_pairs` on the CPU. At `nside` 1024, two CPU threads take 11 s for a new parameter set (`bench_baryonify_4096.py`, `bench_baryonify.py`).

The scripts are in `validation/`.

## Limitations

- The comparison with BaryonForge covers one shell and halos above $10^{14}\,M_\odot$. Both codes take the two-halo term from `narcissus`, so it isn't tested.
- Profiles are evaluated at pixel centers. For halos smaller than four pixels, the four pixels around the center move.
- Halo positions are fixed: there is no gradient with respect to them.
- Linear velocities leave out nonlinear damping and dispersion, and the part added per halo is independent between neighbors. For the halos above, that loses 13% of the kSZ power at $\ell = 100$, 5% at $\ell = 200$, and less than 1% from $\ell = 300$. Use velocities from an N-body simulation if you need those scales.
