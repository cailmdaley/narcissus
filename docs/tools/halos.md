# `halos`: dark-matter halos from particle boxes and lightcones

`halos` finds dark-matter halos directly from the evolved particles of [`nbody`](nbody.md), giving particle-lightcone oracles for galaxy bias closure and correlated CMB lensing foregrounds.
`find_halos` groups particles in a periodic box with Friends-of-Friends (FoF, linking length $b\,L / N^{1/3}$, default $b = 0.2$), refines each group center with a three-step shrinking sphere, averages bulk peculiar velocities, measures spherical overdensity masses ($M_{200m}$, $M_{200c}$) and comoving radii ($R_{200m}$, $R_{200c}$) from all surrounding particles, and prunes smaller halos whose centers sit inside $R_{200m}$ of a more massive host.
On a CUDA GPU with `jztree` installed, `find_halos` runs the FoF step through `jztree.fof.fof_labels`; on CPU, it runs an exact periodic cell-list union-find (Numba-accelerated when available, or SciPy `cKDTree` with zero extra dependencies).
`pm_lightcone_halos` and `emulator_lightcone_halos` evolve the box along the same steps and nodes as `nbody.pm_shells` and `nbody.emulator_shells`, find halos at each shell midpoint, and tile them periodically around the observer (`tile_halos_lightcone`) so every halo sits directly on its collapsed dark-matter peak in the painted shells.

## Usage

```python
import jax, jax.numpy as jnp, numpy as np
from narcissus.cosmology import theory
from narcissus.fields import halos, nbody
from narcissus.galaxies import clustering

cosmo = theory.Cosmology(omega_m=0.3175, omega_b=0.049, h=0.6711, n_s=0.9624, sigma_8=0.834, A_s=None, m_nu=0.0)
box, n = 1000.0 / 0.6711, 512
k = jnp.geomspace(1e-4, 20.0, 2048)
pk = theory.linear_matter_power(cosmo, k, 0.0)
delta = nbody.linear_field(jax.random.normal(jax.random.key(0), (n, n, n), dtype=jnp.float32), box, k, pk)

# Periodic box haloes (uses jztree on GPU when available, exact cell-list on CPU)
x, p = nbody.pm_particles(cosmo, delta, box_size=box, a_final=1.0, n_steps=20, mesh_factor=2)
cat = halos.find_halos(x, cosmo, box_size=box, z=0.0, vel=100.0 * cosmo.h * p, min_particles=20)

# Particle-lightcone haloes aligned 1-to-1 with pm_shells, populated with a Zheng (2007) HOD
chi_edges = np.linspace(1200.0, 2000.0, 7)
lc = halos.pm_lightcone_halos(cosmo, delta, box_size=box, chi_edges=chi_edges, min_particles=20)
gal = clustering.populate_halos_hod(
    lc.ra, lc.dec, lc.z, lc.m200m, cosmo, jax.random.key(1),
    log10_m_min=13.3, sigma_log10_m=0.3, log10_m0=13.3, log10_m1=14.3, alpha_sat=1.0,
    shell=lc.shell, n_shells=len(chi_edges) - 1, v_rad=lc.v_rad,
)
```

## Validation

We validated `find_halos` on $512^3$ boxes at the Quijote cosmology ($\Omega_m = 0.3175$, $h = 0.6711$, $\sigma_8 = 0.834$) at two box sizes—$1000\,h^{-1}$Mpc (`emulator` and 20-step PM, $m_p = 6.57 \times 10^{11}\,h^{-1}M_\odot$) and $500\,h^{-1}$Mpc (20-step PM, $m_p = 8.21 \times 10^{10}\,h^{-1}M_\odot$)—against the Tinker et al. (2008) $M_{200m}$ halo mass function and Tinker et al. (2010) large-scale linear halo bias $b(M) = P_{hm}(k)/P_{mm}(k)$ over $k \le 0.08\,h\,\mathrm{Mpc}^{-1}$:

| Run ($512^3$ particles) | Halos found | Mass range [$\log_{10}(M_{200m} / h^{-1}M_\odot)$] | HMF / Tinker (2008) | $b(M)$ / Tinker (2010) | `find_halos` time (H100 + 16 CPU) |
|---|---:|---|---|---|---|
| Emulator, $1000\,h^{-1}$Mpc, $z = 0$ | 407,395 | $13.7\text{–}14.8$ | `0.90–1.12` | `0.91–1.02` | 37.3 s (first) |
| Emulator, $1000\,h^{-1}$Mpc, $z = 0.5$ | 320,422 | $13.3\text{–}14.9$ | `0.90–1.18` | `0.95–1.01` | 17.1 s |
| PM (2×), $1000\,h^{-1}$Mpc, $z = 0$ | 329,718 | $13.3\text{–}15.2$ | `0.48–0.92` | `1.01–1.07` | 18.1 s |
| PM (2×), $500\,h^{-1}$Mpc, $z = 0$ | 296,505 | $12.4\text{–}14.7$ | `0.49–0.98` | `0.92–1.04` | 19.9 s |
| PM (2×), $500\,h^{-1}$Mpc, $z = 0.5$ | 280,254 | $12.4\text{–}14.7$ | `0.49–0.94` | `0.99–1.10` | 18.3 s |

![Halo mass function and linear halo bias against Tinker et al. (2008, 2010)](../figures/halos_validation.png)

- On the emulated $512^3$ $1000\,h^{-1}$Mpc box, `find_halos` matches Tinker et al. (2008) within roughly 10% across $10^{13.7}\text{–}10^{14.8}\,h^{-1}M_\odot$ at $z = 0$ and down to $2 \times 10^{13}\,h^{-1}M_\odot$ at $z = 0.5$.
- On $2\times$-mesh PM boxes, softened mesh forces lower central halo densities and therefore suppress $M_{200m}$ abundances by 30%–50% when $R_{200m}$ is comparable to one mesh cell, recovering to 86%–98% of Tinker (2008) for clusters ($R_{200m} > 2$ cells); large-scale linear bias $b(M)$ still matches Tinker et al. (2010) within 1%–6% across $10^{12.4}\text{–}10^{15.1}\,h^{-1}M_\odot$.
- On synthetic NFW halos straddling periodic box corners (`tests/test_halos.py`), `find_halos` recovers $M_{200m}$, $R_{200m}$, centers, and bulk velocities within finite-particle noise, and the `jztree` GPU backend matches the CPU backend to floating-point precision.

Numbers in `validation/results/halos_validation.json`, produced by `validation/validate_halos.py --n 512 --tile 64 --steps 20`.

## Limitations

- `find_halos` is not differentiable (discrete FoF grouping and spherical-overdensity counts).
- Particle mass $m_p = \bar{\rho}_m L^3 / N$ sets the minimum resolved halo mass ($\sim 20\,m_p$); at $512^3$ in $1000\,h^{-1}$Mpc, halos below $1.3 \times 10^{13}\,h^{-1}M_\odot$ are unresolved.
- `pm_lightcone_halos` and `emulator_lightcone_halos` find halos at each shell's midpoint rather than at each individual halo's lightcone crossing time, and do not identify bound subhalos inside $R_{200m}$ (subhalos are pruned to distinct hosts).
