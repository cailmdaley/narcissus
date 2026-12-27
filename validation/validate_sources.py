"""Two-point signatures of higher-order source effects and density-dependent shear bias on lognormal mocks.

For an ensemble of lognormal skies (65 shells of 100 Mpc to z = 3, Gauss-Legendre
grids, lmax = 768), builds the per-shell Born convergence and shear and forms the
number-weighted mean shape of three source bins with `sources.source_shear_maps`,
switching on one effect at a time. Paired realisations (same skies) give the
change in the E- and B-mode spectra relative to the plain projected shear with
little sample variance. One case gives the shear a multiplicative bias
proportional to the projected overdensity of all sources; for an overdensity
independent of the shear, its spectra are also compared with the mode coupling
of `selection.expected_cls`. A last case weights NLA intrinsic alignments by source
clustering and compares the change in the II spectrum with the density-weighting
term of TATT from CCL/FAST-PT.

Writes `validation/results/sources_validation.json` and `docs/figures/sources_validation.png`.
"""

from __future__ import annotations

import json
import time

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import pyccl as ccl
import treecorr

from narcissus.cosmology import theory
from narcissus.fields import alignments, lensing, lognormal, sht
from narcissus.galaxies import sources
from narcissus.observe import selection

LMAX = 768
N_MOCK = 10
Z_MAX = 3.0
DX = 100.0
BIN_Z = (0.4, 0.75, 1.1)
BIAS = 1.0
ALPHA = 2.0
M1 = -0.1  # multiplicative bias per unit projected source overdensity
NT, NP = sht.gl_shape(LMAX, oversample=1.5)
NSIDE_TC = 256  # pair-count estimator on HEALPix pixel centres (13.7 arcmin)
N_TC = N_MOCK  # mocks measured with TreeCorr
TC_CFG = dict(min_sep=30.0, max_sep=300.0, nbins=7, sep_units="arcmin", bin_slop=0.0, num_threads=8)

cosmo_ccl = ccl.Cosmology(
    Omega_c=0.2607, Omega_b=0.0493, h=0.6736, n_s=0.9649, sigma8=0.811, m_nu=0.06,
    transfer_function="boltzmann_camb", matter_power_spectrum="camb",
    extra_parameters={"camb": {"halofit_version": "mead2020"}},
)
OM = float(cosmo_ccl["Omega_m"])
cosmo = theory.Cosmology(omega_m=OM, omega_b=0.0493, h=0.6736, n_s=0.9649, sigma_8=0.811, A_s=None, m_nu=0.06)
k_tab = np.geomspace(1e-5, 100.0, 600)
z_tab = np.linspace(0.0, Z_MAX + 0.6, 121)
dz_tab = z_tab[1] - z_tab[0]
lnk_tab = jnp.log(jnp.asarray(k_tab))
lnpk_tab = jnp.log(jnp.asarray(np.array([ccl.nonlin_matter_power(cosmo_ccl, k_tab, 1 / (1 + z)) for z in z_tab])))


def pk_fn(c, k, z):
    k = jnp.broadcast_to(k, (z.shape[0],) + k.shape[-1:])
    iz = jnp.clip(jnp.floor(z / dz_tab).astype(int), 0, len(z_tab) - 2)
    t = (z - iz * dz_tab) / dz_tab
    rows = (1 - t)[:, None] * lnpk_tab[iz] + t[:, None] * lnpk_tab[iz + 1]
    return jnp.exp(jax.vmap(lambda kk, r: jnp.interp(jnp.log(kk), lnk_tab, r))(k, rows))


zb = theory.distance_grid(cosmo, 0.0, Z_MAX, dx=DX)
shells = theory.linear_windows(zb)
S = len(shells)
z_eff = np.array([s.zeff for s in shells])
gen_lmax = int(1.5 * LMAX)
cls = theory.shell_cls_from_pk(cosmo, shells, gen_lmax, pk_fn)
gls = lognormal.ensure_positive_definite(lognormal.solve_gaussian_spectra(cls, nthreads=8))[0]
var = lognormal.cl2var(jnp.diagonal(gls, axis1=0, axis2=1).T)

d_h = theory.C_KMS / (100.0 * 0.6736)
chi = np.asarray(theory.comoving_distance(cosmo, jnp.asarray(z_eff))) / d_h
e_z = np.asarray(theory.hubble_e(cosmo, jnp.asarray(z_eff)))
w_lens = np.array([float(lensing.shell_lensing_weight(s.za, s.wa, s.zeff)) for s in shells])
w_shell = lensing.born_weights(jnp.asarray(chi), z_eff, w_lens, chi, e_z, OM)  # (S, S)
z_nz = np.linspace(0.0, Z_MAX, 1501)
nz = np.stack([np.exp(-0.5 * ((z_nz - zc) / (0.1 * (1 + zc))) ** 2) for zc in BIN_Z])
p = theory.partition_nz(z_nz, jnp.asarray(nz), shells, method="restrict", normalize=True).T  # (B, S)
B = len(BIN_Z)
f_nla = alignments.nla_amplitude(cosmo, jnp.asarray(z_eff), a_ia=1.0)
ks = lensing.kappa_to_shear_factor(LMAX)
import healpy as hp

hp_radec = hp.pix2ang(NSIDE_TC, np.arange(12 * NSIDE_TC**2), lonlat=True)

CASES = {
    "reduced shear": dict(reduced_shear=True),
    f"magnification bias (alpha={ALPHA})": dict(reduced_shear=False, mag_alpha=ALPHA),
    f"source clustering (b={BIAS})": dict(reduced_shear=False, bias=BIAS),
    "all three": dict(reduced_shear=True, mag_alpha=ALPHA, bias=BIAS),
    f"shear bias m = {M1} x": dict(reduced_shear=False),
}


def syn(alm, spin=0):
    return sht.alm2map_gl(alm, LMAX, spin=spin, ntheta=NT, nphi=NP, nthreads=8)


def xip(res, weighted):
    """TreeCorr xi_+ of each bin on HEALPix pixel centres; pair-weighted by the source number or uniform."""
    lm = 3 * NSIDE_TC - 1
    ra, dec = hp_radec
    out = []
    for b in range(B):
        e = sht.alm2map(_trunc(sht.map2alm_gl(res.mean[b], LMAX, spin=2, nthreads=8), lm), NSIDE_TC, lmax=lm, spin=2)
        w = sht.alm2map(_trunc(sht.map2alm_gl(res.number[b], LMAX, nthreads=8), lm), NSIDE_TC, lmax=lm) if weighted else None
        cat = treecorr.Catalog(ra=ra, dec=dec, ra_units="deg", dec_units="deg", g1=np.asarray(e[0]), g2=np.asarray(e[1]),
                               w=None if w is None else np.asarray(w))
        gg = treecorr.GGCorrelation(**TC_CFG)
        gg.process(cat)
        out.append(gg.xip.copy())
    return np.array(out), gg.meanr.copy()


def _trunc(alm, lm):
    """Keep multipoles up to `lm` of HEALPix-ordered coefficients with band limit LMAX."""
    ell, m = sht.alm_ell_m(LMAX)
    return alm[..., (ell <= lm) & (m <= lm)]


def spectra(maps):
    alm = jnp.stack([sht.map2alm_gl(m, LMAX, spin=2, nthreads=8) for m in maps])  # (B, 2, nalm)
    return np.asarray(sht.alm2cl(alm[:, 0], lmax=LMAX)), np.asarray(sht.alm2cl(alm[:, 1], lmax=LMAX))


acc = {name: {"dE": [], "B": [], "dxi_map": [], "dxi_pair": []} for name in CASES}
ia_acc = {"II": [], "II_clustered": []}
base_e = []
t0 = time.perf_counter()
for r in range(N_MOCK):
    lat = jax.random.normal(jax.random.key(2000 + r), (S, (gen_lmax + 1) ** 2))
    alms = lognormal.correlate_latents(gls, lat, gen_lmax)
    maps = lognormal.gaussian_alms_to_lognormal_shells(alms, var, lmax=LMAX, grid="GL", nthreads=8)
    d_alm = jnp.stack([sht.map2alm_gl(m, LMAX, nthreads=8) for m in maps])
    del alms, maps
    k_alm = w_shell @ d_alm
    delta = jnp.stack([syn(a) for a in d_alm])
    kappa = jnp.stack([syn(a) for a in k_alm])
    gamma = jnp.stack([syn(jnp.stack([sht.almxfl(a, ks, LMAX), jnp.zeros_like(a)]), spin=2) for a in k_alm])
    crowding = jnp.tensordot(p.mean(0), delta, axes=1)  # projected overdensity of all sources
    base = sources.source_shear_maps(kappa, gamma, p, reduced_shear=False)
    e0, _ = spectra(base.mean)
    base_e.append(e0)
    if r < N_TC:
        xi0, theta = xip(base, weighted=False)
    for name, kw in CASES.items():
        m = M1 * crowding if name.startswith("shear bias") else 0.0
        res = sources.source_shear_maps(kappa, gamma, p, delta_shells=delta, shear_bias=m, **kw)
        e, b = spectra(res.mean)
        acc[name]["dE"].append(e / e0 - 1.0)
        acc[name]["B"].append(b / e0)
        if r < N_TC:
            acc[name]["dxi_map"].append(xip(res, weighted=False)[0] / xi0 - 1.0)
            acc[name]["dxi_pair"].append(xip(res, weighted=True)[0] / xi0 - 1.0)
    ia = jnp.stack([syn(a, spin=2) for a in alignments.intrinsic_shear_alm(d_alm, f_nla)])
    zero = jnp.zeros_like(gamma)
    ia_acc["II"].append(spectra(sources.source_shear_maps(kappa, zero, p, reduced_shear=False, intrinsic_shells=ia).mean)[0])
    ia_acc["II_clustered"].append(spectra(sources.source_shear_maps(
        kappa, zero, p, reduced_shear=False, intrinsic_shells=ia, delta_shells=delta, bias=BIAS).mean)[0])
    print(f"mock {r + 1}/{N_MOCK} at {time.perf_counter() - t0:.0f} s", flush=True)

ell = np.arange(LMAX + 1)
edges = np.unique(np.geomspace(10, LMAX, 16).astype(int))
cen = np.sqrt(edges[:-1] * edges[1:])


def binned(x):
    x = np.asarray(x)
    return np.stack([x[..., a:b].mean(-1) for a, b in zip(edges[:-1], edges[1:])], axis=-1)


results = {"theta_arcmin": theta.tolist(), "setup": dict(lmax=LMAX, n_mock=N_MOCK, n_shells=S, dx_mpc=DX, bins=BIN_Z, bias=BIAS, mag_alpha=ALPHA,
                         grid=f"GL {NT}x{NP}"), "ell_bin_centres": cen.tolist(), "cases": {}}
for name in CASES:
    de = binned(acc[name]["dE"])  # (N, B, nb)
    bb = binned(acc[name]["B"])
    results["cases"][name] = dict(
        dE_over_E_mean=de.mean(0).tolist(), dE_over_E_err=(de.std(0) / np.sqrt(N_MOCK)).tolist(),
        B_over_E_mean=bb.mean(0).tolist(),
        dxip_over_xip_map=np.mean(acc[name]["dxi_map"], 0).tolist(),
        dxip_over_xip_map_err=(np.std(acc[name]["dxi_map"], 0) / np.sqrt(N_TC)).tolist(),
        dxip_over_xip_pair=np.mean(acc[name]["dxi_pair"], 0).tolist(),
        dxip_over_xip_pair_err=(np.std(acc[name]["dxi_pair"], 0) / np.sqrt(N_TC)).tolist(),
    )
    print(name, "dE/E at ell~", np.round(cen[[3, 8, 13]]), np.round(de.mean(0)[:, [3, 8, 13]], 5), flush=True)

# density-weighted NLA on shells against CCL TATT with b_TA = 1
ii_ratio = binned(np.asarray(ia_acc["II_clustered"]) / np.asarray(ia_acc["II"]) - 1.0)
ptc = ccl.nl_pt.EulerianPTCalculator(with_NC=False, with_IA=True, log10k_min=-4, log10k_max=2,
                                     nk_per_decade=20, cosmo=cosmo_ccl)
tta_ratio = []
for b in range(B):
    ia_tr = ccl.WeakLensingTracer(cosmo_ccl, dndz=(z_nz, nz[b]), has_shear=False,
                                  ia_bias=(z_nz, np.ones_like(z_nz)), use_A_ia=False)
    out = []
    for a1d in (0.0, BIAS):
        c1, cd, c2 = ccl.nl_pt.translate_IA_norm(cosmo_ccl, z=z_nz, a1=1.0, a1delta=a1d, a2=0.0)
        tr = ccl.nl_pt.PTIntrinsicAlignmentTracer(c1=(z_nz, c1), c2=(z_nz, c2), cdelta=(z_nz, cd))
        out.append(ccl.angular_cl(cosmo_ccl, ia_tr, ia_tr, cen, p_of_k_a=ptc.get_biased_pk2d(tr, tracer2=tr)))
    tta_ratio.append(out[1] / out[0] - 1.0)
results["density_weighted_nla"] = dict(
    shells_clustered_II_over_II_minus_1=ii_ratio.mean(0).tolist(),
    err=(ii_ratio.std(0) / np.sqrt(N_MOCK)).tolist(),
    ccl_tatt_bTA1_II_over_NLA_minus_1=np.array(tta_ratio).tolist(),
)
print("density-weighted NLA, shells:", np.round(ii_ratio.mean(0)[:, [3, 8, 13]], 4),
      "CCL TATT b_TA=1:", np.round(np.array(tta_ratio)[:, [3, 8, 13]], 3), flush=True)

# shear bias following an overdensity independent of the shear, against the mode coupling of its map
NS, LM, N_IND, M_IND = 256, 384, 40, -0.5
x_ind = sht.alm2map(_trunc(sht.map2alm_gl(crowding, LMAX, nthreads=8), LM), NS, lmax=LM)  # last mock above
c_in = jnp.asarray(np.mean(base_e, axis=0)[-1][: LM + 1])
bias_map = 1.0 + M_IND * x_ind
expected = np.asarray(selection.expected_cls(c_in[None, None], bias_map[None], lmax=LM, spins=(2, 2), nthreads=8))
measured = []
for r in range(N_IND):
    real = jax.random.normal(jax.random.key(7000 + r), ((LM + 1) ** 2,))
    e_alm = sht.almxfl(sht.real_to_complex_alm(real, LM), jnp.sqrt(c_in), LM)
    g = sht.alm2map(jnp.stack([e_alm, jnp.zeros_like(e_alm)]), NS, lmax=LM, spin=2, nthreads=8)
    obs = sources.source_shear_maps(jnp.zeros((1, g.shape[-1])), g[None], jnp.ones((1, 1)), shear_bias=M_IND * x_ind).mean[0]
    a0, a = (sht.map2alm(q, LM, spin=2, nthreads=8) for q in (g, obs))
    c0 = sht.alm2cl(a0[0], lmax=LM)
    measured.append(np.stack([sht.alm2cl(a[0], lmax=LM) - c0 + c_in, sht.alm2cl(a[1], lmax=LM)]))
ind_edges = np.unique(np.geomspace(10, LM, 10).astype(int))
ind = {k: np.array([v[..., a:b].mean(-1) / c_in[a:b].mean() for a, b in zip(ind_edges[:-1], ind_edges[1:])])
       for k, v in (("expected", expected), ("measured", np.array(measured)))}
mean, err = ind["measured"].mean(1), ind["measured"].std(1) / np.sqrt(N_IND)
results["independent_shear_bias"] = dict(
    m1=M_IND, overdensity_rms=float(jnp.std(x_ind)), n_mock=N_IND, ell_edges=ind_edges.tolist(),
    dE_expected=(ind["expected"][:, 0] - 1).tolist(), dE_measured=(mean[:, 0] - 1).tolist(), dE_err=err[:, 0].tolist(),
    B_expected=ind["expected"][:, 1].tolist(), B_measured=mean[:, 1].tolist(), B_err=err[:, 1].tolist())
print("independent shear bias", json.dumps(results["independent_shear_bias"]), flush=True)

with open("validation/results/sources_validation.json", "w") as f:
    json.dump(results, f, indent=1)

plt.style.use("docs/assets/narcissus.mplstyle")
fig, axes = plt.subplots(2, 3, figsize=(14, 7.5))
th = np.array(results["theta_arcmin"])
for b in range(B):
    ax, axr = axes[0, b], axes[1, b]
    for i, name in enumerate(CASES):
        e = results["cases"][name]
        ax.errorbar(cen, 100 * np.array(e["dE_over_E_mean"])[b], 100 * np.array(e["dE_over_E_err"])[b],
                    color=f"C{i}", marker="o", ms=3, label=name)
        ax.plot(cen, 100 * np.array(e["B_over_E_mean"])[b], color=f"C{i}", ls=":", lw=1)
        axr.errorbar(th, 100 * np.array(e["dxip_over_xip_pair"])[b], 100 * np.array(e["dxip_over_xip_pair_err"])[b],
                     color=f"C{i}", marker="o", ms=3, label=f"{name}, pair-weighted")
        axr.plot(th, 100 * np.array(e["dxip_over_xip_map"])[b], color=f"C{i}", ls="--", lw=1)
    for a_ in (ax, axr):
        a_.axhline(0, color="k", lw=0.5)
        a_.set_xscale("log")
    ax.set_xlabel(r"multipole $\ell$")
    axr.set_xlabel(r"separation $\theta$ [arcmin]")
    ax.set_title(f"source bin $z = {BIN_Z[b]}$", fontsize=9)
axes[0, 0].set_ylabel(r"$\Delta C_\ell^{EE}/C_\ell^{EE}$, $C_\ell^{BB}/C_\ell^{EE}$ [%]")
axes[1, 0].set_ylabel(r"$\Delta\xi_+/\xi_+$ [%]")
axes[0, 1].set_title("source bin $z = 0.75$\nper-pixel mean shear map: E change (solid), B/E (dotted)", fontsize=9)
axes[1, 1].set_title("pair-weighted estimator (solid) and per-pixel mean (dashed)", fontsize=9)
axes[0, 0].legend(fontsize=7)
fig.tight_layout()
fig.savefig("docs/figures/sources_validation.png", dpi=150)
print("done", flush=True)
