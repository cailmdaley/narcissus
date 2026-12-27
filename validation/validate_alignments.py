"""Validate `narcissus.fields.alignments` (NLA and TATT on shells) against CCL with FAST-PT.

Three checks, all sharing one nonlinear matter power spectrum (CCL with CAMB
HMcode-2020), so the comparison isolates the intrinsic-alignment construction:

1. Expected tomographic GI, II and BB spectra of the shell construction
   (linear algebra on the shell spectra, no sample variance) against CCL's NLA
   (`WeakLensingTracer(ia_bias=...)`) and TATT (`EulerianPTCalculator`).
2. The same spectra measured on an ensemble of lognormal mocks.
3. The NLA amplitude per shell against GLASS, BornRaytrace and UFalcon.

Writes `validation/results/alignments_validation.json` and `docs/figures/alignments_validation.png`.
Needs `pyccl` (3.3), `fastpt` (4.1), and BornRaytrace and UFalcon on `PYTHONPATH`.
"""

from __future__ import annotations

import json
import time

import jax

jax.config.update("jax_enable_x64", True)

import camb
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import pyccl as ccl
from astropy.cosmology import FlatLambdaCDM
from bornraytrace import intrinsic_alignments as brt_ia
from cosmology.compat.camb import Cosmology as CambCosmology
from glass.galaxies import _kappa_ia_nla
from UFalcon import probe_weights

from narcissus.cosmology import theory
from narcissus.fields import alignments, lensing, lognormal, sht

LMAX = 1500
LMAX_MOCK = 768
N_MOCK = 10
Z_MAX = 3.0
DX = 100.0  # shell thickness in Mpc
BIN_Z = (0.4, 0.75, 1.1)
TATT_CASES = {
    "NLA (A1=1)": dict(a1=1.0, a1delta=0.0, a2=0.0),
    "NLA eta=2 (A1=1, z_pivot=0.62)": dict(a1=1.0, a1delta=0.0, a2=0.0, eta=2.0),
    "TATT (A1=1, b_TA=1, A2=1)": dict(a1=1.0, a1delta=1.0, a2=1.0),
    "TATT DES Y3-like (A1=0.7, b_TA=1, A2=-1.4)": dict(a1=0.7, a1delta=0.7, a2=-1.4),
}
Z_PIVOT = 0.62

# ----------------------------------------------------------------------------- cosmology
H, OB, NS, S8, MNU = 0.6736, 0.0493, 0.9649, 0.811, 0.06
cosmo_ccl = ccl.Cosmology(
    Omega_c=0.2607, Omega_b=OB, h=H, n_s=NS, sigma8=S8, m_nu=MNU,
    transfer_function="boltzmann_camb", matter_power_spectrum="camb",
    extra_parameters={"camb": {"halofit_version": "mead2020"}},
)
OM = float(cosmo_ccl["Omega_m"])
cosmo = theory.Cosmology(omega_m=OM, omega_b=OB, h=H, n_s=NS, sigma_8=S8, A_s=None, m_nu=MNU)

k_tab = np.geomspace(1e-5, 100.0, 600)
z_tab = np.linspace(0.0, Z_MAX + 0.6, 121)
lnk_tab = jnp.log(jnp.asarray(k_tab))
lnpk_tab = jnp.log(jnp.asarray(np.array(
    [ccl.nonlin_matter_power(cosmo_ccl, k_tab, 1.0 / (1.0 + z)) for z in z_tab]
)))
dz_tab = float(z_tab[1] - z_tab[0])


def pk_fn(c, k, z):
    """CCL nonlinear P(k, z), bilinear in (z, ln k) of ln P."""
    k = jnp.broadcast_to(k, (z.shape[0],) + k.shape[-1:])
    iz = jnp.clip(jnp.floor(z / dz_tab).astype(int), 0, len(z_tab) - 2)
    t = (z - z_tab[0] - iz * dz_tab) / dz_tab
    rows = (1.0 - t)[:, None] * lnpk_tab[iz] + t[:, None] * lnpk_tab[iz + 1]
    return jnp.exp(jax.vmap(lambda kk, r: jnp.interp(jnp.log(kk), lnk_tab, r))(k, rows))


# ----------------------------------------------------------------------------- shells and bins
zb = theory.distance_grid(cosmo, 0.0, Z_MAX, dx=DX)
shells = theory.linear_windows(zb)
S = len(shells)
z_eff = np.array([s.zeff for s in shells])
t0 = time.perf_counter()
cls = np.asarray(theory.shell_cls_from_pk(cosmo, shells, LMAX, pk_fn))
t_cls = time.perf_counter() - t0
print(f"{S} shells of {DX} Mpc to z = {Z_MAX}; shell spectra in {t_cls:.1f} s", flush=True)

z_nz = np.linspace(0.0, Z_MAX, 1501)
nz = np.stack([np.exp(-0.5 * ((z_nz - zc) / (0.1 * (1 + zc))) ** 2) for zc in BIN_Z])
nz[:, 0] = 0.0
B = len(BIN_Z)

d_h = theory.C_KMS / (100.0 * H)
chi = np.asarray(theory.comoving_distance(cosmo, jnp.asarray(z_eff))) / d_h
e_z = np.asarray(theory.hubble_e(cosmo, jnp.asarray(z_eff)))
w_lens = np.array([float(lensing.shell_lensing_weight(s.za, s.wa, s.zeff)) for s in shells])
chi_src = np.asarray(theory.comoving_distance(cosmo, jnp.asarray(z_nz))) / d_h
w_born = np.asarray(lensing.born_source_weights(
    jnp.asarray(nz), z_eff, w_lens, chi, e_z, OM, chi_sources=jnp.asarray(chi_src)
))  # (B, S)
p_ia = np.asarray(theory.partition_nz(z_nz, jnp.asarray(nz), shells, method="restrict", normalize=True).T)  # (B, S)

ell = np.arange(LMAX + 1)
ks2 = np.asarray(lensing.kappa_to_shear_factor(LMAX)) ** 2

# ----------------------------------------------------------------------------- CCL references
lens_tr = [ccl.WeakLensingTracer(cosmo_ccl, dndz=(z_nz, n)) for n in nz]
ptc = ccl.nl_pt.EulerianPTCalculator(
    with_NC=False, with_IA=True, log10k_min=-4, log10k_max=2, nk_per_decade=20, cosmo=cosmo_ccl
)
ia_unit = [ccl.WeakLensingTracer(cosmo_ccl, dndz=(z_nz, n), has_shear=False,
                                 ia_bias=(z_nz, np.ones_like(z_nz)), use_A_ia=False) for n in nz]
m_tr = ccl.nl_pt.PTMatterTracer()
ell_ccl = np.unique(np.concatenate([np.arange(2, 30), np.geomspace(30, LMAX, 60).astype(int)])).astype(float)
pairs = [(i, j) for i in range(B) for j in range(i, B)]


def ccl_case(par):
    c1, cd, c2 = ccl.nl_pt.translate_IA_norm(cosmo_ccl, z=z_nz, a1=par["a1"], a1delta=par["a1delta"], a2=par["a2"])
    scale = ((1 + z_nz) / (1 + Z_PIVOT)) ** par.get("eta", 0.0)
    c1, cd = c1 * scale, cd * scale
    out = {"GG": {}, "GI": {}, "II": {}, "BB": {}}
    if par["a1delta"] == 0.0 and par["a2"] == 0.0:  # NLA through the standard tracer
        ia_tr = [ccl.WeakLensingTracer(cosmo_ccl, dndz=(z_nz, n), has_shear=False,
                                       ia_bias=(z_nz, par["a1"] * scale)) for n in nz]
        for i, j in pairs:
            out["GI"][(i, j)] = ccl.angular_cl(cosmo_ccl, lens_tr[i], ia_tr[j], ell_ccl)
            out["II"][(i, j)] = ccl.angular_cl(cosmo_ccl, ia_tr[i], ia_tr[j], ell_ccl)
            out["BB"][(i, j)] = np.zeros_like(ell_ccl)
    else:
        tr = ccl.nl_pt.PTIntrinsicAlignmentTracer(c1=(z_nz, c1), c2=(z_nz, c2), cdelta=(z_nz, cd))
        pk_ii = ptc.get_biased_pk2d(tr, tracer2=tr)
        pk_bb = ptc.get_biased_pk2d(tr, tracer2=tr, return_ia_bb=True)
        pk_gi = ptc.get_biased_pk2d(tr, tracer2=m_tr)
        for i, j in pairs:
            out["GI"][(i, j)] = ccl.angular_cl(cosmo_ccl, lens_tr[i], ia_unit[j], ell_ccl, p_of_k_a=pk_gi)
            out["II"][(i, j)] = ccl.angular_cl(cosmo_ccl, ia_unit[i], ia_unit[j], ell_ccl, p_of_k_a=pk_ii)
            out["BB"][(i, j)] = ccl.angular_cl(cosmo_ccl, ia_unit[i], ia_unit[j], ell_ccl, p_of_k_a=pk_bb)
    for i, j in pairs:
        out["GG"][(i, j)] = ccl.angular_cl(cosmo_ccl, lens_tr[i], lens_tr[j], ell_ccl)
    return out


# ----------------------------------------------------------------------------- TATT basis
k_pt = np.logspace(-4, 2, 120)
t0 = time.perf_counter()
basis = alignments.tatt_basis_pk(k_pt, ccl.linear_matter_power(cosmo_ccl, k_pt, 1.0))
t_basis = time.perf_counter() - t0
basis_ccl = dict(zip(
    alignments._TATT_BASIS,
    (ptc.ia_ta[0] + ptc.ia_ta[1], ptc.ia_mix[0] + ptc.ia_mix[1], ptc.ia_ta[2], ptc.ia_tt[0],
     ptc.ia_mix[2], ptc.ia_ta[3], ptc.ia_tt[1], ptc.ia_mix[3]),
))
k_ccl = ptc.k_s
basis_err = {
    name: float(np.max(np.abs(np.interp(k_ccl, k_pt, basis[name]) - np.ravel(basis_ccl[name])))
                / np.max(np.abs(basis_ccl[name])))
    for name in alignments._TATT_BASIS
}
print("FAST-PT basis vs CCL templates (max abs diff / max):", basis_err, flush=True)
t0 = time.perf_counter()
basis_cls = alignments.tatt_shell_spectra(cosmo, shells, LMAX, k_pt, basis)
jax.block_until_ready(basis_cls)
t_basis_cls = time.perf_counter() - t0


def narcissus_expected(par):
    """Expected bin spectra of the shell construction: linear algebra on shell spectra."""
    eta = par.get("eta", 0.0)
    c1, cd, c2 = alignments.tatt_amplitudes(
        cosmo, jnp.asarray(z_eff), a1=par["a1"], a1delta=par["a1delta"], a2=par["a2"],
        eta1=eta, z_pivot=Z_PIVOT,
    )
    gain, f_e, f_b = alignments._tatt_split(jnp.asarray(cls), basis_cls, cd, c2)
    r_e = jnp.einsum("lij,lkj->ikl", f_e, f_e)
    r_b = jnp.einsum("lij,lkj->ikl", f_b, f_b)
    lin = np.asarray(c1)[:, None] + np.asarray(gain)  # (S, nl)
    a_ia = p_ia[:, :, None] * lin[None]  # (B, S, nl)
    gg = np.einsum("bs,stl,ct->bcl", w_born, cls, w_born) * ks2
    gi = np.einsum("bs,stl,ctl->bcl", w_born, cls, a_ia) * ks2
    ii = (np.einsum("bsl,stl,ctl->bcl", a_ia, cls, a_ia)
          + np.einsum("bs,stl,ct->bcl", p_ia, np.asarray(r_e), p_ia)) * ks2
    bb = np.einsum("bs,stl,ct->bcl", p_ia, np.asarray(r_b), p_ia) * ks2
    return {"GG": gg, "GI": gi, "II": ii, "BB": bb}


# ----------------------------------------------------------------------------- mocks
@jax.jit
def _tatt_draw(d_alm, cls_m, basis_m, w, c1, cd, c2, latents):
    return alignments.tatt_intrinsic_shear_alm(d_alm, cls_m, basis_m, c1, cd, c2, latents, weights=w)


def tatt_draw(d_alm, c1, cd, c2, key):
    lm = LMAX_MOCK
    latents = jax.random.normal(key, (2, S, (lm + 1) ** 2))
    return _tatt_draw(d_alm, jnp.asarray(cls[:, :, : lm + 1]), {n: v[:, :, : lm + 1] for n, v in basis_cls.items()},
                      jnp.asarray(p_ia), c1, cd, c2, latents)


def mock_spectra(par, n_mock, key):
    eta = par.get("eta", 0.0)
    c1, cd, c2 = alignments.tatt_amplitudes(
        cosmo, jnp.asarray(z_eff), a1=par["a1"], a1delta=par["a1delta"], a2=par["a2"],
        eta1=eta, z_pivot=Z_PIVOT,
    )
    lm = LMAX_MOCK
    acc = {k: np.zeros((B, B, lm + 1)) for k in ("GG", "GI", "II", "BB")}
    sq = {k: np.zeros((B, B, lm + 1)) for k in ("GI", "II")}
    for r, d_alm in enumerate(delta_mocks):
        k_ia = jax.random.fold_in(key, r)
        kap = jnp.asarray(w_born) @ d_alm
        e_g = sht.almxfl(kap, lensing.kappa_to_shear_factor(lm), lmax=lm)
        ia = tatt_draw(d_alm, c1, cd, c2, k_ia)
        for i in range(B):
            for j in range(B):
                gi = np.asarray(sht.alm2cl(e_g[i], ia[j, 0], lmax=lm))
                ii = np.asarray(sht.alm2cl(ia[i, 0], ia[j, 0], lmax=lm))
                acc["GG"][i, j] += np.asarray(sht.alm2cl(e_g[i], e_g[j], lmax=lm))
                acc["GI"][i, j] += gi
                acc["II"][i, j] += ii
                acc["BB"][i, j] += np.asarray(sht.alm2cl(ia[i, 1], ia[j, 1], lmax=lm))
                sq["GI"][i, j] += gi**2
                sq["II"][i, j] += ii**2
    mean = {k: v / n_mock for k, v in acc.items()}
    err = {k: np.sqrt(np.maximum(sq[k] / n_mock - mean[k] ** 2, 0.0) / n_mock) for k in sq}
    return mean, err


gen_lmax = int(1.5 * LMAX_MOCK)
t0 = time.perf_counter()
gls_mock = lognormal.solve_gaussian_spectra(jnp.asarray(cls[:, :, : gen_lmax + 1]), nthreads=8)
gls_mock = lognormal.ensure_positive_definite(gls_mock)[0]
var_mock = lognormal.cl2var(jnp.diagonal(gls_mock, axis1=0, axis2=1).T)
print(f"Gaussian spectra solved in {time.perf_counter() - t0:.1f} s", flush=True)
t0 = time.perf_counter()
delta_mocks = []
for r in range(N_MOCK):
    lat = jax.random.normal(jax.random.key(1000 + r), (S, (gen_lmax + 1) ** 2))
    alms = lognormal.correlate_latents(gls_mock, lat, gen_lmax)
    maps = lognormal.gaussian_alms_to_lognormal_shells(alms, var_mock, lmax=LMAX_MOCK, grid="GL", nthreads=8)
    delta_mocks.append(jnp.stack([sht.map2alm_gl(m, LMAX_MOCK, nthreads=8) for m in maps]))
    del alms, maps
print(f"{N_MOCK} lognormal mocks in {time.perf_counter() - t0:.1f} s", flush=True)


results = {"setup": dict(lmax=LMAX, lmax_mock=LMAX_MOCK, n_mock=N_MOCK, n_shells=S, dx_mpc=DX,
                         bins=BIN_Z, sigma_z="0.1(1+z)", omega_m=OM, z_pivot=Z_PIVOT),
           "timing_s": dict(shell_cls=t_cls, fastpt_basis=t_basis, tatt_shell_spectra=t_basis_cls),
           "fastpt_basis_vs_ccl": basis_err, "cases": {}}
# ----------------------------------------------------------------------------- amplitude vs other codes
pars = camb.set_params(H0=100 * H, ombh2=OB * H**2, omch2=0.2607 * H**2, mnu=MNU, ns=NS, As=2.1e-9)
camb_bg = camb.get_background(pars)


class GlassCosmo(CambCosmology):
    """GLASS's CAMB cosmology adapter has no growth factor; take CCL's."""

    def growth_factor(self, z):
        return ccl.growth_factor(cosmo_ccl, 1.0 / (1.0 + np.asarray(z)))


glass_cosmo = GlassCosmo(camb_bg)
astro = FlatLambdaCDM(H0=100 * H, Om0=OM, Ob0=OB, Tcmb0=0.0)
z_a = z_eff
f_narc = np.asarray(alignments.nla_amplitude(cosmo, jnp.asarray(z_a), a_ia=1.0))
f_ccl = -5e-14 * ccl.physical_constants.RHO_CRITICAL * OM / ccl.growth_factor(cosmo_ccl, 1 / (1 + z_a))
f_glass = np.array([_kappa_ia_nla(1.0, z, 1.0, glass_cosmo) for z in z_a])
f_brt = brt_ia.F_nla(z_a, OM, 1.0, theory.C1_RHO_CRIT)
f_ufa = np.array([probe_weights.F_NLA_model(z, 1.0, 0.0, 0.0, astro) for z in z_a])
amp = {name: dict(max_rel_dev=float(np.max(np.abs(f / f_ccl - 1))), mean_ratio=float(np.mean(f / f_ccl)))
       for name, f in [("narcissus", f_narc), ("GLASS 2026.5", f_glass), ("BornRaytrace", f_brt), ("UFalcon 2.0.0", f_ufa)]}
amp["glass_omega_m0_excludes_massive_nu"] = float(glass_cosmo.Omega_m0)
print("NLA amplitude over CCL:", amp, flush=True)
results["nla_amplitude_vs_ccl"] = amp

# ----------------------------------------------------------------------------- run
def band(x, lo, hi, ell_axis):
    sel = (ell_axis >= lo) & (ell_axis <= hi)
    return float(np.mean(x[..., sel]))


plots = {}
key = jax.random.key(42)
for name, par in TATT_CASES.items():
    print(f"--- {name}", flush=True)
    ref = ccl_case(par)
    exp = narcissus_expected(par)
    mock, mock_err = mock_spectra(par, N_MOCK, jax.random.fold_in(key, len(plots)))
    case = {}
    for kind in ("GG", "GI", "II", "BB"):
        for i, j in pairs:
            r_exp = np.interp(ell_ccl, ell, exp[kind][i, j])
            r_ccl = ref[kind][(i, j)]
            r_mock = np.interp(ell_ccl, np.arange(LMAX_MOCK + 1), mock[kind][i, j])
            ii_scale = np.abs(ref["II"][(i, j)]) if kind == "BB" else np.abs(r_ccl)
            entry = {
                "expected_over_ccl_100_1500": band(r_exp / np.where(r_ccl == 0, 1, r_ccl), 100, 1500, ell_ccl)
                if kind != "BB" else None,
                "expected_over_ccl_10_100": band(r_exp / np.where(r_ccl == 0, 1, r_ccl), 10, 100, ell_ccl)
                if kind != "BB" else None,
                "max_abs_dev_over_ccl_ii_20_1500": band(np.abs(r_exp - r_ccl) / ii_scale, 20, 1500, ell_ccl)
                if kind == "BB" else None,
                "mock_over_expected_100_700": band(r_mock / np.interp(ell_ccl, ell, exp[kind][i, j]), 100, 700, ell_ccl),
            }
            case[f"{kind}_{i}{j}"] = entry
        print(kind, {k: (v["expected_over_ccl_100_1500"], v["mock_over_expected_100_700"])
                     for k, v in case.items() if k.startswith(kind)}, flush=True)
    results["cases"][name] = case
    plots[name] = dict(ref=ref, exp=exp, mock=mock, mock_err=mock_err)

# ----------------------------------------------------------------------------- timing
c1, cd, c2 = alignments.tatt_amplitudes(cosmo, jnp.asarray(z_eff), a1=1.0, a1delta=1.0, a2=1.0)
d_alm = jnp.asarray(np.random.default_rng(1).normal(size=(S, sht.nalm(LMAX)))).astype(jnp.complex128)
nla_fn = jax.jit(lambda d: alignments.intrinsic_shear_alm(d, c1, weights=jnp.asarray(p_ia)))
tatt_lat = jax.random.normal(key, (2, S, (LMAX + 1) ** 2))
tatt_fn = jax.jit(lambda d, z: alignments.tatt_intrinsic_shear_alm(
    d, jnp.asarray(cls), basis_cls, c1, cd, c2, z, weights=jnp.asarray(p_ia)))
for fn, args, label in [(nla_fn, (d_alm,), "nla_shear_alm"), (tatt_fn, (d_alm, tatt_lat), "tatt_shear_alm")]:
    jax.block_until_ready(fn(*args))
    t0 = time.perf_counter()
    for _ in range(3):
        jax.block_until_ready(fn(*args))
    results["timing_s"][f"{label}_S{S}_B{B}_lmax{LMAX}"] = (time.perf_counter() - t0) / 3
print("timing:", results["timing_s"], flush=True)

with open("validation/results/alignments_validation.json", "w") as f:
    json.dump(results, f, indent=1)

# ----------------------------------------------------------------------------- figure
plt.style.use("docs/assets/narcissus.mplstyle")
fig, axes = plt.subplots(2, 3, figsize=(13, 7), sharex=True)
show = ["NLA (A1=1)", "TATT (A1=1, b_TA=1, A2=1)", "TATT DES Y3-like (A1=0.7, b_TA=1, A2=-1.4)"]
ell_m = np.arange(LMAX_MOCK + 1)
for col, name in enumerate(show):
    d = plots[name]
    ax, axr = axes[0, col], axes[1, col]
    i, j = 1, 1
    for c, kind, lab in [("C0", "GI", r"$-C_\ell^{GI}$"), ("C1", "II", r"$C_\ell^{II}$"), ("C2", "BB", r"$C_\ell^{BB}$")]:
        sign = -1 if kind == "GI" else 1
        ref = sign * d["ref"][kind][(i, j)]
        if np.any(ref > 0):
            ax.loglog(ell_ccl, ell_ccl * (ell_ccl + 1) * ref / (2 * np.pi), color=c, label=f"{lab} CCL")
        m = sign * d["mock"][kind][i, j]
        ax.loglog(ell_m[2:], (ell_m * (ell_m + 1) * m / (2 * np.pi))[2:], color=c, ls="", marker=".", ms=1.5,
                  alpha=0.5, label=f"{lab} mocks")
        if kind != "BB":
            ratio = np.interp(ell_ccl, ell, d["exp"][kind][i, j]) / d["ref"][kind][(i, j)]
            axr.semilogx(ell_ccl, ratio, color=c, label=f"{kind} shells / CCL")
            rm = d["mock"][kind][i, j] / d["exp"][kind][i, j, : LMAX_MOCK + 1]
            nb = 24
            edges = np.unique(np.geomspace(10, LMAX_MOCK, nb).astype(int))
            cen = np.sqrt(edges[:-1] * edges[1:])
            rb = [np.mean(rm[a:b]) for a, b in zip(edges[:-1], edges[1:])]
            axr.semilogx(cen, rb, color=c, ls="", marker="o", ms=3, label=f"{kind} mocks / shells")
    ax.set_title(name, fontsize=9)
    axr.axhline(1, color="k", lw=0.5)
    axr.set_ylim(0.8, 1.2)
    axr.set_xlabel(r"multipole $\ell$")
axes[0, 0].set_ylabel(r"$\ell(\ell+1)C_\ell/2\pi$, bin 2 $\times$ bin 2")
axes[1, 0].set_ylabel("ratio")
axes[0, 0].legend(fontsize=6, ncol=2)
axes[1, 0].legend(fontsize=6)
fig.tight_layout()
fig.savefig("docs/figures/alignments_validation.png", dpi=150)
print("done", flush=True)
