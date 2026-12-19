"""Validate the Lagrangian operator basis painted by `nbody` against hybrid-EFT spectrum codes and theory.

Subcommands (scratch files go to `$LAGOPS_WORK`, default `/mnt/cail/tmp/narcissus-builds/lagrangian-operators/work`):

- `box` (three times: two paired PM runs, then the painting): particle-mesh box at
  z = 0.5 with paired fixed-amplitude initial conditions; the particles carry the weights
  of `nbody._operator_channels`, the painter's own, with tensors projected on the x-y
  plane, and are painted on a mesh; all auto- and cross-spectra of the scalars and the
  tensor E modes crossed with the scalars are measured. Writes `box.npz`.
- `reference`: run with a Python that has `aemulus_heft`, `velocileptors` and
  `spinosaurus`: the Aemulus-nu HEFT emulator (N-body) and one-loop LPT (velocileptors
  RKECLEFT) basis spectra at the box redshift, and, after `lightcone`, Aemulus-nu and
  spinosaurus (one-loop LPT for shapes) at the lightcone redshifts. Writes
  `reference.npz` and `reference_lightcone.npz`.
- `lightcone`: particle-mesh lightcone at nside 256 with every operator painted;
  checks the linear bias and alignment shells against `spectra`/`alignments`, and the
  skewness of the quadratic alignment terms against the Gaussian TATT draw.
  Writes `lightcone.npz`.
- `bench <none|all|op,op,...>`: wall time and peak memory of one forward `pm_shells`
  call on the lightcone. Appends to `bench.jsonl`.
- `gradbench`: the same for one forward or reverse-mode call at 64^3, optionally at a
  given `chunk_particles`.
- `plot`: `docs/figures/lagrangian_operators.png` and `validation/results/lagrangian_operators.json`.
- `electrons`: the `electrons_auto_error` entry of the JSON, the Limber error of one
  electron filter per shell.
- `limber`: `docs/figures/lagrangian_operators_limber.png` and the `limber` entry of the
  JSON: box tensors and lightcone shells x matter against the references, and the growth
  exponent of every operator from its auto-spectrum.
"""

from __future__ import annotations

import json
import os
import sys
import time
from functools import partial
from pathlib import Path

import numpy as np

WORK = Path(os.environ.get("LAGOPS_WORK", "/mnt/cail/tmp/narcissus-builds/lagrangian-operators/work"))
ROOT = Path(__file__).resolve().parents[1]

# Aemulus-nu central-ish cosmology: (ombh2, omch2, w0, ns, 1e9 As, H0, mnu)
EMU_COSMO = [0.0223, 0.12, -1.0, 0.97, 2.1, 67.0, 0.06]
H = EMU_COSMO[5] / 100.0
Z_BOX = 0.5
N_BOX, L_BOX = 192, 384.0  # particles per side, Mpc/h (2 Mpc/h spacing)
SCALARS = ("1", "delta", "delta2", "s2", "nabla2delta")
TENSORS = ("s", "delta_s", "s_s", "t", "nabla2s")
OPS = SCALARS + TENSORS
# aemulus_heft spectrum index of each pair (cb field for "1")
EMU_INDEX = {
    ("1", "1"): 2, ("delta", "1"): 4, ("delta", "delta"): 5, ("delta2", "1"): 7, ("delta2", "delta"): 8,
    ("delta2", "delta2"): 9, ("s2", "1"): 11, ("s2", "delta"): 12, ("s2", "delta2"): 13, ("s2", "s2"): 14,
}


def camb_results():
    import camb

    ombh2, omch2, w0, ns, As, H0, mnu = EMU_COSMO
    pars = camb.set_params(H0=H0, ombh2=ombh2, omch2=omch2, mnu=mnu, ns=ns, As=As * 1e-9, w=w0, WantTransfer=True,
                           kmax=50.0, redshifts=sorted(set(np.linspace(0.0, 2.0, 41)) | {Z_BOX}, reverse=True),
                           halofit_version="mead2020")
    return camb.get_results(pars)


def camb_linear_cb():
    """Linear power of CDM + baryons at z = 0 (k in h/Mpc, P in (Mpc/h)^3) and Omega_m."""
    ombh2, omch2, w0, ns, As, H0, mnu = EMU_COSMO
    res = camb_results()
    pk = res.get_matter_power_interpolator(nonlinear=False, var1="delta_nonu", var2="delta_nonu", hubble_units=True, k_hunit=True)
    k = np.geomspace(1e-4, 40.0, 2000)
    return k, pk.P(0.0, k), pk.P(Z_BOX, k), (ombh2 + omch2) / H**2 + mnu / 93.14 / H**2


# ----------------------------------------------------------------------------- box


def _power(fields: dict, box: float, n_mesh: int, k_edges: np.ndarray):
    """Auto- and cross-spectra of real mesh fields, CIC window deconvolved.

    A field given as a pair `(g1, g2)` is the spin-2 projection on the x-y plane (line of
    sight z) of a tensor, `(O_yy - O_xx, -2 O_xy)` as `nbody` paints it; it enters as its
    E mode `-(cos 2phi g1 + sin 2phi g2)`, which for `<O_ab delta> = (khat_a khat_b - delta_ab/3) X`
    has `<E delta> = (1 - mu^2) X`. Spin-2 fields are crossed only with the scalars.
    Also returns the bin mean of `1 - mu^2`.
    """
    import jax.numpy as jnp

    kf = 2 * np.pi / box
    k1 = np.fft.fftfreq(n_mesh, 1.0 / n_mesh) * kf
    kz = np.fft.rfftfreq(n_mesh, 1.0 / n_mesh) * kf
    kx, ky, kzz = k1[:, None, None], k1[None, :, None], kz[None, None, :]
    kk = np.sqrt(kx**2 + ky**2 + kzz**2)
    kperp2 = kx**2 + ky**2
    w = 1.0
    for kc in (kx, ky, kzz):
        w = w * np.sinc(kc * box / n_mesh / (2 * np.pi)) ** 2
    mult = np.full(kz.size, 2.0)
    mult[0] = 1.0
    if n_mesh % 2 == 0:
        mult[-1] = 1.0
    mult = np.broadcast_to(mult[None, None, :], kk.shape)
    idx = np.digitize(kk.ravel(), k_edges) - 1
    good = (idx >= 0) & (idx < len(k_edges) - 1)
    nb = len(k_edges) - 1

    def binned(x):
        return np.bincount(idx[good], weights=(mult * x).ravel()[good], minlength=nb) / counts

    counts = np.bincount(idx[good], weights=mult.ravel()[good], minlength=nb)
    kmean = binned(kk)
    transverse = binned(np.broadcast_to(kperp2 / np.where(kk > 0, kk, 1.0) ** 2, kk.shape))
    safe = np.where(kperp2 > 0, kperp2, 1.0)
    cos2, sin2 = np.where(kperp2 > 0, (kx**2 - ky**2) / safe, 0.0), np.where(kperp2 > 0, 2 * kx * ky / safe, 0.0)

    w32 = w.astype(np.float32)

    def fft(f):
        return np.asarray(jnp.fft.rfftn(jnp.asarray(f, dtype=jnp.float32))) / w32

    cos2, sin2 = cos2.astype(np.float32), sin2.astype(np.float32)
    fk = {name: (-(cos2 * fft(f[0]) + sin2 * fft(f[1])) if isinstance(f, tuple) else fft(f)) for name, f in fields.items()}
    spin = {name for name, f in fields.items() if isinstance(f, tuple)}
    vol = box**3 / n_mesh**6
    out = {}
    names = list(fields)
    for i, a in enumerate(names):
        for b in names[i:]:
            if a in spin and b in spin and a != b:
                continue
            out[(b, a)] = binned((fk[a] * np.conj(fk[b])).real * vol)
    return kmean, out, counts, transverse


def cmd_box():
    import jax

    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp

    from narcissus.cosmology import theory
    from narcissus.fields import nbody

    k_h, p0_h, pz_h, om = camb_linear_cb()
    cosmo = theory.Cosmology(omega_m=om, omega_b=EMU_COSMO[0] / H**2, h=H, n_s=EMU_COSMO[3], sigma_8=0.8, A_s=None, m_nu=0.0)
    box = L_BOX / H
    n = N_BOX
    # Fixed-amplitude white noise: every Fourier mode has unit modulus and a random phase.
    lat = jax.random.normal(jax.random.key(42), (n,) * 3, dtype=jnp.float32)
    lk = jnp.fft.rfftn(lat)
    lat = jnp.fft.irfftn(lk / jnp.maximum(jnp.abs(lk), 1e-30) * n**1.5, s=lat.shape).astype(jnp.float32)
    bg = nbody.background(cosmo)
    a = 1.0 / (1.0 + Z_BOX)
    d1 = float(bg.at(bg.d1, jnp.asarray(a)))
    k_edges = np.arange(0.5, n // 2, 1.0) * 2 * np.pi / box
    # Paired fixed: the two runs have opposite phases, so their mean cancels the
    # realisation scatter of the odd (bispectrum) terms that fixed amplitudes leave.
    # The PM run and the painting do not fit in 4 GB together: each `box` call runs one
    # missing PM and saves its particles, and the call that finds both paints them.
    signs = (1.0, -1.0)
    for sign in signs:
        saved = WORK / f"box_particles_{sign:+.0f}.npy"
        if not saved.exists():
            delta = nbody.linear_field(sign * lat, box, jnp.asarray(k_h * H), jnp.asarray(p0_h / H**3))
            t0 = time.time()
            x, _ = nbody.pm_particles(cosmo, delta, box_size=box, a_final=a, a_init=0.05, n_steps=20, mesh_factor=2)
            WORK.mkdir(parents=True, exist_ok=True)
            np.save(saved, np.asarray(jnp.mod(x, box)))
            print(f"PM {time.time() - t0:.1f} s, D1(z={Z_BOX}) = {d1:.4f}; wrote {saved}, run box again", flush=True)
            return
    @partial(jax.jit, static_argnums=0)
    def paint(name, x, delta):
        """The painter's own weights (`nbody._operator_channels`) of one operator on the mesh:
        every particle at the box redshift, tensors projected with the line of sight along z."""
        lag = nbody.lagrangian_fields(delta, box, (name,)).reshape(n**3, -1)
        r = jnp.broadcast_to(jnp.asarray([0.0, 0.0, 1.0], dtype=x.dtype), (n**3, 3))
        w = nbody._operator_channels((name,), lambda p: p)(lag, bg, r, jnp.full(n**3, a, dtype=x.dtype))
        return jnp.stack([nbody._cic_paint(x, w[:, j], n, box / n).reshape((n,) * 3) for j in range(w.shape[1])])

    runs = []
    for sign in signs:
        delta = nbody.linear_field(sign * lat, box, jnp.asarray(k_h * H), jnp.asarray(p0_h / H**3))
        x = jnp.asarray(np.load(WORK / f"box_particles_{sign:+.0f}.npy"))
        fields = {}
        for name in OPS:
            m = np.asarray(paint(name, x, delta), dtype=np.float32)
            fields[name] = (m[0], m[1]) if name in TENSORS else m[0] - (1.0 if name == "1" else 0.0)
        del x
        kmean, spec, counts, transverse = _power(fields, box, n, k_edges)
        runs.append(spec)
    WORK.mkdir(parents=True, exist_ok=True)
    np.savez(WORK / "box.npz", k=kmean / H, counts=counts, transverse=transverse, k_lin=k_h, plin_z=pz_h, d1=d1,
             **{f"{a_}__{b_}": 0.5 * (runs[0][(a_, b_)] + runs[1][(a_, b_)]) * H**3 for (a_, b_) in runs[0]},
             **{f"half_diff__{a_}__{b_}": 0.5 * (runs[0][(a_, b_)] - runs[1][(a_, b_)]) * H**3 for (a_, b_) in runs[0]})
    print("wrote", WORK / "box.npz")


def cmd_reference():
    from aemulus_heft.heft_emu import NNHEFTEmulator
    from scipy.interpolate import interp1d
    from velocileptors.EPT.cleft_kexpanded_resummed_fftw import RKECLEFT

    box = np.load(WORK / "box.npz")
    k = box["k"]
    emu = NNHEFTEmulator()
    if sys.argv[2:] == ["lightcone"]:
        return reference_lightcone(emu)
    k_nn, spec = emu.predict(np.atleast_2d(EMU_COSMO + [Z_BOX]))
    spec = np.squeeze(spec)
    emu_k = np.geomspace(max(k_nn.min(), k.min()), min(k_nn.max(), 1.0), 200)
    emu_spec = interp1d(k_nn, spec, kind="cubic", axis=-1)(emu_k)
    # one-loop LPT basis spectra, as aemulus_heft.utils._cleft_pk
    kt, pt = box["k_lin"], box["plin_z"]
    sel = (kt > 1e-3) & (kt < 10.0)
    cleft = RKECLEFT(kt[sel], pt[sel])
    cleft.make_ptable(D=1, kmin=1e-3, kmax=1.0, nk=300)
    tab = cleft.pktable.T.copy()
    tab[2] /= 2
    tab[6] /= 0.25
    tab[7] /= 2
    tab[8] /= 2
    np.savez(WORK / "reference.npz", emu_k=emu_k, emu=emu_spec, lpt_k=tab[0], lpt=tab[1:11])
    print("wrote", WORK / "reference.npz")
    if (WORK / "lightcone.npz").exists():
        reference_lightcone(emu)


def reference_lightcone(emu):
    """Basis spectra at the redshifts `Z_NODES` for the Limber prediction of the lightcone shells.

    Aemulus-nu for the scalars crossed with the matter, and `spinosaurus` (one-loop LPT
    for shapes, Chen & Kokron 2023) for the tensors crossed with the matter: its
    density-shape table, `<O_ab delta> = (3/2)(khat_a khat_b - delta_ab/3) P_gI`, columns
    (1, s), (1, delta s), (1, s s) and (1, TF L2), plus the counterterm column.
    """
    from scipy.interpolate import interp1d
    from spinosaurus.density_shape_correlators_fftw import DensityShapeCorrelators

    lc = np.load(WORK / "lightcone.npz")
    k_lin = lc["k_lin"]
    kk = np.geomspace(0.005, 1.0, 120)
    emu_out, gd_out = [], []
    for z, plin in zip(Z_NODES, lc["plin_nodes"]):
        k_nn, spec = emu.predict(np.atleast_2d(EMU_COSMO + [float(z)]))
        emu_out.append(interp1d(np.log(k_nn), np.squeeze(spec), axis=-1, bounds_error=False, fill_value="extrapolate")(np.log(kk)))
        sel = (k_lin > 1e-4) & (k_lin < 20.0)
        t0 = time.time()
        dsc = DensityShapeCorrelators(k_lin[sel], plin[sel], kIR=0.2, one_loop=True, N=2000, jn=15)
        tab = dsc.make_gdtable(kmin=kk[0], kmax=kk[-1], nk=kk.size)
        gd_out.append(tab[:, 1:].T)
        print(f"z = {z:.2f}: spinosaurus {time.time() - t0:.0f} s", flush=True)
    np.savez(WORK / "reference_lightcone.npz", k=kk, z=Z_NODES, emu=np.array(emu_out), gd=np.array(gd_out))
    print("wrote", WORK / "reference_lightcone.npz")


# ----------------------------------------------------------------------------- lightcone

NSIDE, LMAX = 256, 511
N_LC, L_LC = 128, 600.0  # particles per side, Mpc/h (4.7 Mpc/h spacing, to fit 4 GB)
CHI_EDGES_H = np.arange(0, 1300.1, 100.0)  # Mpc/h; 13 shells to z ~ 0.47
Z_NODES = np.linspace(0.0, 0.5, 11)  # redshifts of the lightcone reference spectra
if os.environ.get("LAGOPS_QUICK"):  # a smoke run of the whole pipeline
    NSIDE, LMAX, N_LC = 32, 63, 32


def _lightcone_setup():
    import jax

    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp

    from narcissus.cosmology import theory
    from narcissus.fields import nbody

    k_h, p0_h, _, om = camb_linear_cb()
    cosmo = theory.Cosmology(omega_m=om, omega_b=EMU_COSMO[0] / H**2, h=H, n_s=EMU_COSMO[3], sigma_8=0.8, A_s=None, m_nu=0.0)
    k, pk = jnp.asarray(k_h * H), jnp.asarray(p0_h / H**3)
    lat = jax.random.normal(jax.random.key(7), (N_LC,) * 3, dtype=jnp.float32)
    delta = nbody.linear_field(lat, L_LC / H, k, pk)
    kw = dict(box_size=L_LC / H, chi_edges=CHI_EDGES_H / H, nside=NSIDE, n_steps_init=4, n_blocks=8, chunk_particles=2**19)
    return cosmo, delta, kw, (k_h, p0_h)


def cmd_lightcone():
    import jax
    import jax.numpy as jnp

    from narcissus.cosmology import spectra, theory
    from narcissus.fields import alignments, lensing, nbody, sht

    cosmo, delta, kw, (k_h, p0_h) = _lightcone_setup()
    t0 = time.time()
    basis = nbody.pm_shells(cosmo, delta, operators=OPS, **kw)
    basis = {k_: np.asarray(v) for k_, v in basis.items()}
    print(f"lightcone painted in {time.time() - t0:.0f} s", flush=True)
    S = basis["1"].shape[0]
    alm = {}
    for name in nbody.SCALAR_OPERATORS:
        f = basis[name] - (1.0 if name == "1" else 0.0)
        alm[name] = np.stack([np.asarray(sht.map2alm(jnp.asarray(m), LMAX, nthreads=2)) for m in f])
    for name in nbody.SPIN2_OPERATORS:
        alm[name] = np.stack([np.asarray(sht.map2alm(jnp.asarray(m), LMAX, spin=2, nthreads=2)) for m in basis[name]])
    cl = {}
    names = list(alm)
    for i, a in enumerate(names):
        for b in names[i:]:
            x, y = alm[a], alm[b]
            if x.ndim == 2 and y.ndim == 2:
                cl[f"{a}__{b}"] = np.stack([np.asarray(sht.alm2cl(x[s], y[s])) for s in range(S)])
            else:
                xe = x if x.ndim == 2 else x[:, 0]
                ye = y if y.ndim == 2 else y[:, 0]
                cl[f"{a}__{b}__E"] = np.stack([np.asarray(sht.alm2cl(xe[s], ye[s])) for s in range(S)])
                if x.ndim == 3 and y.ndim == 3:
                    cl[f"{a}__{b}__B"] = np.stack([np.asarray(sht.alm2cl(x[s, 1], y[s, 1])) for s in range(S)])
    # NLA from the painted matter shells, through the existing Kaiser-Squires construction
    windows = nbody.shell_windows(cosmo, kw["chi_edges"])
    zeff = np.array([w.zeff for w in windows])
    nla_alm = np.stack([np.asarray(alignments.intrinsic_shear_alm(jnp.asarray(alm["1"][s : s + 1]), jnp.ones(1), lmax=LMAX)[0])
                        for s in range(S)])
    cl["nla__s__E"] = np.stack([np.asarray(sht.alm2cl(nla_alm[s, 0], alm["s"][s, 0])) for s in range(S)])
    cl["nla__nla__E"] = np.stack([np.asarray(sht.alm2cl(nla_alm[s, 0], nla_alm[s, 0])) for s in range(S)])
    # the same with the painted linear operator, whose tidal field differs only by the shell's line-of-sight modes
    nla_l = np.stack([np.asarray(alignments.intrinsic_shear_alm(jnp.asarray(alm["delta"][s : s + 1]), jnp.ones(1), lmax=LMAX)[0])
                      for s in range(S)])
    cl["nlaL__s__E"] = np.stack([np.asarray(sht.alm2cl(nla_l[s, 0], alm["s"][s, 0])) for s in range(S)])
    cl["nlaL__nlaL__E"] = np.stack([np.asarray(sht.alm2cl(nla_l[s, 0], nla_l[s, 0])) for s in range(S)])
    # theory: linear and nonlinear shell spectra
    k_tab = jnp.asarray(k_h * H)
    p_tab = jnp.asarray(p0_h / H**3)

    def pk_lin_fn(c, k, z):
        d = theory.linear_growth(c, jnp.atleast_1d(z))
        p = jnp.exp(jnp.interp(jnp.log(k), jnp.log(k_tab), jnp.log(p_tab)))
        return p * jnp.reshape(d, (-1,) + (1,) * (jnp.ndim(k) - 1)) ** 2

    ell = np.arange(2, LMAX + 1)
    tracers = [spectra.NumberCounts(z=jnp.asarray(w.za), nz=jnp.asarray(w.wa)[None], bias=1.0) for w in windows]
    cl_lin = np.asarray(spectra.angular_cls(cosmo, tracers, ell, pk_lin_fn, pk_lin_fn=pk_lin_fn))
    # one-loop Eulerian bias for a Lagrangian (b1, b2, bs) = (1, 0.5, -0.3) sample
    b1l, b2l, bsl = 1.0, 0.5, -0.3
    dg = basis["1"] - 1 + b1l * basis["delta"] + 0.5 * b2l * basis["delta2"] + bsl * basis["s2"]
    alm_g = np.stack([np.asarray(sht.map2alm(jnp.asarray(m), LMAX, nthreads=2)) for m in dg])
    cl["g__g"] = np.stack([np.asarray(sht.alm2cl(alm_g[s])) for s in range(S)])
    cl["g__1"] = np.stack([np.asarray(sht.alm2cl(alm_g[s], alm["1"][s])) for s in range(S)])
    nl = camb_results().get_matter_power_interpolator(nonlinear=True, var1="delta_nonu", var2="delta_nonu",
                                                       hubble_units=False, k_hunit=False)
    z_tab = np.linspace(0.0, 2.0, 81)
    k_nl = np.geomspace(1e-4, 30.0, 600)
    lnp_nl = jnp.asarray(np.log(nl.P(z_tab, k_nl)))

    def pk_nl(c, k, z):
        """CAMB HMcode-2020 P_cb(k, z), bilinear in (z, ln k) of ln P."""
        z = jnp.atleast_1d(z)
        k = jnp.broadcast_to(k, (z.shape[0],) + jnp.shape(k)[-1:])
        t = jnp.clip(z / (z_tab[1] - z_tab[0]), 0, len(z_tab) - 1.001)
        i = jnp.floor(t).astype(int)
        rows = (1.0 - (t - i))[:, None] * lnp_nl[i] + (t - i)[:, None] * lnp_nl[i + 1]
        return jnp.exp(jax.vmap(lambda kk, r: jnp.interp(jnp.log(kk), jnp.log(jnp.asarray(k_nl)), r))(k, rows))

    tr_g = [spectra.NumberCounts(z=jnp.asarray(w.za), nz=jnp.asarray(w.wa)[None], bias=1.0 + b1l, b2=b2l + 8 / 21 * b1l,
                                 bs=2 * bsl - 4 / 7 * b1l) for w in windows]
    tr_m = [spectra.NumberCounts(z=jnp.asarray(w.za), nz=jnp.asarray(w.wa)[None], bias=1.0) for w in windows]
    cl_gg = np.asarray(spectra.angular_cls(cosmo, tr_g, ell, pk_nl, pk_lin_fn=pk_lin_fn))
    cl_gm = np.asarray(spectra.angular_cls(cosmo, tr_g + tr_m, ell, pk_nl, pk_lin_fn=pk_lin_fn))
    cl_mm = np.asarray(spectra.angular_cls(cosmo, tr_m, ell, pk_nl, pk_lin_fn=pk_lin_fn))
    # skewness of the E-mode maps of the quadratic alignment terms, against Gaussian draws
    import healpy as hp

    skew = {}
    rng_seed = 3
    lmax_s, nside_s = NSIDE - 1, NSIDE // 2
    for name in nbody.SPIN2_OPERATORS:
        vals, gauss = [], []
        for s in range(S):
            e = _truncate(alm[name][s, 0], LMAX, lmax_s)
            vals.append(_skew(np.asarray(sht.alm2map(jnp.asarray(e), nside_s, lmax=lmax_s, nthreads=2))))
            np.random.seed(rng_seed + s)
            gauss.append(_skew(hp.synfast(np.asarray(sht.alm2cl(jnp.asarray(e))), nside_s, lmax=lmax_s)))
        skew[name] = np.array(vals)
        skew[name + "__gaussian"] = np.array(gauss)
    # TATT of `alignments` on the same matter shells, with only the quadratic term switched on:
    # its quadratic part is the shell-density-correlated piece plus a Gaussian draw
    k_pt = np.logspace(-4.0, 2.0, 120)
    basis_pk = alignments.tatt_basis_pk(k_pt, pk_lin_fn(cosmo, jnp.asarray(k_pt), 0.0))
    basis_cls = alignments.tatt_shell_spectra(cosmo, windows, LMAX, k_pt, basis_pk)
    cls_mm = np.stack([np.stack([np.asarray(sht.alm2cl(alm["1"][i], alm["1"][j])) for j in range(S)]) for i in range(S)])
    zero, one = jnp.zeros(S), jnp.ones(S)
    for name, (c1d, c2) in {"delta_s": (one, zero), "s_s": (zero, one)}.items():
        tatt_lat = jax.random.normal(jax.random.key(11), (2, S, (LMAX + 1) ** 2))
        t_alm = np.asarray(alignments.tatt_intrinsic_shear_alm(jnp.asarray(alm["1"]), jnp.asarray(cls_mm), basis_cls, zero, c1d, c2,
                                                               tatt_lat))
        skew[name + "__tatt"] = np.array([_skew(np.asarray(sht.alm2map(jnp.asarray(_truncate(t_alm[s, 0], LMAX, lmax_s)), nside_s,
                                                                         lmax=lmax_s, nthreads=2))) for s in range(S)])
        # residual after removing the part linear in the shell's own matter density, a(l) delta_m
        for tag, field in ((name, alm[name][:, 0]), (name + "__tatt", t_alm[:, 0])):
            res = []
            for s in range(S):
                m = alm["1"][s]
                ratio = np.asarray(sht.alm2cl(jnp.asarray(field[s]), jnp.asarray(m))) / np.maximum(np.asarray(sht.alm2cl(jnp.asarray(m))), 1e-300)
                r = np.asarray(field[s]) - np.asarray(sht.almxfl(jnp.asarray(m), jnp.asarray(ratio)))
                res.append(_skew(np.asarray(sht.alm2map(jnp.asarray(_truncate(r, LMAX, lmax_s)), nside_s, lmax=lmax_s, nthreads=2))))
            skew[tag + "__resid"] = np.array(res)
        cl[f"tatt_{name}__E"] = np.stack([np.asarray(sht.alm2cl(t_alm[s, 0])) for s in range(S)])
    skew["matter"] = np.array([_skew(np.asarray(sht.alm2map(jnp.asarray(_truncate(alm["1"][s], LMAX, lmax_s)), nside_s,
                                                              lmax=lmax_s, nthreads=2))) for s in range(S)])
    lin = camb_results().get_matter_power_interpolator(nonlinear=False, var1="delta_nonu", var2="delta_nonu",
                                                        hubble_units=True, k_hunit=True)
    np.savez(WORK / "lightcone.npz", ell=ell, zeff=zeff, k_lin=k_h, plin_nodes=lin.P(Z_NODES, k_h), cl_lin=np.stack([cl_lin[s, s] for s in range(S)]),
             cl_gg=np.stack([cl_gg[s, s] for s in range(S)]), cl_gm=np.stack([cl_gm[s, S + s] for s in range(S)]),
             cl_mm=np.stack([cl_mm[s, s] for s in range(S)]),
             **cl, **{f"skew__{k_}": v for k_, v in skew.items()})
    print("wrote", WORK / "lightcone.npz")


def _truncate(alm, lmax, lmax_new):
    from narcissus.fields import sht

    ell, m = sht.alm_ell_m(lmax)
    keep = (ell <= lmax_new)
    return np.asarray(alm)[keep]


def _skew(m):
    m = m - m.mean()
    return float(np.mean(m**3) / np.mean(m**2) ** 1.5)


# ----------------------------------------------------------------------------- bench


def cmd_bench():
    import resource

    import jax

    cosmo, delta, kw, _ = _lightcone_setup()
    from narcissus.fields import nbody

    ops = None if sys.argv[2] == "none" else OPS if sys.argv[2] == "all" else tuple(sys.argv[2].split(","))
    f = jax.jit(lambda d: nbody.pm_shells(cosmo, d, operators=ops, **kw))
    t0 = time.time()
    jax.block_until_ready(f(delta))
    t1 = time.time()
    jax.block_until_ready(f(delta))
    rec = dict(operators=sys.argv[2], n=N_LC, nside=NSIDE, shells=len(CHI_EDGES_H) - 1, compile_and_run_s=t1 - t0,
               run_s=time.time() - t1, peak_rss_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2)
    print(json.dumps(rec))
    with open(WORK / "bench.jsonl", "a") as fh:
        fh.write(json.dumps(rec) + "\n")


def cmd_gradbench():
    """Peak memory and time of one `pm_shells` call, forward or reverse mode, at 64^3.

    `gradbench <none|all|op,op,...> <forward|grad> [chunk_particles]`; one process per
    measurement, since the peak resident memory only grows. Appends to `gradbench.jsonl`.
    """
    import resource

    import jax
    import jax.numpy as jnp

    from narcissus.fields import nbody

    cosmo, _, _, (k_h, p0_h) = _lightcone_setup()
    n, box = 64, 300.0 / H
    delta = nbody.linear_field(jax.random.normal(jax.random.key(1), (n,) * 3, dtype=jnp.float32), box,
                               jnp.asarray(k_h * H), jnp.asarray(p0_h / H**3))
    ops = None if sys.argv[2] == "none" else OPS if sys.argv[2] == "all" else tuple(sys.argv[2].split(","))
    chunk = int(sys.argv[4]) if len(sys.argv) > 4 else 2**23
    kw = dict(box_size=box, chi_edges=np.arange(0.0, 600.1, 100.0) / H, nside=128, n_steps_init=4, n_blocks=8,
              chunk_particles=chunk)

    def loss(d):
        return sum(jnp.sum(v**2) for v in jax.tree_util.tree_leaves(nbody.pm_shells(cosmo, d, operators=ops, **kw)))

    f = jax.jit(jax.grad(loss) if sys.argv[3] == "grad" else loss)
    jax.block_until_ready(f(delta))
    t0 = time.time()
    jax.block_until_ready(f(delta))
    rec = dict(operators=sys.argv[2], mode=sys.argv[3], n=n, nside=128, shells=6, chunk_particles=chunk, run_s=time.time() - t0,
               peak_rss_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2)
    print(json.dumps(rec))
    with open(WORK / "gradbench.jsonl", "a") as fh:
        fh.write(json.dumps(rec) + "\n")


# ----------------------------------------------------------------------------- plot

LPT_INDEX = {pair: i for i, pair in enumerate(EMU_INDEX)}
AUTO = {"1": ("1", "1"), "delta": ("delta", "delta"), "delta2": ("delta2", "delta2"), "s2": ("s2", "s2")}
LABEL = {"1": "1", "delta": r"\delta", "delta2": r"\delta^2", "s2": r"s^2"}


def _transverse_fraction(ell, chi1, chi2, k, p):
    """<k_perp^2/k^2> over the modes of a top-hat shell [chi1, chi2] (Mpc/h) at multipole ell, weighted by P(k)."""
    kpar = np.linspace(0.0, 40.0 / (chi2 - chi1) * 2 * np.pi, 4000)[None, :]
    kperp = ((ell + 0.5) / (0.5 * (chi1 + chi2)))[:, None]
    kk = np.sqrt(kperp**2 + kpar**2)
    w = np.sinc(kpar * (chi2 - chi1) / (2 * np.pi)) ** 2 * np.exp(np.interp(np.log(kk), np.log(k), np.log(p)))
    return np.sum(w * kperp**2 / kk**2, axis=1) / np.sum(w, axis=1)


def _binned(ell, cl, edges):
    i = np.digitize(ell, edges) - 1
    w = 2 * ell + 1
    return np.array([np.sum((w * cl)[i == b]) / np.sum(w[i == b]) for b in range(len(edges) - 1)])


def cmd_plot():
    import matplotlib.pyplot as plt

    plt.style.use(str(ROOT / "docs" / "assets" / "narcissus.mplstyle"))
    box, ref, lc = np.load(WORK / "box.npz"), np.load(WORK / "reference.npz"), np.load(WORK / "lightcone.npz")
    k = box["k"]
    emu = {pair: np.interp(k, ref["emu_k"], ref["emu"][j]) for pair, j in EMU_INDEX.items()}
    lpt = {pair: np.interp(k, ref["lpt_k"], ref["lpt"][LPT_INDEX[pair]]) for pair in EMU_INDEX}

    def measured(a, b):
        return box[f"{a}__{b}"] if f"{a}__{b}" in box else box[f"{b}__{a}"]

    def scatter(a, b):
        return np.abs(box[f"half_diff__{a}__{b}"] if f"half_diff__{a}__{b}" in box else box[f"half_diff__{b}__{a}"])

    summary = {"box": {}, "lightcone": {}}
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))
    sel = (k > 0.015) & (k < 1.0)
    # (a) basis spectra
    ax = axes[0, 0]
    for pair in [("1", "1"), ("delta", "1"), ("delta2", "1"), ("s2", "1"), ("delta2", "delta2"), ("s2", "s2")]:
        line, = ax.loglog(k[sel], np.abs(measured(*pair))[sel], label=rf"${LABEL[pair[0]]}\times {LABEL[pair[1]]}$")
        ax.loglog(k[sel], np.abs(emu[pair])[sel], "--", color=line.get_color(), lw=1)
        ax.loglog(k[sel], np.abs(lpt[pair])[sel], ":", color=line.get_color(), lw=1)
    ax.set(xlabel=r"$k\,[h\,{\rm Mpc}^{-1}]$", ylabel=r"$|P_{ij}|\,[(h^{-1}{\rm Mpc})^3]$",
           title=f"(a) box at z = {Z_BOX}: PM, Aemulus-nu (--), LPT (:)")
    ax.legend(fontsize=7, ncol=2)
    # (b) difference against the emulator in units of the auto-spectra
    ax = axes[0, 1]
    for pair in EMU_INDEX:
        norm = np.sqrt(emu[AUTO[pair[0]]] * emu[AUTO[pair[1]]])
        d = (measured(*pair) - emu[pair]) / norm
        ax.plot(k[sel], d[sel], lw=1, label=rf"${LABEL[pair[0]]}\times {LABEL[pair[1]]}$")
        summary["box"]["_".join(pair)] = {
            f"k<{kmax}": float(np.sqrt(np.mean(d[(k > 0.02) & (k < kmax)] ** 2))) for kmax in (0.3, 0.6, 1.0)
        }
    floor = scatter("1", "1") / emu[("1", "1")]
    ax.fill_between(k[sel], -floor[sel], floor[sel], color="0.85", label="pair half-difference, matter")
    ax.axhline(0, color="k", lw=0.5)
    ax.set(xscale="log", ylim=(-0.25, 0.25), xlabel=r"$k\,[h\,{\rm Mpc}^{-1}]$",
           ylabel=r"$(P^{\rm PM}_{ij} - P^{\rm emu}_{ij}) / \sqrt{P^{\rm emu}_{ii} P^{\rm emu}_{jj}}$",
           title="(b) PM against Aemulus-nu")
    ax.legend(fontsize=6, ncol=2)
    # (c) lightcone: linear operator against linear theory
    ell = lc["ell"]
    edges = np.unique(np.geomspace(2, ell[-1], 20).astype(int))
    eb = np.sqrt(edges[1:] * edges[:-1])
    ax = axes[0, 2]
    zeff = lc["zeff"]
    shells = [3, 6, 10]
    for s in shells:
        lin = lc["cl_lin"][s]
        r1 = _binned(ell, lc["delta__delta"][s][2:] / lin, edges)
        r2 = _binned(ell, lc["1__delta"][s][2:] / lc["delta__delta"][s][2:], edges)
        line, = ax.semilogx(eb, r2, label=rf"$C^{{1\delta_L}} / C^{{\delta_L\delta_L}}$, z = {zeff[s]:.2f}")
        ax.semilogx(eb, r1, ":", color=line.get_color(), lw=1, label=r"$C^{\delta_L\delta_L} / C^{\rm lin}$")
        low = (ell >= 10) & (ell <= 60)
        summary["lightcone"][f"delta_delta_over_linear_l10-60_z{zeff[s]:.2f}"] = float(np.mean((lc["delta__delta"][s][2:] / lin)[low]))
        summary["lightcone"][f"one_delta_over_linear_l10-60_z{zeff[s]:.2f}"] = float(np.mean((lc["1__delta"][s][2:] / lin)[low]))
    ax.axhline(1, color="k", lw=0.5)
    ax.set(ylim=(0.6, 1.4), xlabel=r"$\ell$", ylabel="ratio",
           title="(c) lightcone: linear operator")
    ax.legend(fontsize=7)
    # (d) hybrid bias vs one-loop Eulerian
    ax = axes[1, 0]
    for s in shells:
        rg = _binned(ell, lc["g__g"][s][2:] / lc["cl_gg"][s], edges)
        rm = _binned(ell, lc["1__1"][s][2:] / lc["cl_mm"][s], edges)
        line, = ax.semilogx(eb, rg / rm, label=rf"$C^{{gg}}$ ratio / $C^{{mm}}$ ratio, z = {zeff[s]:.2f}")
        ax.semilogx(eb, rg, ":", color=line.get_color(), lw=1, label=r"$C^{gg}$ painted / one-loop")
        summary["lightcone"][f"gg_ratio_over_mm_ratio_l10-100_z{zeff[s]:.2f}"] = float(np.mean(
            (lc["g__g"][s][2:] / lc["cl_gg"][s] / (lc["1__1"][s][2:] / lc["cl_mm"][s]))[(ell >= 10) & (ell <= 100)]))
        low = (ell >= 10) & (ell <= 100)
        summary["lightcone"][f"gg_over_oneloop_l10-100_z{zeff[s]:.2f}"] = float(np.mean((lc["g__g"][s][2:] / lc["cl_gg"][s])[low]))
        summary["lightcone"][f"mm_over_hmcode_l10-100_z{zeff[s]:.2f}"] = float(np.mean((lc["1__1"][s][2:] / lc["cl_mm"][s])[low]))
    ax.axhline(1, color="k", lw=0.5)
    ax.set(ylim=(0.6, 1.4), xlabel=r"$\ell$", ylabel="painted / theory",
           title=r"(d) hybrid bias $(1, 0.5, -0.3)$ vs one-loop")
    ax.legend(fontsize=7)
    # (e) Lagrangian tidal term: amplitude against the tidal field of its own shell, correlation with NLA of the matter
    ax = axes[1, 1]
    k_lin, p_lin, _, _ = camb_linear_cb()
    low = (ell >= 10) & (ell <= 100)
    for s in shells:
        amp = lc["nlaL__s__E"][s][2:] / lc["nlaL__nlaL__E"][s][2:]
        pred = _transverse_fraction(ell, CHI_EDGES_H[s], CHI_EDGES_H[s + 1], k_lin, p_lin)
        corr = lc["nla__s__E"][s][2:] / np.sqrt(lc["nla__nla__E"][s][2:] * lc["s__s__E"][s][2:])
        bmode = lc["s__s__B"][s][2:] / lc["s__s__E"][s][2:]
        line, = ax.semilogx(eb, _binned(ell, amp, edges), label=rf"$C^{{s\gamma[\delta_L]}}/C^{{\gamma[\delta_L]\gamma[\delta_L]}}$, z = {zeff[s]:.2f}")
        ax.semilogx(eb, _binned(ell, pred, edges), "-.", color=line.get_color(), lw=1, label=r"expected $\langle k_\perp^2/k^2\rangle$")
        ax.semilogx(eb, _binned(ell, corr, edges), "--", color=line.get_color(), label="correlation with NLA of matter")
        ax.semilogx(eb, _binned(ell, bmode, edges), ":", color=line.get_color(), label=r"$B/E$ of $s$")
        for tag, v in (("nla_correlation", corr), ("B_over_E", bmode)):
            summary["lightcone"][f"s_{tag}_l10-100_z{zeff[s]:.2f}"] = float(np.mean(v[low]))
    # the amplitude where the advected operators are still linear: l = 10-40, every shell above z = 0.1
    summary["lightcone"]["s_amplitude_over_expected_l10-40"] = {
        f"z{zeff[s]:.2f}": float(np.mean((lc["nlaL__s__E"][s][2:] / lc["nlaL__nlaL__E"][s][2:]
                                          / _transverse_fraction(ell, CHI_EDGES_H[s], CHI_EDGES_H[s + 1], k_lin, p_lin))[(ell >= 10) & (ell <= 40)]))
        for s in range(len(zeff)) if zeff[s] > 0.1}
    ax.axhline(1, color="k", lw=0.5)
    ax.set(ylim=(-0.05, 1.3), xlabel=r"$\ell$", title="(e) tidal term $s$ (E modes)")
    ax.legend(fontsize=6, ncol=2)
    # (f) skewness of the E maps of the quadratic terms
    ax = axes[1, 2]
    for name, marker in (("delta_s", "o"), ("s_s", "s")):
        line, = ax.plot(zeff, lc[f"skew__{name}__resid"], marker, label=f"painted {name}, part uncorrelated with matter")
        ax.plot(zeff, lc[f"skew__{name}__tatt__resid"], marker, mfc="none", color=line.get_color(), label=f"TATT {name}, same")
        summary["lightcone"][f"skewness_{name}_resid"] = lc[f"skew__{name}__resid"].tolist()
        summary["lightcone"][f"skewness_{name}_tatt_resid"] = lc[f"skew__{name}__tatt__resid"].tolist()
        summary["lightcone"][f"skewness_{name}"] = lc[f"skew__{name}"].tolist()
        summary["lightcone"][f"skewness_{name}_tatt"] = lc[f"skew__{name}__tatt"].tolist()
    ax.axhline(0, color="k", lw=0.5)
    ax.set(xlabel="shell redshift", ylabel="skewness of the E-mode map",
           title=f"(f) E-map skewness, nside {NSIDE // 2}")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(ROOT / "docs" / "figures" / "lagrangian_operators.png", dpi=130)
    summary["zeff"] = zeff.tolist()
    for name in ("bench", "gradbench"):
        if (WORK / f"{name}.jsonl").exists():
            summary[name] = [json.loads(line) for line in (WORK / f"{name}.jsonl").read_text().splitlines()]
    out = ROOT / "validation" / "results" / "lagrangian_operators.json"
    full = json.loads(out.read_text()) if out.exists() else {}
    out.write_text(json.dumps(full | summary, indent=1))
    print(json.dumps(summary, indent=1))


# Basis x matter against Limber projections of the reference spectra. Each entry: painted key
# in lightcone.npz, reference ("emu", index) or ("gd", column), factor, whether to multiply by
# k^2 (Mpc^-2). spinosaurus' P_gI is (2/3) of X in <O_ab delta> = (khat_a khat_b - delta_ab/3) X;
# the E mode of the painted tensor is -X in the HEALPix convention of `lensing`
# (E = -sqrt((l+2)(l-1)/(l(l+1))) kappa); t = (4/3) TF L2 (Chen & Kokron 2023).
LIMBER = {
    "1": ("1__1", ("emu", 2), 1.0, False),
    "delta": ("1__delta", ("emu", 4), 1.0, False),
    "delta2": ("1__delta2", ("emu", 7), 1.0, False),
    "s2": ("1__s2", ("emu", 11), 1.0, False),
    "nabla2delta": ("1__nabla2delta", ("emu", 4), -1.0, True),
    "s": ("1__s__E", ("gd", 0), -1.5, False),
    "delta_s": ("1__delta_s__E", ("gd", 1), -1.5, False),
    "s_s": ("1__s_s__E", ("gd", 2), -1.5, False),
    "t": ("1__t__E", ("gd", 3), -1.5 * 4.0 / 3.0, False),
    "nabla2s": ("1__nabla2s__E", ("gd", 0), 1.5, True),
}
LINEAR = ("delta", "nabla2delta", "s", "nabla2s")
K_BAND = (0.03, 0.25)  # h/Mpc: above the box's fundamental modes, below the lattice and PM resolution
K_WHITE = (0.03, 0.12)  # h/Mpc: band of the growth exponents, linear for every operator
AUTOS = {"1": "1__1", "delta": "delta__delta", "delta2": "delta2__delta2", "s2": "s2__s2", "nabla2delta": "nabla2delta__nabla2delta",
         "s": "s__s__E", "delta_s": "delta_s__delta_s__E", "s_s": "s_s__s_s__E", "t": "t__t__E", "nabla2s": "nabla2s__nabla2s__E"}


def _limber(ell, spec, kk, z_nodes, chi1, chi2, z_of_chi):
    """Limber C_ell of a top-hat shell [chi1, chi2] (Mpc/h) from spectra `spec[z_node, k]` in (Mpc/h)^3."""
    chi = np.linspace(max(chi1, 1.0), chi2, 200)
    z = z_of_chi(chi)
    w = chi**2 / np.trapezoid(chi**2, chi)
    out = np.zeros((chi.size, ell.size))
    for i, (c, zz) in enumerate(zip(chi, z)):
        j = min(np.searchsorted(z_nodes, zz) - 1, len(z_nodes) - 2)
        t = (zz - z_nodes[j]) / (z_nodes[j + 1] - z_nodes[j])
        x = (1 - t) * spec[j] + t * spec[j + 1]
        out[i] = w[i] ** 2 / c**2 * np.interp(np.log((ell + 0.5) / c), np.log(kk), x, left=np.nan, right=np.nan)
    return np.trapezoid(out, chi, axis=0)


def cmd_limber():
    """Lightcone basis x matter against Limber projections of Aemulus-nu and spinosaurus, growth
    exponents from the auto-spectra, and the box tensor operators x matter against spinosaurus."""
    import matplotlib.pyplot as plt

    plt.style.use(str(ROOT / "docs" / "assets" / "narcissus.mplstyle"))
    lc, ref, box = np.load(WORK / "lightcone.npz"), np.load(WORK / "reference_lightcone.npz"), np.load(WORK / "box.npz")
    ell, zeff, kk = lc["ell"], lc["zeff"], ref["k"]
    res = camb_results()
    z_of_chi = lambda chi: res.redshift_at_comoving_radial_distance(chi / H)  # noqa: E731
    k_lin, p_lin, _, _ = camb_linear_cb()
    growth = np.sqrt(lc["plin_nodes"][:, 0] / lc["plin_nodes"][0, 0])
    S = len(zeff)
    shells = range(1, S)  # the first shell, 0-100 Mpc/h, holds too few modes
    chi_lo, chi_hi = CHI_EDGES_H[:-1], CHI_EDGES_H[1:]
    chi_mid = 0.5 * (chi_lo + chi_hi)

    def band_mean(cl, s, band):
        sel = ((ell + 0.5) / chi_mid[s] > band[0]) & ((ell + 0.5) / chi_mid[s] < band[1])
        return np.sum(((2 * ell + 1) * cl)[sel]) / np.sum((2 * ell + 1)[sel])

    def reference(name):
        _, (src, col), factor, k2 = LIMBER[name]
        spec = (ref["emu"][:, col] if src == "emu" else ref["gd"][:, col]) * factor
        return spec * (kk * H) ** 2 if k2 else spec

    ratio = {}
    for name, (key, *_rest) in LIMBER.items():
        r = []
        for s in shells:
            th = _limber(ell, reference(name), kk, Z_NODES, chi_lo[s], chi_hi[s], z_of_chi)
            if name in TENSORS:  # only the modes transverse to the line of sight carry E
                th = th * _transverse_fraction(ell, chi_lo[s], chi_hi[s], k_lin, p_lin)
            r.append(lc[key][s][2:] / th)
        ratio[name] = np.array(r)
    # painted/Limber, and the same divided by the matter's, which removes most of the realisation
    band = {n: np.array([band_mean(r[i], s, K_BAND) for i, s in enumerate(shells)]) for n, r in ratio.items()}
    rel = {n: v / band["1"] for n, v in band.items() if n != "1"}

    # growth exponents: in the Limber limit a 3D spectrum P(k) D^m gives a shell C_ell at
    # ell = k chi, times the shell volume, proportional to the shell mean of D^m; the matter
    # grows as D on these scales and each operator as D^order
    exponent = {}
    m_grid = np.linspace(-2.0, 10.0, 1201)
    shell_chi = [np.linspace(chi_lo[s], chi_hi[s], 50) for s in shells]
    shell_d = [np.interp(z_of_chi(c), Z_NODES, growth) for c in shell_chi]
    # Gaussian error of each band mean: sqrt(2 / number of modes)
    sigma = np.array([np.sqrt(2.0 / np.sum((2 * ell + 1)[((ell + 0.5) / chi_mid[s] > K_WHITE[0]) & ((ell + 0.5) / chi_mid[s] < K_WHITE[1])]))
                      for s in shells])
    for name, key in AUTOS.items():
        y = np.log([band_mean(lc[key][s][2:], s, K_WHITE) * (chi_hi[s] ** 3 - chi_lo[s] ** 3) / 3.0 for s in shells])
        chi2 = []
        for m in m_grid:
            r = y - np.log([np.sum(d**m * c**2) / np.sum(c**2) for d, c in zip(shell_d, shell_chi)])
            r = r - np.sum(r / sigma**2) / np.sum(1 / sigma**2)
            chi2.append(np.sum((r / sigma) ** 2))
        chi2 = np.array(chi2)
        best = int(np.argmin(chi2))
        inside = m_grid[chi2 <= chi2[best] + 1.0]
        exponent[name] = [float(m_grid[best]), float(0.5 * (inside[-1] - inside[0])), float(chi2[best]), len(shells) - 2]

    # box: tensor E modes x matter against spinosaurus at the box redshift
    kb = box["k"]
    gd_box = ref["gd"][list(Z_NODES).index(Z_BOX)]
    box_ratio = {}
    for name in TENSORS:
        _, (_, col), factor, k2 = LIMBER[name]
        x = -factor * np.interp(kb, kk, gd_box[col]) * ((kb * H) ** 2 if k2 else 1.0)  # E = +X in the box projection
        box_ratio[name] = box[f"{name}__1"] / (box["transverse"] * x)
    box_band = {n: float(np.mean(v[(kb > K_BAND[0]) & (kb < K_BAND[1])])) for n, v in box_ratio.items()}
    box_scatter = {n: float(np.mean(np.abs(box[f"half_diff__{n}__1"] / box[f"{n}__1"])[(kb > K_BAND[0]) & (kb < K_BAND[1])]))
                   for n in TENSORS}

    summary = {"k_band_h_per_mpc": K_BAND, "zeff": zeff[1:].tolist(),
               "painted_over_limber": {n: v.tolist() for n, v in band.items()},
               "painted_over_limber_over_matter": {n: v.tolist() for n, v in rel.items()},
               "growth_exponent_from_autos_best_error_chi2_dof": exponent, "growth_exponent_expected": {n: 2 * max(1, nbody_order(n)) for n in AUTOS},
               "box_tensor_x_matter_over_spinosaurus": box_band, "box_tensor_pair_half_difference": box_scatter}

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    ax = axes[0]
    # signed spectra, each scaled by its theory's largest magnitude: ratios blow up at zero crossings
    sel = (kb > 0.01) & (kb < 0.6)
    for name in TENSORS:
        th = box_ratio[name] ** -1 * box[f"{name}__1"]
        norm = np.max(np.abs(th[sel]))
        (line,) = ax.semilogx(kb[sel], box[f"{name}__1"][sel] / norm, label=name)
        ax.semilogx(kb[sel], th[sel] / norm, color=line.get_color(), ls="--", lw=1)
    for kband in K_BAND:
        ax.axvline(kband, color="0.7", lw=0.8, ls=":")
    ax.axhline(0, color="k", lw=0.5)
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax.set(ylim=(-1.6, 1.6), xlabel=r"$k\,[h\,{\rm Mpc}^{-1}]$", ylabel=r"$P_{E\delta}$ / max |theory|",
           title=f"(a) box, z = {Z_BOX}: tensor E x matter (spinosaurus --)")
    ax.legend(fontsize=7, ncol=2)
    ax = axes[1]
    for name, v in rel.items():
        ax.plot(zeff[1:], v, "o-" if name in LINEAR else "s--", ms=3, label=name)
    ax.axhline(1, color="k", lw=0.5)
    ax.set(ylim=(0.0, 2.0), xlabel="shell redshift", ylabel="(painted / Limber) / (same for matter)",
           title=f"(b) lightcone x matter, {K_BAND[0]} < k < {K_BAND[1]} h/Mpc")
    ax.legend(fontsize=6, ncol=2)
    ax = axes[2]
    names = list(AUTOS)
    ax.bar(np.arange(len(names)) - 0.2, [summary["growth_exponent_expected"][n] for n in names], 0.4, color="0.75", label="expected")
    ax.bar(np.arange(len(names)) + 0.2, [exponent[n][0] for n in names], 0.4, yerr=[exponent[n][1] for n in names], label="measured")
    ax.set_xticks(np.arange(len(names)), names, rotation=45, fontsize=7)
    ax.set(ylabel=r"$m$ in $C_\ell V_{\rm shell} \propto \langle D^m\rangle$", title="(c) growth exponents from the auto-spectra")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(ROOT / "docs" / "figures" / "lagrangian_operators_limber.png", dpi=130)
    out = ROOT / "validation" / "results" / "lagrangian_operators.json"
    full = json.loads(out.read_text()) if out.exists() else {}
    full["limber"] = summary
    out.write_text(json.dumps(full, indent=1))
    print(json.dumps(summary, indent=1))


def cmd_electrons():
    """Limber error of one Lorentzian per shell in `baryons.diffuse_electron_shells`.

    For thin shells of 100 Mpc/h, the filtered-matter auto-spectrum with the filter averaged
    over the shell volume (what the code does), or taken at the mid-shell distance, over the
    exact Limber integral with the filter inside. Writes the `electrons` entry of the JSON.
    """
    res = camb_results()
    pk = res.get_matter_power_interpolator(nonlinear=True, var1="delta_nonu", var2="delta_nonu", hubble_units=True, k_hunit=True)
    rows = []
    for cf in (0.3, 0.5, 1.0):  # Mpc/h
        for lo in (100.0, 300.0, 800.0, 1500.0):
            chi = np.linspace(lo, lo + 100.0, 400)
            z = res.redshift_at_comoving_radial_distance(chi / H)
            for ell in (100, 300, 1000, 3000):
                k = (ell + 0.5) / chi
                w = np.array([pk.P(zz, kk) for zz, kk in zip(z, k)]) * chi**2  # Limber weight of a top-hat shell
                f = 1.0 / (1.0 + cf**2 * k**2)
                exact = np.trapezoid(w * f**2, chi) / np.trapezoid(w, chi)
                f_vol = np.trapezoid(chi**2 * f, chi) / np.trapezoid(chi**2, chi)
                f_mid = 1.0 / (1.0 + cf**2 * ((ell + 0.5) / (lo + 50.0)) ** 2)
                rows.append(dict(cf_mpc_h=cf, chi_lo_mpc_h=lo, ell=ell, volume_average=f_vol**2 / exact - 1, midpoint=f_mid**2 / exact - 1))
                print(json.dumps(rows[-1]))
    out = ROOT / "validation" / "results" / "lagrangian_operators.json"
    full = json.loads(out.read_text())
    full["electrons_auto_error"] = rows
    out.write_text(json.dumps(full, indent=1))


def nbody_order(name):
    return {"1": 0, "delta": 1, "delta2": 2, "s2": 2, "nabla2delta": 1, "s": 1, "delta_s": 2, "s_s": 2, "t": 2, "nabla2s": 1}[name]


if __name__ == "__main__":
    {"box": cmd_box, "reference": cmd_reference, "lightcone": cmd_lightcone, "bench": cmd_bench, "plot": cmd_plot,
     "limber": cmd_limber, "gradbench": cmd_gradbench, "electrons": cmd_electrons}[sys.argv[1]]()
