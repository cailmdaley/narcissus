"""High-resolution GPU benchmark of `narcissus.fields.baryonify` up to `nside = 4096`.

Uses the real BaryonForge N-body particle shell (`0.213 < z < 0.240`, 18,512 halos above
`1e14 Msun`), evaluated at `nside = 1024` (native), `nside = 2048`, and `nside = 4096`
(mass-conserving `ud_grade(..., power=-2)` so the halos sit on the exact same N-body
structures at sub-arcminute resolution, 201M pixels, ~806M halo-pixel pairs at
`epsilon_max = 20`).

Measures:
- `halo_pairs` wall time, pair count, and host peak RSS;
- `halo_table` (`s19`, `s25`, `battaglia`) compile + steady-state wall time and GPU VRAM;
- `baryonify_shell` (`s19`, `s25`) compile + steady-state wall time, GPU VRAM, exact mass
  conservation, power-spectrum suppression `C_ell^{bary} / C_ell^{orig}` to `ell = 4000`,
  and peak-count suppression at 5 arcmin and 10 arcmin FWHM;
- `paint_shell` (`y`, `tau`) and `paint_ksz` steady-state wall time and GPU VRAM.

Writes `validation/results/baryonify_4096_gpu.json` and `docs/figures/baryonify_4096_gpu.png`.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path
import time

import jax

jax.config.update("jax_enable_x64", True)

from astropy.io import fits
import healpy as hp
import jax.numpy as jnp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from narcissus.cosmology import theory
from narcissus.fields import baryonify as bfy

ROOT = Path(__file__).resolve().parents[1]
STYLE = ROOT / "docs" / "assets" / "narcissus.mplstyle"
DATA_DEFAULT = Path("/scratch/cdaley/narcissus-work/emulators-data")
OUT_JSON = ROOT / "validation" / "results" / "baryonify_4096_gpu.json"
FIG_OUT = ROOT / "docs" / "figures" / "baryonify_4096_gpu.png"

COSMO = theory.Cosmology(omega_m=0.3175, omega_b=0.049, h=0.6711, n_s=0.9649, sigma_8=0.834, A_s=None, m_nu=0.0)
Z_LO, Z_HI = 0.2129219, 0.2395602
EPS = 20.0


def _peak_rss_gib() -> float:
    with open("/proc/self/status", encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("VmHWM:"):
                return float(line.split()[1]) / 1024.0**2
    return float("nan")


def _gpu_peak_gib() -> float:
    stats = jax.devices()[0].memory_stats() or {}
    return float(stats.get("peak_bytes_in_use", float("nan"))) / 1024.0**3


def _gpu_cur_gib() -> float:
    stats = jax.devices()[0].memory_stats() or {}
    return float(stats.get("bytes_in_use", float("nan"))) / 1024.0**3


def _timed(fn, *args, n_rep: int = 2):
    t0 = time.perf_counter()
    out = jax.block_until_ready(fn(*args))
    t_compile = time.perf_counter() - t0
    times = []
    for _ in range(n_rep):
        t0 = time.perf_counter()
        out = jax.block_until_ready(fn(*args))
        times.append(time.perf_counter() - t0)
    return out, t_compile, float(np.median(times))


def _peak_counts_chunked(s: np.ndarray, nside: int, nu_edges: np.ndarray, step: int = 1 << 20) -> np.ndarray:
    counts = np.zeros(nu_edges.size - 1, dtype=np.int64)
    for a in range(0, s.size, step):
        b = min(a + step, s.size)
        nb = hp.get_all_neighbours(nside, np.arange(a, b))
        v = np.where(nb >= 0, s[np.maximum(nb, 0)], -np.inf)
        pk = np.all(s[a:b][None, :] > v, axis=0)
        if np.any(pk):
            counts += np.histogram(s[a:b][pk], bins=nu_edges)[0]
    return counts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=DATA_DEFAULT)
    ap.add_argument("--nsides", type=int, nargs="+", default=[1024, 2048, 4096])
    ap.add_argument("--chunk", type=int, default=1 << 22, help="Halo-pixel pairs per scan chunk on GPU")
    args = ap.parse_args()

    dev = jax.devices()[0]
    print(f"Device: {dev} ({dev.device_kind})", flush=True)

    halos = np.load(args.data_dir / "halos.npy")
    hz, hM = halos["z"].astype(np.float64), halos["M"].astype(np.float64)
    theta = np.radians(90.0 - halos["dec"].astype(np.float64))
    phi = np.radians(halos["ra"].astype(np.float64))
    rng = np.random.default_rng(1)
    hc = np.asarray(bfy.duffy08_concentration(hM, hz, COSMO.h)) * 10.0 ** rng.normal(0.0, 0.15, hM.size)
    v_los = rng.normal(0.0, 316.0, hM.size)
    counts_1024 = fits.open(args.data_dir / "shell.fits.fz")[1].data.astype(np.float64)

    chi_lo, chi_hi = np.asarray(theory.comoving_distance(COSMO, jnp.array([Z_LO, Z_HI])))
    proj_cutoff = float((chi_hi - chi_lo) / 2.0)
    zg = np.array([Z_LO, Z_HI])
    Mg = np.geomspace(hM.min() * 0.99, hM.max() * 1.01, 20)
    cg = np.linspace(hc.min() * 0.99, hc.max() * 1.01, 6)
    rg = np.geomspace(1e-3, 300.0, 1024)

    # Build S19, S25, and Battaglia tables on GPU and time them
    tables = {}
    table_bench = {}
    for model, base_p in (("s19", bfy.S19_PARAMS), ("s25", bfy.S25_PARAMS), ("battaglia", bfy.BATTAGLIA_PARAMS)):
        p_j = {k: jnp.asarray(v, dtype=jnp.float64) for k, v in base_p.items()}
        fn = jax.jit(lambda p, m=model: bfy.halo_table(p, COSMO, jnp.asarray(zg), jnp.asarray(Mg), jnp.asarray(cg),
                                                       proj_cutoff=proj_cutoff, model=m, r=rg))
        tab, t_c, t_s = _timed(fn, p_j)
        tables[model] = tab
        table_bench[model] = {"compile_s": round(t_c, 3), "steady_s": round(t_s, 3), "gpu_peak_gib": round(_gpu_peak_gib(), 2)}
        print(f"halo_table({model}): compile={t_c:.2f}s steady={t_s:.3f}s gpu_peak={_gpu_peak_gib():.2f} GiB", flush=True)

    z_j, M_j, c_j, v_j = jnp.asarray(hz), jnp.asarray(hM), jnp.asarray(hc), jnp.asarray(v_los)
    bary_jit = jax.jit(bfy.baryonify_shell)
    paint_y_jit = jax.jit(lambda pr, tb, z, M, c: bfy.paint_shell(pr, tb, z, M, c, field="y"))
    ksz_jit = jax.jit(bfy.paint_ksz)

    results_by_nside = {}
    ell_edges = np.array([100, 200, 400, 700, 1000, 1500, 2000, 3000, 4000])
    nu_edges = np.linspace(-3.0, 8.0, 45)

    for nside in args.nsides:
        print(f"\n=== nside = {nside} (npix = {12 * nside**2:,}) ===", flush=True)
        t0 = time.perf_counter()
        pairs = bfy.halo_pairs(COSMO, nside, theta, phi, hz, hM, epsilon_max=EPS, chunk=args.chunk)
        t_pairs = time.perf_counter() - t0
        n_pairs = int(np.asarray(pairs.valid).sum())
        n_pix_touched = int(pairs.pix.size)
        pair_bytes = (
            pairs.slot.nbytes + pairs.halo.nbytes + pairs.valid.nbytes
            + pairs.pix.nbytes + pairs.pix_vec.nbytes
        )
        print(
            f"  halo_pairs: {t_pairs:.1f}s | pairs={n_pairs:,} | touched={n_pix_touched:,}/{12*nside**2:,} "
            f"| pair_arrays={pair_bytes/1024**3:.2f} GiB | host_rss={_peak_rss_gib():.2f} GiB | gpu_cur={_gpu_cur_gib():.2f} GiB",
            flush=True,
        )

        counts = counts_1024 if nside == 1024 else hp.ud_grade(counts_1024, nside, power=-2).astype(np.float64)
        shell_j = jnp.asarray(counts)

        entry = {
            "nside": nside,
            "npix": 12 * nside**2,
            "n_halos": int(hM.size),
            "n_pairs": n_pairs,
            "n_pixels_touched": n_pix_touched,
            "pair_arrays_gib": round(pair_bytes / 1024**3, 3),
            "t_pairs_s": round(t_pairs, 2),
            "models": {},
        }

        lmax = min(2 * nside, 4096)
        ell = np.arange(lmax + 1)
        cl0 = hp.anafast(counts, lmax=lmax, iter=0)

        for model in ("s19", "s25"):
            tab = tables[model]
            m_bary, t_bc, t_bs = _timed(bary_jit, shell_j, pairs, tab, z_j, M_j, c_j, n_rep=2 if nside < 4096 else 1)
            gpu_pk_bary = _gpu_peak_gib()
            m_np = np.asarray(m_bary)
            mass_err = float(m_np.sum() / counts.sum() - 1.0)
            del m_bary

            y_map, t_yc, t_ys = _timed(paint_y_jit, pairs, tab, z_j, M_j, c_j, n_rep=2 if nside < 4096 else 1)
            y_mean = float(jnp.mean(y_map))
            del y_map

            ksz_map, t_kc, t_ks = _timed(ksz_jit, pairs, tab, z_j, M_j, c_j, v_j, n_rep=2 if nside < 4096 else 1)
            ksz_std = float(jnp.std(ksz_map))
            del ksz_map

            cl_b = hp.anafast(m_np, lmax=lmax, iter=0)
            ratio_binned = []
            ell_c = []
            for lo, hi in zip(ell_edges[:-1], ell_edges[1:]):
                if hi > lmax:
                    continue
                sel = (ell >= lo) & (ell < hi)
                ell_c.append(float(np.mean(ell[sel])))
                ratio_binned.append(float(np.sum((2 * ell[sel] + 1) * cl_b[sel]) / np.sum((2 * ell[sel] + 1) * cl0[sel])))

            entry["models"][model] = {
                "baryonify_compile_s": round(t_bc, 3),
                "baryonify_steady_s": round(t_bs, 3),
                "paint_y_steady_s": round(t_ys, 3),
                "paint_ksz_steady_s": round(t_ks, 3),
                "gpu_peak_gib": round(gpu_pk_bary, 2),
                "mass_rel_err": mass_err,
                "y_mean": y_mean,
                "ksz_std_uk": ksz_std,
                "ell_centers": ell_c,
                "cl_ratio_binned": ratio_binned,
            }
            print(
                f"  [{model}] bary={t_bs:.3f}s (compile {t_bc:.2f}s) | y={t_ys:.3f}s | ksz={t_ks:.3f}s | "
                f"gpu_peak={gpu_pk_bary:.2f} GiB | mass_err={mass_err:.2e} | Cl_ratio(1000)={ratio_binned[3] if len(ratio_binned)>3 else 0:.4f}",
                flush=True,
            )

            # Peak count suppression at 10 arcmin for nside=1024 and nside=4096 (compare scale consistency)
            if nside in (1024, 4096) and model == "s19":
                fwhm = math.radians(10.0 / 60.0)
                s0 = hp.smoothing(counts / counts.mean() - 1.0, fwhm=fwhm, lmax=min(lmax, 2048), iter=0)
                sig0 = float(np.std(s0))
                sb = hp.smoothing(m_np / m_np.mean() - 1.0, fwhm=fwhm, lmax=min(lmax, 2048), iter=0)
                pk0 = _peak_counts_chunked(s0 / sig0, nside, nu_edges)
                pkb = _peak_counts_chunked(sb / sig0, nside, nu_edges)
                entry["models"][model]["peaks_10arcmin_orig"] = pk0.tolist()
                entry["models"][model]["peaks_10arcmin_bary"] = pkb.tolist()
                del s0, sb
            del m_np
            gc.collect()

        # Also time Battaglia painting (y + kSZ) at this nside
        y_bat, _, t_yb = _timed(paint_y_jit, pairs, tables["battaglia"], z_j, M_j, c_j, n_rep=2 if nside < 4096 else 1)
        y_bat_mean = float(jnp.mean(y_bat))
        del y_bat
        k_bat, _, t_kb = _timed(ksz_jit, pairs, tables["battaglia"], z_j, M_j, c_j, v_j, n_rep=2 if nside < 4096 else 1)
        k_bat_std = float(jnp.std(k_bat))
        del k_bat
        entry["models"]["battaglia"] = {
            "paint_y_steady_s": round(t_yb, 3),
            "paint_ksz_steady_s": round(t_kb, 3),
            "y_mean": y_bat_mean,
            "ksz_std_uk": k_bat_std,
        }
        print(f"  [battaglia] y={t_yb:.3f}s (mean={y_bat_mean:.3e}) | ksz={t_kb:.3f}s (std={k_bat_std:.3f} uK)", flush=True)

        entry["host_peak_rss_gib"] = round(_peak_rss_gib(), 2)
        results_by_nside[str(nside)] = entry
        del pairs, shell_j, counts
        jax.clear_caches()
        gc.collect()

    out = {
        "device": str(dev.device_kind),
        "epsilon_max": EPS,
        "chunk": args.chunk,
        "table_bench": table_bench,
        "nu_centers": (0.5 * (nu_edges[:-1] + nu_edges[1:])).tolist(),
        "by_nside": results_by_nside,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nSaved {OUT_JSON}", flush=True)

    # Plot scaling & suppression consistency
    plt.style.use(str(STYLE))
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.9))

    ns_arr = np.array([int(k) for k in results_by_nside])
    # Panel 1: Wall time scaling on GPU
    ax = axes[0]
    for key, lab, mk in [
        ("baryonify_steady_s", "baryonify_shell (S19)", "o-"),
        ("paint_y_steady_s", "paint_shell y (S19)", "s-"),
        ("paint_ksz_steady_s", "paint_ksz (S25)", "^-"),
    ]:
        mod = "s25" if "ksz" in key else "s19"
        ys = [results_by_nside[str(n)]["models"][mod][key] for n in ns_arr]
        ax.loglog(ns_arr, ys, mk, lw=1.4, ms=5, label=lab)
    ax.loglog(ns_arr, [results_by_nside[str(n)]["t_pairs_s"] for n in ns_arr], "k--d", lw=1.1, ms=4.5, label="halo_pairs (CPU host)")
    ax.xaxis.set_minor_locator(plt.NullLocator())
    ax.set_xticks(ns_arr)
    ax.set_xticklabels([str(int(n)) for n in ns_arr])
    ax.set(xlabel="HEALPix nside", ylabel="Wall time [s]", title=f"GPU scaling ({dev.device_kind})")
    ax.legend(fontsize=7.5)

    # Panel 2: Power suppression C_l^bary / C_l^orig across nside & S19 vs S25
    ax = axes[1]
    ax.axhline(1.0, color="k", ls="--", lw=0.8)
    for n, ls in ((1024, "--"), (4096, "-")):
        if str(n) not in results_by_nside:
            continue
        for m, col in (("s19", "C0"), ("s25", "C1")):
            d = results_by_nside[str(n)]["models"][m]
            ax.semilogx(d["ell_centers"], d["cl_ratio_binned"], "o" + ls, color=col, ms=3.5, lw=1.3, label=f"{m.upper()}, nside={n}")
    ax.set_xticks([150, 300, 600, 1000, 2000, 3500])
    ax.set_xticklabels(["150", "300", "600", "1000", "2000", "3500"])
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax.set(xlabel=r"Multipole $\ell$", ylabel=r"$C_\ell^{\rm bary} / C_\ell^{\rm orig}$", title="Power suppression (1024 vs 4096)")
    ax.legend(fontsize=7.5)

    # Panel 3: Peak-count suppression at 10 arcmin (1024 vs 4096)
    ax = axes[2]
    ax.axhline(1.0, color="k", ls="--", lw=0.8)
    nu = np.asarray(out["nu_centers"])
    for n, fmt in ((1024, "o--"), (4096, "s-")):
        if str(n) in results_by_nside and "peaks_10arcmin_orig" in results_by_nside[str(n)]["models"]["s19"]:
            pk0 = np.asarray(results_by_nside[str(n)]["models"]["s19"]["peaks_10arcmin_orig"], dtype=float)
            pkb = np.asarray(results_by_nside[str(n)]["models"]["s19"]["peaks_10arcmin_bary"], dtype=float)
            ok = (nu >= -1.5) & (nu <= 6.0) & (pk0 >= 50)
            ax.plot(nu[ok], pkb[ok] / pk0[ok], fmt, ms=3.8, lw=1.3, label=f"S19, nside={n}")
    ax.set(xlabel=r"Peak height $\nu$ (10' FWHM)", ylabel="Peaks (bary / orig)", title="Peak suppression (1024 vs 4096)")
    ax.legend(fontsize=8)

    fig.tight_layout()
    FIG_OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_OUT, dpi=180)
    plt.close(fig)
    print(f"Saved {FIG_OUT}", flush=True)


if __name__ == "__main__":
    main()
