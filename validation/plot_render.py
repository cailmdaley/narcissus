"""Plot the rendering figures of docs/tools/images.md from validation/results/render_audit_*.json (and the stamp arrays when present)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def setup_style():
    plt.style.use(str(ROOT / "docs" / "assets" / "narcissus.mplstyle"))


def plot_agreement(cpu_data: dict, out_path: Path):
    agr = cpu_data["agreement"]
    exp = agr["exp_sweep"]
    hlrs = np.array([r["hlr"] for r in exp])

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.3), constrained_layout=True)

    # Panel A: Pixel max residual / peak vs HLR
    ax = axes[0]
    series = [
        ("dynamic_f64", "Dynamic FFT (f64)", "o-", "C0"),
        ("fft512_f64", "Fixed FFT 512 (f64)", "s--", "C2"),
        ("fft256_f64", "Fixed FFT 256 (f64)", "^-", "C4"),
        ("fft128_f64", "Fixed FFT 128 (f64)", "v-", "C1"),
        ("fft64_f64", "Fixed FFT 64 (f64)", "x:", "C3"),
        ("fft256_f32", "Fixed FFT 256 (f32)", "D--", "C4"),
        ("fft128_f32", "Fixed FFT 128 (f32)", "P:", "C1"),
    ]
    for key, label, fmt, col in series:
        vals = np.array([max(r[key]["max_abs_over_peak"], 1e-16) for r in exp])
        ax.semilogy(hlrs, vals, fmt, color=col, label=label, ms=5)
    ax.axhline(1e-4, color="k", ls="--", lw=0.9, alpha=0.6)
    ax.text(hlrs[0], 1.5e-4, "1e-4 ref", color="k", alpha=0.7)
    ax.set_xlabel("Galaxy half-light radius [arcsec]")
    ax.set_ylabel("Max |ΔI| / peak(I)")
    ax.set_title("Pixel difference, exponential galaxy")
    ax.set_ylim(1e-16, 1e-1)
    ax.legend(loc="lower right", ncol=1)

    # Panel B: HSM |de| and |dsigma/sigma| vs HLR
    ax = axes[1]
    for key, label, fmt, col in [
        ("dynamic_f64", "Dynamic FFT (f64) |Δe|", "o-", "C0"),
        ("fft256_f64", "FFT 256 (f64) |Δe|", "^-", "C4"),
        ("fft128_f64", "FFT 128 (f64) |Δe|", "v-", "C1"),
        ("fft64_f64", "FFT 64 (f64) |Δe|", "x:", "C3"),
        ("fft256_f32", "FFT 256 (f32) |Δe|", "D--", "C4"),
    ]:
        de = np.array([max(np.hypot(r[key]["de1"], r[key]["de2"]), 1e-16) for r in exp])
        ax.semilogy(hlrs, de, fmt, color=col, label=label, ms=5)
    ax.axhline(1e-4, color="k", ls="--", lw=0.9, alpha=0.6)
    ax.text(hlrs[0], 1.6e-4, "WL 1e-4 target", color="k", alpha=0.7)
    ax.set_xlabel("Galaxy half-light radius [arcsec]")
    ax.set_ylabel("HSM adaptive moment |Δe|")
    ax.set_title("Adaptive-moment shape difference")
    ax.set_ylim(1e-16, 5e-2)
    ax.text(hlrs[0], 3.5e-16, "Dynamic & FFT 128 (f64): |Δe| = 0 (floored)", color="0.2")
    ax.legend(loc="center left", bbox_to_anchor=(0.0, 0.3))

    # Panel C: Sersic(n) exact matches vs best-fit Spergel surrogate (hlr = 0.6")
    ax = axes[2]
    sers = [r for r in agr["sersic_surrogate"] if abs(r["hlr"] - 0.6) < 1e-6]
    ns = np.array([r["sersic_n"] for r in sers])
    surr_pix = np.array([max(r["spergel_surrogate"]["max_abs_over_peak"], 1e-16) for r in sers])
    surr_de = np.array([max(np.hypot(r["spergel_surrogate"]["de1"], r["spergel_surrogate"]["de2"]), 1e-16) for r in sers])
    surr_dsig = np.array([max(abs(r["spergel_surrogate"]["dsigma_rel"]), 1e-16) for r in sers])

    ax.semilogy(ns, surr_pix, "o-", color="C3", ms=6, label="Best Spergel surrogate: max|ΔI|/pk")
    ax.semilogy(ns, surr_de, "s--", color="C4", ms=6, label="Best Spergel surrogate: HSM |Δe|")
    ax.semilogy(ns, surr_dsig, "^:", color="C1", ms=6, label="Best Spergel surrogate: |Δσ/σ|")

    # Mark exact JAX matches at n=0.5 (Gaussian) and n=1.0 (Exponential)
    ex_ns = [r["sersic_n"] for r in sers if "exact_match" in r]
    ex_pix = [max(r["exact_match"]["max_abs_over_peak"], 1e-16) for r in sers if "exact_match" in r]
    ax.semilogy(ex_ns, ex_pix, "*", color="C0", ms=12, label="Exact JAX match (Gauss n=0.5, Exp n=1)")

    ax.axhline(1e-4, color="k", ls="--", lw=0.9, alpha=0.6)
    ax.set_xlabel("Sérsic index n (hlr = 0.6\")")
    ax.set_ylabel("Residual vs C++ GalSim Sersic(n)")
    ax.set_title("Sérsic profiles: exact cases and Spergel stand-in")
    ax.set_ylim(1e-16, 2e-1)
    ax.set_xticks(ns)
    ax.legend(loc="lower right")

    fig.savefig(out_path)
    plt.close(fig)


def plot_stamp_residuals(arrays: dict, out_path: Path):
    fig, axes = plt.subplots(2, 3, figsize=(11.5, 7.2), constrained_layout=True)
    rows = [
        ("Exponential (hlr=0.5\") + Interp PSF", arrays["exp_ref"], arrays["exp_jgs"]),
        ("B+D (Spergel ν=-0.6 + Exp) + Interp PSF", arrays["bd_ref"], arrays["bd_jgs"]),
    ]
    for i, (title, ref, jgs) in enumerate(rows):
        diff = jgs - ref
        peak = float(np.max(np.abs(ref)))
        rel_diff = diff / peak
        vmax_r = max(float(np.max(np.abs(rel_diff))), 1e-16)

        im0 = axes[i, 0].imshow(np.arcsinh(ref / (0.01 * peak)), origin="lower", cmap="magma")
        axes[i, 0].set_title(f"{title}\nC++ GalSim (arcsinh stretch)")
        plt.colorbar(im0, ax=axes[i, 0], fraction=0.046, pad=0.04)

        im1 = axes[i, 1].imshow(np.arcsinh(jgs / (0.01 * peak)), origin="lower", cmap="magma")
        axes[i, 1].set_title("JAX-GalSim (FFT=256, float64)")
        plt.colorbar(im1, ax=axes[i, 1], fraction=0.046, pad=0.04)

        im2 = axes[i, 2].imshow(rel_diff, origin="lower", cmap="RdBu_r", vmin=-vmax_r, vmax=vmax_r)
        axes[i, 2].set_title(f"(JAX - C++) / peak  [max={vmax_r:.2e}]")
        plt.colorbar(im2, ax=axes[i, 2], fraction=0.046, pad=0.04)

        for j in range(3):
            axes[i, j].set_xlabel("x [px]")
            if j == 0:
                axes[i, j].set_ylabel("y [px]")

    fig.savefig(out_path)
    plt.close(fig)


def plot_gradients_and_response(cpu_data: dict, arrays: dict, out_path: Path):
    grd = cpu_data["gradients"]
    jac_fwd = arrays["jac_fwd"]  # (48, 48, 6): g1, g2, flux, hlr, dx, dy
    sr_clean = grd["shear_response"]["noiseless"]
    sr_noisy = grd["shear_response"]["noisy_snr30"]

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.3), constrained_layout=True)

    # Panel A: 2D pixel Jacobian dI/dg1
    ax = axes[0]
    dg1 = jac_fwd[:, :, 0]
    v = float(np.max(np.abs(dg1)))
    im = ax.imshow(dg1, origin="lower", cmap="RdBu_r", vmin=-v, vmax=v)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="∂I / ∂g1 [ADU]")
    ax.set_title("Autodiff Pixel Jacobian ∂I/∂g₁\n(MegaCam Exp + Interp PSF)")
    ax.set_xlabel("x [px]")
    ax.set_ylabel("y [px]")

    # Panel B: Bar chart of Jacobian relative L2 errors (AD vs JGS FD & AD vs GalSim FD)
    ax = axes[1]
    checks = grd["pixel_jacobian"]
    names = [c["param"] for c in checks]
    x = np.arange(len(names))
    w = 0.27
    ax.bar(x - w, [max(c["fwd_vs_rev_rel_l2"], 1e-16) for c in checks], w, label="jacfwd vs jacrev", color="C0")
    ax.bar(x, [max(c["ad_vs_jgs_fd_rel_l2"], 1e-16) for c in checks], w, label="AD vs JAX-GalSim FD", color="C2")
    ax.bar(x + w, [max(c["ad_vs_galsim_fd_rel_l2"], 1e-16) for c in checks], w, label="AD vs C++ GalSim FD", color="C3")
    ax.set_yscale("log")
    ax.set_ylim(1e-16, 1e-3)
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylabel("Relative L2 Jacobian difference")
    ax.set_title("Pixel Derivative Verification (float64)")
    ax.legend(loc="upper right")

    # Panel C: Per-galaxy shear response R11 (AD vs FD Δg=0.01 and Mcal AD vs Mcal FD)
    ax = axes[2]
    r_ad = np.array(sr_clean["_R11_ad"])
    r_fd = np.array(sr_clean["_R11_fd01"])
    r_mad = np.array(sr_clean["_R11_mcal_ad"])
    r_mfd = np.array(sr_clean["_R11_mcal_fd"])

    ax.scatter(r_ad, (r_fd - r_ad) * 1e4, s=16, alpha=0.75, color="C2",
               label=f"Sim FD(0.01) - Sim AD (RMS={sr_clean['per_gal_rms_R_ad_vs_fd0p01']:.1e})")
    ax.scatter(r_mad, (r_mfd - r_mad) * 1e4, s=16, alpha=0.65, marker="^", color="C3",
               label=f"Mcal FD(0.01) - Mcal AD (RMS={sr_clean['per_gal_rms_mcal_ad_vs_fd0p01']:.1e})")
    ax.axhline(0.0, color="k", lw=0.8, ls="--")
    ax.set_xlabel("Autodiff shear response R₁₁")
    ax.set_ylabel("(R₁₁_FD(Δg=0.01) − R₁₁_AD) × 10⁴")
    ax.set_title("Per-Galaxy Shear Response: FD Truncation vs Exact AD")
    ax.legend(loc="best")

    fig.savefig(out_path)
    plt.close(fig)


def plot_throughput(cpu_data: dict, gpu_data: dict | None, out_path: Path):
    cpu_rows = cpu_data["cpu_throughput"]
    gpu_rows = gpu_data["gpu_throughput"] if gpu_data else []

    fig, axes = plt.subplots(1, 2, figsize=(14.0, 4.6), constrained_layout=True)

    # Panel A: Steady-state throughput bar chart (stamps/s) for Exponential 48x48
    ax = axes[0]
    bars = []
    def pick(rows, prefer_max_rate=False, **kw):
        matches = [r for r in rows if all(r.get(k) == v for k, v in kw.items())]
        if not matches:
            return None
        if prefer_max_rate:
            return max(matches, key=lambda r: r["stamps_per_s"])
        best = max(matches, key=lambda r: r["n_gal"]).copy()
        # Use cold compile time (first run of this config) rather than warm XLA cache
        best["compile_s"] = max(r["compile_s"] for r in matches)
        return best

    candidates = [
        ("C++ GalSim\n1 CPU core", pick(cpu_rows, backend="galsim_cpp", profile="exp", n_cores=1), "C0"),
        ("C++ GalSim\n4 CPU cores", pick(cpu_rows, backend="galsim_cpp", profile="exp", n_cores=4), "C0"),
        ("C++ GalSim\n16 CPU cores", pick(cpu_rows, backend="galsim_cpp", profile="exp", n_cores=16), "C0"),
        ("JAX vmap CPU\n16c f64 fft=128", pick(cpu_rows, backend="jax_galsim_vmap", profile="exp", dtype="float64", fft_size=128), "C1"),
        ("JAX vmap CPU\n16c f32 fft=128", pick(cpu_rows, backend="jax_galsim_vmap", profile="exp", dtype="float32", fft_size=128), "C1"),
        ("JAX vmap CPU\n16c f32 fft=64 (bs=512)", pick(cpu_rows, prefer_max_rate=True, backend="jax_galsim_vmap", profile="exp", dtype="float32", fft_size=64), "C1"),
    ]
    if gpu_rows:
        candidates += [
            ("JAX vmap GPU (interp)\n1g.5gb f64 fft=128", pick(gpu_rows, profile="exp", psf_kind="interp", dtype="float64", fft_size=128), "C2"),
            ("JAX vmap GPU (interp)\n1g.5gb f32 fft=128", pick(gpu_rows, profile="exp", psf_kind="interp", dtype="float32", fft_size=128), "C2"),
            ("JAX vmap GPU (interp)\n1g.5gb f64 fft=64", pick(gpu_rows, profile="exp", psf_kind="interp", dtype="float64", fft_size=64), "C2"),
            ("JAX vmap GPU (interp)\n1g.5gb f32 fft=64", pick(gpu_rows, profile="exp", psf_kind="interp", dtype="float32", fft_size=64), "C2"),
            ("JAX vmap GPU (Moffat)\n1g.5gb f32 fft=128", pick(gpu_rows, profile="exp", psf_kind="moffat", dtype="float32", fft_size=128), "C5"),
        ]
    labels, rates, cols = [], [], []
    for lbl, rec, col in candidates:
        if rec is not None:
            labels.append(lbl)
            rates.append(rec["stamps_per_s"])
            cols.append(col)

    y = np.arange(len(labels))
    ax.barh(y, rates, color=cols, alpha=0.9)
    ax.set_xscale("log")
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel("Steady-state throughput [stamps / s]")
    ax.set_title("Throughput, 48×48 stamps")
    for yi, r in zip(y, rates):
        ax.text(r * 1.12, yi, f"{r:,.0f}/s", va="center")
    ax.set_xlim(right=max(rates) * 4.5)

    # Panel B: Wall time (compile + steady-state) vs N_gal from 1e2 to 1e6
    ax = axes[1]
    ngals = np.logspace(2, 6, 200)
    curves = [
        ("C++ GalSim 1 core", pick(cpu_rows, backend="galsim_cpp", profile="exp", n_cores=1), "-", "C0"),
        ("C++ GalSim 16 cores", pick(cpu_rows, backend="galsim_cpp", profile="exp", n_cores=16), "--", "C0"),
        ("JAX CPU 16c f32 fft=128", pick(cpu_rows, backend="jax_galsim_vmap", profile="exp", dtype="float32", fft_size=128), "-.", "C1"),
    ]
    if gpu_rows:
        curves += [
            ("JAX GPU 1g.5gb (interp, f64, fft=128)", pick(gpu_rows, profile="exp", psf_kind="interp", dtype="float64", fft_size=128), "-", "C2"),
            ("JAX GPU 1g.5gb (interp, f32, fft=128)", pick(gpu_rows, profile="exp", psf_kind="interp", dtype="float32", fft_size=128), "--", "C2"),
            ("JAX GPU 1g.5gb (interp, f32, fft=64)", pick(gpu_rows, profile="exp", psf_kind="interp", dtype="float32", fft_size=64), ":", "C2"),
            ("JAX GPU 1g.5gb (Moffat, f32, fft=128)", pick(gpu_rows, profile="exp", psf_kind="moffat", dtype="float32", fft_size=128), "-", "C5"),
        ]
    for lbl, rec, ls, col in curves:
        if rec is None:
            continue
        t_tot = rec["compile_s"] + ngals / rec["stamps_per_s"]
        ax.loglog(ngals, t_tot, ls, color=col, label=f"{lbl} (JIT={rec['compile_s']:.1f}s)")
    ax.set_xlabel("Number of galaxies N")
    ax.set_ylabel("Total wall time (JIT compile + render) [s]")
    ax.set_title("Total wall time including compilation")
    ax.legend(loc="upper left")

    fig.savefig(out_path)
    plt.close(fig)


def main():
    setup_style()
    res_dir = ROOT / "validation" / "results"
    plot_dir = ROOT / "docs" / "figures"
    plot_dir.mkdir(parents=True, exist_ok=True)

    cpu_data = json.loads((res_dir / "render_audit_cpu.json").read_text())
    gpu_path = res_dir / "render_audit_gpu.json"
    gpu_data = json.loads(gpu_path.read_text()) if gpu_path.exists() else None

    plot_agreement(cpu_data, plot_dir / "render_agreement.png")
    plot_throughput(cpu_data, gpu_data, plot_dir / "render_throughput.png")
    # The stamp and gradient figures need the arrays validate_render.py writes.
    arrays_path = res_dir / "render_audit_arrays.npz"
    if arrays_path.exists():
        arrays = dict(np.load(arrays_path))
        plot_stamp_residuals(arrays, plot_dir / "render_stamp_residuals.png")
        plot_gradients_and_response(cpu_data, arrays, plot_dir / "render_gradients.png")
    print(f"Wrote figures to {plot_dir}")


if __name__ == "__main__":
    main()
