"""Zero-dependency NVRTC CUDA Gauss-Legendre SHT and off-grid point interpolation.

Uses `libnvrtc.so` bundled with `jax[cuda12]` and the system `libcuda.so.1`
driver to compile PTX for the active GPU architecture (`sm_80`, `sm_90`, ...) at
first use, paired with JAX's cuFFT (`jnp.fft.rfft` / `irfft`) for the azimuthal
FFT. All associated-Legendre recurrences run in FP64 with dynamic exponent
rescaling so both `float32`/`complex64` and `float64`/`complex128` transforms
match `ducc0` to machine precision up to `lmax >= 16384`.
"""

from __future__ import annotations

import ctypes
import functools
import glob
import math
import os
import sysconfig
from typing import Literal

import ducc0
import jax
import jax.numpy as jnp
import numpy as np

DeviceOption = Literal["auto", "cpu", "gpu"]


def _find_libnvrtc() -> str | None:
    """Locate `libnvrtc.so*` from the active Python environment or system paths."""
    sp = sysconfig.get_paths().get("purelib", "")
    candidates = sorted(
        glob.glob(os.path.join(sp, "nvidia", "cuda_nvrtc", "lib", "libnvrtc.so*"))
    )
    candidates.extend(["libnvrtc.so.12", "libnvrtc.so"])
    for cand in candidates:
        try:
            ctypes.CDLL(cand)
            return cand
        except OSError:
            continue
    return None


def gpu_available() -> bool:
    """Whether the CUDA kernels can run: JAX puts its arrays on a CUDA GPU, and `libcuda`/`libnvrtc` load.

    Under `jax.default_device(cpu)` the arrays are in host memory, which the kernels cannot read.
    """
    default = jax.config.jax_default_device
    return getattr(default, "platform", default) != "cpu" and _cuda_loads()


@functools.lru_cache(maxsize=1)
def _cuda_loads() -> bool:
    try:
        devs = jax.devices()
    except (RuntimeError, ValueError, OSError):
        return False
    if not any(d.platform == "gpu" for d in devs):
        return False
    try:
        ctypes.CDLL("libcuda.so.1")
    except OSError:
        return False
    return _find_libnvrtc() is not None


def resolve_device(device: DeviceOption = "auto", *arrays, unsupported: str = "") -> Literal["cpu", "gpu"]:
    """Where a computation on `arrays` runs: `"gpu"` if it can, for `"auto"` and `"gpu"`, else `"cpu"`.

    The kernels need a CUDA GPU and concrete arrays. `unsupported` names what else rules them out,
    if anything does. When they cannot run, `"auto"` gives `"cpu"` and `"gpu"` raises.
    """
    if device not in ("auto", "cpu", "gpu"):
        raise ValueError(f"device must be 'auto', 'cpu', or 'gpu', got {device!r}")
    if device == "cpu":
        return "cpu"
    if any(isinstance(x, jax.core.Tracer) for x in arrays):
        reason = "arrays traced by jit, grad, or vmap run on the CPU only"
    elif unsupported:
        reason = f"{unsupported} run on the CPU only"
    elif not gpu_available():
        reason = "no CUDA GPU with libnvrtc is available"
    else:
        return "gpu"
    if device == "gpu":
        raise RuntimeError(f"device='gpu' requested, but {reason}")
    return "cpu"


_CUDA_SRC = r"""
#define BLK_L 256
#define TILE_A 32
#define INV_SCALE 3.054936363499605e-151  // 2^-500

template <typename T>
__device__ __forceinline__ T fma_t(T a, T b, T c);
template <>
__device__ __forceinline__ float fma_t<float>(float a, float b, float c) {
    return fmaf(a, b, c);
}
template <>
__device__ __forceinline__ double fma_t<double>(double a, double b, double c) {
    return fma(a, b, c);
}

// ---------------------------------------------------------------------------
// Spin-0 Synthesis (1 or B<=4 shells, FP64 recurrence, Real=float or double)
// ---------------------------------------------------------------------------
template <typename Real, int MAXB>
__device__ void leg_synth_spin0_impl(
    const Real* __restrict__ alm_re,   // (B, nalm)
    const Real* __restrict__ alm_im,
    const double* __restrict__ x_nh,
    const double* __restrict__ sin_nh,
    const double* __restrict__ log2_sin,
    const double* __restrict__ log2_cm,
    const int* __restrict__ m_off,
    Real* __restrict__ out_re,         // (B, 2, lmax+1, nhalf)
    Real* __restrict__ out_im,
    int lmax, int nhalf, int nalm, int B
) {
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const int t0 = blockIdx.y * blockDim.x + tid;
    if (m > lmax) return;

    const int plane = (lmax + 1) * nhalf;
    const int t_last = min((int)((blockIdx.y + 1) * blockDim.x) - 1, nhalf - 1);
    const double mf = (double)m;
    if (m > 0 && (double)lmax * sin_nh[t_last] + 28.0 * sqrt(mf) + 28.0 < mf) {
        if (t0 < nhalf) {
            int idx = m * nhalf + t0;
            for (int b = 0; b < B; ++b) {
                int boff = b * 2 * plane + idx;
                out_re[boff] = (Real)0; out_im[boff] = (Real)0;
                out_re[boff + plane] = (Real)0; out_im[boff + plane] = (Real)0;
            }
        }
        return;
    }

    __shared__ double s_a[BLK_L];
    __shared__ double s_inva[BLK_L];
    __shared__ Real s_re[MAXB][BLK_L];
    __shared__ Real s_im[MAXB][BLK_L];

    const int base = m_off[m];
    double x = 0.0, pe = 0.0, po = 0.0;
    int k = 0;
    const double a1 = sqrt(2.0 * mf + 3.0);
    if (t0 < nhalf) {
        x = x_nh[t0];
        double l2 = log2_cm[m] + mf * log2_sin[t0];
        int kf = (l2 > -500.0) ? 0 : (int)ceil(l2 / 500.0);
        double p0 = exp2(l2 - (double)kf * 500.0);
        if (m & 1) p0 = -p0;
        pe = p0;
        po = x * a1 * pe;
        k = kf;
    }

    Real er[MAXB], ei[MAXB], or_[MAXB], oi[MAXB];
    #pragma unroll
    for (int b = 0; b < MAXB; ++b) {
        er[b] = (Real)0; ei[b] = (Real)0; or_[b] = (Real)0; oi[b] = (Real)0;
    }
    if (t0 < nhalf && k == 0) {
        Real pef = (Real)pe;
        Real pof = (Real)po;
        #pragma unroll
        for (int b = 0; b < MAXB; ++b) {
            if (b < B) {
                int ab = b * nalm + base;
                er[b] = pef * alm_re[ab];
                ei[b] = pef * alm_im[ab];
                if (m + 1 <= lmax) {
                    or_[b] = pof * alm_re[ab + 1];
                    oi[b] = pof * alm_im[ab + 1];
                }
            }
        }
    }

    double a_prev = 1.0 / a1;
    const int n_steps = max(0, lmax - m - 1);
    const double m2 = mf * mf;

    for (int blk = 0; blk < n_steps; blk += BLK_L) {
        const int cnt = min(BLK_L, n_steps - blk);
        for (int i = tid; i < cnt; i += blockDim.x) {
            double ld = (double)(m + 2 + blk + i);
            double a = sqrt((ld * ld - m2) / ((2.0 * ld - 1.0) * (2.0 * ld + 1.0)));
            s_a[i] = a;
            s_inva[i] = 1.0 / a;
            int idx_a = base + 2 + blk + i;
            #pragma unroll
            for (int b = 0; b < MAXB; ++b) {
                if (b < B) {
                    s_re[b][i] = alm_re[b * nalm + idx_a];
                    s_im[b][i] = alm_im[b * nalm + idx_a];
                }
            }
        }
        __syncthreads();

        if (t0 < nhalf) {
            int i = 0;
            if (k == 0) {
                for (; i + 1 < cnt; i += 2) {
                    double ae = s_a[i];
                    pe = fma(x, po, -a_prev * pe) * s_inva[i];
                    Real pef = (Real)pe;
                    #pragma unroll
                    for (int b = 0; b < MAXB; ++b) {
                        if (b < B) {
                            er[b] = fma_t<Real>(pef, s_re[b][i], er[b]);
                            ei[b] = fma_t<Real>(pef, s_im[b][i], ei[b]);
                        }
                    }
                    double ao = s_a[i + 1];
                    po = fma(x, pe, -ae * po) * s_inva[i + 1];
                    Real pof = (Real)po;
                    #pragma unroll
                    for (int b = 0; b < MAXB; ++b) {
                        if (b < B) {
                            or_[b] = fma_t<Real>(pof, s_re[b][i + 1], or_[b]);
                            oi[b] = fma_t<Real>(pof, s_im[b][i + 1], oi[b]);
                        }
                    }
                    a_prev = ao;
                }
            }
            for (; i < cnt; ++i) {
                double a_cur = s_a[i];
                double inva = s_inva[i];
                int is_even = ((i & 1) == 0);
                if (is_even) pe = fma(x, po, -a_prev * pe) * inva;
                else         po = fma(x, pe, -a_prev * po) * inva;
                if (k < 0 && (fabs(pe) > 1.0 || fabs(po) > 1.0)) {
                    pe *= INV_SCALE; po *= INV_SCALE; k += 1;
                }
                if (k == 0) {
                    Real yf = (Real)(is_even ? pe : po);
                    #pragma unroll
                    for (int b = 0; b < MAXB; ++b) {
                        if (b < B) {
                            if (is_even) {
                                er[b] = fma_t<Real>(yf, s_re[b][i], er[b]);
                                ei[b] = fma_t<Real>(yf, s_im[b][i], ei[b]);
                            } else {
                                or_[b] = fma_t<Real>(yf, s_re[b][i], or_[b]);
                                oi[b] = fma_t<Real>(yf, s_im[b][i], oi[b]);
                            }
                        }
                    }
                }
                a_prev = a_cur;
            }
        }
        __syncthreads();
    }

    if (t0 < nhalf) {
        int idx = m * nhalf + t0;
        #pragma unroll
        for (int b = 0; b < MAXB; ++b) {
            if (b < B) {
                int boff = b * 2 * plane + idx;
                out_re[boff] = er[b] + or_[b];
                out_im[boff] = ei[b] + oi[b];
                out_re[boff + plane] = er[b] - or_[b];
                out_im[boff + plane] = ei[b] - oi[b];
            }
        }
    }
}

extern "C" __global__ void leg_synth_spin0_f32_b1(
    const float* ar, const float* ai, const double* x, const double* s,
    const double* l2s, const double* l2cm, const int* moff,
    float* or_, float* oi, int lmax, int nhalf, int nalm, int B
) { leg_synth_spin0_impl<float, 1>(ar, ai, x, s, l2s, l2cm, moff, or_, oi, lmax, nhalf, nalm, B); }

extern "C" __global__ void leg_synth_spin0_f32_b4(
    const float* ar, const float* ai, const double* x, const double* s,
    const double* l2s, const double* l2cm, const int* moff,
    float* or_, float* oi, int lmax, int nhalf, int nalm, int B
) { leg_synth_spin0_impl<float, 4>(ar, ai, x, s, l2s, l2cm, moff, or_, oi, lmax, nhalf, nalm, B); }

extern "C" __global__ void leg_synth_spin0_f64_b1(
    const double* ar, const double* ai, const double* x, const double* s,
    const double* l2s, const double* l2cm, const int* moff,
    double* or_, double* oi, int lmax, int nhalf, int nalm, int B
) { leg_synth_spin0_impl<double, 1>(ar, ai, x, s, l2s, l2cm, moff, or_, oi, lmax, nhalf, nalm, B); }

extern "C" __global__ void leg_synth_spin0_f64_b4(
    const double* ar, const double* ai, const double* x, const double* s,
    const double* l2s, const double* l2cm, const int* moff,
    double* or_, double* oi, int lmax, int nhalf, int nalm, int B
) { leg_synth_spin0_impl<double, 4>(ar, ai, x, s, l2s, l2cm, moff, or_, oi, lmax, nhalf, nalm, B); }

// ---------------------------------------------------------------------------
// Spin-0 Analysis & Adjoint Synthesis (B<=4, 32-l buffered warp reduction)
// ---------------------------------------------------------------------------
template <typename Real, int MAXB>
__device__ void leg_ana_spin0_impl(
    const Real* __restrict__ gp_re,   // (B, lmax+1, nhalf)
    const Real* __restrict__ gp_im,
    const Real* __restrict__ gm_re,
    const Real* __restrict__ gm_im,
    const double* __restrict__ x_nh,
    const double* __restrict__ sin_nh,
    const double* __restrict__ log2_sin,
    const double* __restrict__ log2_cm,
    const int* __restrict__ m_off,
    Real* __restrict__ alm_re,        // (B, nalm), zeroed before launch
    Real* __restrict__ alm_im,
    int lmax, int nhalf, int nalm, int B
) {
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const int t0 = blockIdx.y * blockDim.x + tid;
    if (m > lmax) return;

    const int t_last = min((int)((blockIdx.y + 1) * blockDim.x) - 1, nhalf - 1);
    const double mf = (double)m;
    if (m > 0 && (double)lmax * sin_nh[t_last] + 28.0 * sqrt(mf) + 28.0 < mf) {
        return;
    }

    const int lane = tid & 31;
    const int warp = tid >> 5;

    __shared__ double s_a[BLK_L];
    __shared__ double s_inva[BLK_L];
    __shared__ Real s_wr[MAXB][TILE_A][8];
    __shared__ Real s_wi[MAXB][TILE_A][8];

    const int plane = (lmax + 1) * nhalf;
    const int base = m_off[m];
    const int idx_g = m * nhalf + t0;

    Real gpr[MAXB], gpi[MAXB], gmr[MAXB], gmi[MAXB];
    #pragma unroll
    for (int b = 0; b < MAXB; ++b) {
        if (b < B && t0 < nhalf) {
            int off = b * plane + idx_g;
            gpr[b] = gp_re[off]; gpi[b] = gp_im[off];
            gmr[b] = gm_re[off]; gmi[b] = gm_im[off];
        } else {
            gpr[b] = (Real)0; gpi[b] = (Real)0; gmr[b] = (Real)0; gmi[b] = (Real)0;
        }
    }

    double x = 0.0, pe = 0.0, po = 0.0;
    int k = 0;
    const double a1 = sqrt(2.0 * mf + 3.0);
    if (t0 < nhalf) {
        x = x_nh[t0];
        double l2 = log2_cm[m] + mf * log2_sin[t0];
        int kf = (l2 > -500.0) ? 0 : (int)ceil(l2 / 500.0);
        double p0 = exp2(l2 - (double)kf * 500.0);
        if (m & 1) p0 = -p0;
        pe = p0;
        po = x * a1 * pe;
        k = kf;
    }

    auto flush_tile = [&](int l_rel_start, int n_buf) {
        __syncthreads();
        int total_items = B * n_buf;
        for (int idx_item = tid; idx_item < total_items; idx_item += blockDim.x) {
            int b = idx_item / n_buf;
            int s = idx_item - b * n_buf;
            Real sr = (Real)0, si = (Real)0;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                sr += s_wr[b][s][w];
                si += s_wi[b][s][w];
            }
            int dst = b * nalm + base + l_rel_start + s;
            if (sr != (Real)0) atomicAdd(&alm_re[dst], sr);
            if (si != (Real)0 && m > 0) atomicAdd(&alm_im[dst], si);
        }
        __syncthreads();
    };

    auto push_l = [&](int slot, Real yf, int is_even) {
        // Fast skip when every thread in the warp is still underflow-scaled (k < 0).
        if (!__any_sync(0xffffffff, yf != (Real)0)) {
            if (lane == 0) {
                #pragma unroll
                for (int b = 0; b < MAXB; ++b) {
                    if (b < B) {
                        s_wr[b][slot][warp] = (Real)0;
                        s_wi[b][slot][warp] = (Real)0;
                    }
                }
            }
            return;
        }
        #pragma unroll
        for (int b = 0; b < MAXB; ++b) {
            if (b < B) {
                Real vr = yf * (is_even ? gpr[b] : gmr[b]);
                Real vi = yf * (is_even ? gpi[b] : gmi[b]);
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    vr += __shfl_down_sync(0xffffffff, vr, off);
                    vi += __shfl_down_sync(0xffffffff, vi, off);
                }
                if (lane == 0) {
                    s_wr[b][slot][warp] = vr;
                    s_wi[b][slot][warp] = vi;
                }
            }
        }
    };

    int init_cnt = 1;
    push_l(0, (t0 < nhalf && k == 0) ? (Real)pe : (Real)0, 1);
    if (m + 1 <= lmax) {
        push_l(1, (t0 < nhalf && k == 0) ? (Real)po : (Real)0, 0);
        init_cnt = 2;
    }
    flush_tile(0, init_cnt);

    double a_prev = 1.0 / a1;
    const int n_steps = max(0, lmax - m - 1);
    const double m2 = mf * mf;

    for (int blk = 0; blk < n_steps; blk += BLK_L) {
        const int cnt = min(BLK_L, n_steps - blk);
        for (int i = tid; i < cnt; i += blockDim.x) {
            double ld = (double)(m + 2 + blk + i);
            double a = sqrt((ld * ld - m2) / ((2.0 * ld - 1.0) * (2.0 * ld + 1.0)));
            s_a[i] = a;
            s_inva[i] = 1.0 / a;
        }
        __syncthreads();

        for (int sub = 0; sub < cnt; sub += TILE_A) {
            const int n_sub = min(TILE_A, cnt - sub);
            for (int s = 0; s < n_sub; ++s) {
                int i = sub + s;
                double a_cur = s_a[i];
                double inva = s_inva[i];
                int is_even = ((i & 1) == 0);
                if (t0 < nhalf) {
                    if (is_even) pe = fma(x, po, -a_prev * pe) * inva;
                    else         po = fma(x, pe, -a_prev * po) * inva;
                    if (k < 0 && (fabs(pe) > 1.0 || fabs(po) > 1.0)) {
                        pe *= INV_SCALE; po *= INV_SCALE; k += 1;
                    }
                }
                a_prev = a_cur;
                Real yf = (t0 < nhalf && k == 0) ? (Real)(is_even ? pe : po) : (Real)0;
                push_l(s, yf, is_even);
            }
            flush_tile(2 + blk + sub, n_sub);
        }
    }
}

extern "C" __global__ void leg_ana_spin0_f32_b1(
    const float* gpr, const float* gpi, const float* gmr, const float* gmi,
    const double* x, const double* s, const double* l2s, const double* l2cm, const int* moff,
    float* ar, float* ai, int lmax, int nhalf, int nalm, int B
) { leg_ana_spin0_impl<float, 1>(gpr, gpi, gmr, gmi, x, s, l2s, l2cm, moff, ar, ai, lmax, nhalf, nalm, B); }

extern "C" __global__ void leg_ana_spin0_f32_b4(
    const float* gpr, const float* gpi, const float* gmr, const float* gmi,
    const double* x, const double* s, const double* l2s, const double* l2cm, const int* moff,
    float* ar, float* ai, int lmax, int nhalf, int nalm, int B
) { leg_ana_spin0_impl<float, 4>(gpr, gpi, gmr, gmi, x, s, l2s, l2cm, moff, ar, ai, lmax, nhalf, nalm, B); }

extern "C" __global__ void leg_ana_spin0_f64_b1(
    const double* gpr, const double* gpi, const double* gmr, const double* gmi,
    const double* x, const double* s, const double* l2s, const double* l2cm, const int* moff,
    double* ar, double* ai, int lmax, int nhalf, int nalm, int B
) { leg_ana_spin0_impl<double, 1>(gpr, gpi, gmr, gmi, x, s, l2s, l2cm, moff, ar, ai, lmax, nhalf, nalm, B); }

extern "C" __global__ void leg_ana_spin0_f64_b4(
    const double* gpr, const double* gpi, const double* gmr, const double* gmi,
    const double* x, const double* s, const double* l2s, const double* l2cm, const int* moff,
    double* ar, double* ai, int lmax, int nhalf, int nalm, int B
) { leg_ana_spin0_impl<double, 4>(gpr, gpi, gmr, gmi, x, s, l2s, l2cm, moff, ar, ai, lmax, nhalf, nalm, B); }

// ---------------------------------------------------------------------------
// Fused Spin-0 (optional) + Spin-2 Synthesis on arbitrary northern/general rings
// ---------------------------------------------------------------------------
template <typename Real>
__device__ void leg_synth_fused_kqu_impl(
    const Real* __restrict__ k_re,
    const Real* __restrict__ k_im,
    const Real* __restrict__ e_re,
    const Real* __restrict__ e_im,
    const Real* __restrict__ b_re,
    const Real* __restrict__ b_im,
    const double* __restrict__ x_arr,
    const double* __restrict__ sin_arr,
    const double* __restrict__ log2_sin,
    const double* __restrict__ log2_cm,
    const int* __restrict__ m_off,
    Real* __restrict__ fk_re,
    Real* __restrict__ fk_im,
    Real* __restrict__ fq_re,
    Real* __restrict__ fq_im,
    Real* __restrict__ fu_re,
    Real* __restrict__ fu_im,
    int lmax, int nrings, int both_hemi, int has_kappa
) {
    const int m = blockIdx.x;
    const int t0 = blockIdx.y * blockDim.x + threadIdx.x;
    if (m > lmax) return;

    const int plane = (lmax + 1) * nrings;
    const int t_first = min((int)(blockIdx.y * blockDim.x), nrings - 1);
    const int t_last = min((int)((blockIdx.y + 1) * blockDim.x) - 1, nrings - 1);
    const double mf = (double)m;
    // Safe upper bound on sin(theta) across the block (monotone on northern hemi, or <= 1 if crossing equator)
    const double max_sin = (x_arr[t_first] * x_arr[t_last] < 0.0)
        ? 1.0
        : fmax(sin_arr[t_first], sin_arr[t_last]);
    if (m > 0 && (double)lmax * max_sin + 28.0 * sqrt(mf) + 28.0 < mf) {
        if (t0 < nrings) {
            int idx = m * nrings + t0;
            if (has_kappa) {
                fk_re[idx] = (Real)0; fk_im[idx] = (Real)0;
                if (both_hemi) { fk_re[plane + idx] = (Real)0; fk_im[plane + idx] = (Real)0; }
            }
            fq_re[idx] = (Real)0; fq_im[idx] = (Real)0;
            fu_re[idx] = (Real)0; fu_im[idx] = (Real)0;
            if (both_hemi) {
                fq_re[plane + idx] = (Real)0; fq_im[plane + idx] = (Real)0;
                fu_re[plane + idx] = (Real)0; fu_im[plane + idx] = (Real)0;
            }
        }
        return;
    }

    __shared__ double s_a[BLK_L], s_inva[BLK_L];
    __shared__ double s_k0[BLK_L], s_k1[BLK_L], s_k2[BLK_L], s_k4[BLK_L], s_k5[BLK_L];
    __shared__ Real s_kr[BLK_L], s_ki[BLK_L], s_er[BLK_L], s_ei[BLK_L], s_br[BLK_L], s_bi[BLK_L];

    const int base = m_off[m];
    double x = 0.0, inv_s2 = 0.0, x_inv_s2 = 0.0, pe = 0.0, po = 0.0;
    int k = 0;
    const double a1 = sqrt(2.0 * mf + 3.0);
    if (t0 < nrings) {
        x = x_arr[t0];
        double s = sin_arr[t0];
        inv_s2 = 1.0 / (s * s);
        x_inv_s2 = x * inv_s2;
        double l2 = log2_cm[m] + mf * log2_sin[t0];
        int kf = (l2 > -500.0) ? 0 : (int)ceil(l2 / 500.0);
        double p0 = exp2(l2 - (double)kf * 500.0);
        if (m & 1) p0 = -p0;
        pe = p0;
        po = x * a1 * pe;
        k = kf;
    }

    Real k_ev_r = (Real)0, k_ev_i = (Real)0, k_od_r = (Real)0, k_od_i = (Real)0;
    Real q_ev_r = (Real)0, q_ev_i = (Real)0, q_od_r = (Real)0, q_od_i = (Real)0;
    Real u_ev_r = (Real)0, u_ev_i = (Real)0, u_od_r = (Real)0, u_od_i = (Real)0;

    auto accum_l = [&](int l, double y_cur, double y_prev, double a_cur, int is_even_lm, int idx_alm) {
        if (k != 0) return;
        if (has_kappa) {
            Real yf = (Real)y_cur;
            Real kr = k_re[idx_alm], ki = k_im[idx_alm];
            if (is_even_lm) { k_ev_r = fma_t<Real>(yf, kr, k_ev_r); k_ev_i = fma_t<Real>(yf, ki, k_ev_i); }
            else            { k_od_r = fma_t<Real>(yf, kr, k_od_r); k_od_i = fma_t<Real>(yf, ki, k_od_i); }
        }
        if (l < 2) return;
        double ld = (double)l;
        double Nl = rsqrt((ld - 1.0) * ld * (ld + 1.0) * (ld + 2.0));
        double c_prev = (2.0 * ld + 1.0) * a_cur * y_prev;
        double xp = Nl * (fma(2.0 * (mf * mf - ld), inv_s2, -ld * (ld - 1.0)) * y_cur + 2.0 * x_inv_s2 * c_prev);
        double xm = Nl * (2.0 * mf * inv_s2) * (-(ld - 1.0) * x * y_cur + c_prev);
        Real mxpf = -(Real)xp;
        Real xmf = (Real)xm;
        Real er = e_re[idx_alm], ei = e_im[idx_alm], br = b_re[idx_alm], bi = b_im[idx_alm];
        if (is_even_lm) {
            q_ev_r = fma_t<Real>(mxpf, er, q_ev_r); q_ev_i = fma_t<Real>(mxpf, ei, q_ev_i);
            q_od_r = fma_t<Real>(xmf, bi, q_od_r);  q_od_i = fma_t<Real>(-xmf, br, q_od_i);
            u_ev_r = fma_t<Real>(mxpf, br, u_ev_r); u_ev_i = fma_t<Real>(mxpf, bi, u_ev_i);
            u_od_r = fma_t<Real>(-xmf, ei, u_od_r); u_od_i = fma_t<Real>(xmf, er, u_od_i);
        } else {
            q_od_r = fma_t<Real>(mxpf, er, q_od_r); q_od_i = fma_t<Real>(mxpf, ei, q_od_i);
            q_ev_r = fma_t<Real>(xmf, bi, q_ev_r);  q_ev_i = fma_t<Real>(-xmf, br, q_ev_i);
            u_od_r = fma_t<Real>(mxpf, br, u_od_r); u_od_i = fma_t<Real>(mxpf, bi, u_od_i);
            u_ev_r = fma_t<Real>(-xmf, ei, u_ev_r); u_ev_i = fma_t<Real>(xmf, er, u_ev_i);
        }
    };

    if (t0 < nrings) {
        accum_l(m, pe, 0.0, 0.0, 1, base);
        if (m + 1 <= lmax) accum_l(m + 1, po, pe, 1.0 / a1, 0, base + 1);
    }

    double a_prev = 1.0 / a1;
    const int n_steps = max(0, lmax - m - 1);
    const double m2 = mf * mf;

    for (int blk = 0; blk < n_steps; blk += BLK_L) {
        const int cnt = min(BLK_L, n_steps - blk);
        for (int i = threadIdx.x; i < cnt; i += blockDim.x) {
            double ld = (double)(m + 2 + blk + i);
            double a = sqrt((ld * ld - m2) / ((2.0 * ld - 1.0) * (2.0 * ld + 1.0)));
            double Nl = rsqrt((ld - 1.0) * ld * (ld + 1.0) * (ld + 2.0));
            double c21a = (2.0 * ld + 1.0) * a * Nl;
            s_a[i] = a;
            s_inva[i] = 1.0 / a;
            s_k0[i] = -Nl * 2.0 * (m2 - ld);
            s_k1[i] =  Nl * ld * (ld - 1.0);
            s_k2[i] = -2.0 * c21a;
            s_k4[i] =  2.0 * mf * c21a;
            s_k5[i] = -2.0 * mf * (ld - 1.0) * Nl;
            int idx_a = base + 2 + blk + i;
            if (has_kappa) { s_kr[i] = k_re[idx_a]; s_ki[i] = k_im[idx_a]; }
            s_er[i] = e_re[idx_a]; s_ei[i] = e_im[idx_a];
            s_br[i] = b_re[idx_a]; s_bi[i] = b_im[idx_a];
        }
        __syncthreads();

        if (t0 < nrings) {
            int i = 0;
            if (k == 0) {
                for (; i + 1 < cnt; i += 2) {
                    double ae = s_a[i];
                    pe = fma(x, po, -a_prev * pe) * s_inva[i];
                    if (has_kappa) {
                        Real pef = (Real)pe;
                        k_ev_r = fma_t<Real>(pef, s_kr[i], k_ev_r); k_ev_i = fma_t<Real>(pef, s_ki[i], k_ev_i);
                    }
                    Real mxp0 = (Real)fma(fma(s_k0[i], inv_s2, s_k1[i]), pe, x_inv_s2 * s_k2[i] * po);
                    Real xm0  = (Real)(inv_s2 * fma(s_k5[i] * x, pe, s_k4[i] * po));
                    q_ev_r = fma_t<Real>(mxp0, s_er[i], q_ev_r); q_ev_i = fma_t<Real>(mxp0, s_ei[i], q_ev_i);
                    q_od_r = fma_t<Real>(xm0,  s_bi[i], q_od_r); q_od_i = fma_t<Real>(-xm0, s_br[i], q_od_i);
                    u_ev_r = fma_t<Real>(mxp0, s_br[i], u_ev_r); u_ev_i = fma_t<Real>(mxp0, s_bi[i], u_ev_i);
                    u_od_r = fma_t<Real>(-xm0, s_ei[i], u_od_r); u_od_i = fma_t<Real>(xm0,  s_er[i], u_od_i);

                    double ao = s_a[i + 1];
                    po = fma(x, pe, -ae * po) * s_inva[i + 1];
                    if (has_kappa) {
                        Real pof = (Real)po;
                        k_od_r = fma_t<Real>(pof, s_kr[i + 1], k_od_r); k_od_i = fma_t<Real>(pof, s_ki[i + 1], k_od_i);
                    }
                    Real mxp1 = (Real)fma(fma(s_k0[i + 1], inv_s2, s_k1[i + 1]), po, x_inv_s2 * s_k2[i + 1] * pe);
                    Real xm1  = (Real)(inv_s2 * fma(s_k5[i + 1] * x, po, s_k4[i + 1] * pe));
                    q_od_r = fma_t<Real>(mxp1, s_er[i + 1], q_od_r); q_od_i = fma_t<Real>(mxp1, s_ei[i + 1], q_od_i);
                    q_ev_r = fma_t<Real>(xm1,  s_bi[i + 1], q_ev_r); q_ev_i = fma_t<Real>(-xm1, s_br[i + 1], q_ev_i);
                    u_od_r = fma_t<Real>(mxp1, s_br[i + 1], u_od_r); u_od_i = fma_t<Real>(mxp1, s_bi[i + 1], u_od_i);
                    u_ev_r = fma_t<Real>(-xm1, s_ei[i + 1], u_ev_r); u_ev_i = fma_t<Real>(xm1,  s_er[i + 1], u_ev_i);
                    a_prev = ao;
                }
            }
            for (; i < cnt; ++i) {
                double a_cur = s_a[i];
                double inva = s_inva[i];
                int is_even = ((i & 1) == 0);
                if (is_even) pe = fma(x, po, -a_prev * pe) * inva;
                else         po = fma(x, pe, -a_prev * po) * inva;
                if (k < 0 && (fabs(pe) > 1.0 || fabs(po) > 1.0)) {
                    pe *= INV_SCALE; po *= INV_SCALE; k += 1;
                }
                if (k == 0) {
                    double yc = is_even ? pe : po;
                    double yp = is_even ? po : pe;
                    if (has_kappa) {
                        Real yf = (Real)yc;
                        if (is_even) { k_ev_r = fma_t<Real>(yf, s_kr[i], k_ev_r); k_ev_i = fma_t<Real>(yf, s_ki[i], k_ev_i); }
                        else         { k_od_r = fma_t<Real>(yf, s_kr[i], k_od_r); k_od_i = fma_t<Real>(yf, s_ki[i], k_od_i); }
                    }
                    Real mxp = (Real)fma(fma(s_k0[i], inv_s2, s_k1[i]), yc, x_inv_s2 * s_k2[i] * yp);
                    Real xm  = (Real)(inv_s2 * fma(s_k5[i] * x, yc, s_k4[i] * yp));
                    if (is_even) {
                        q_ev_r = fma_t<Real>(mxp, s_er[i], q_ev_r); q_ev_i = fma_t<Real>(mxp, s_ei[i], q_ev_i);
                        q_od_r = fma_t<Real>(xm,  s_bi[i], q_od_r); q_od_i = fma_t<Real>(-xm, s_br[i], q_od_i);
                        u_ev_r = fma_t<Real>(mxp, s_br[i], u_ev_r); u_ev_i = fma_t<Real>(mxp, s_bi[i], u_ev_i);
                        u_od_r = fma_t<Real>(-xm, s_ei[i], u_od_r); u_od_i = fma_t<Real>(xm,  s_er[i], u_od_i);
                    } else {
                        q_od_r = fma_t<Real>(mxp, s_er[i], q_od_r); q_od_i = fma_t<Real>(mxp, s_ei[i], q_od_i);
                        q_ev_r = fma_t<Real>(xm,  s_bi[i], q_ev_r); q_ev_i = fma_t<Real>(-xm, s_br[i], q_ev_i);
                        u_od_r = fma_t<Real>(mxp, s_br[i], u_od_r); u_od_i = fma_t<Real>(mxp, s_bi[i], u_od_i);
                        u_ev_r = fma_t<Real>(-xm, s_ei[i], u_ev_r); u_ev_i = fma_t<Real>(xm,  s_er[i], u_ev_i);
                    }
                }
                a_prev = a_cur;
            }
        }
        __syncthreads();
    }

    if (t0 < nrings) {
        int idx = m * nrings + t0;
        if (has_kappa) {
            fk_re[idx] = k_ev_r + k_od_r; fk_im[idx] = k_ev_i + k_od_i;
            if (both_hemi) { fk_re[plane + idx] = k_ev_r - k_od_r; fk_im[plane + idx] = k_ev_i - k_od_i; }
        }
        fq_re[idx] = q_ev_r + q_od_r; fq_im[idx] = q_ev_i + q_od_i;
        fu_re[idx] = u_ev_r + u_od_r; fu_im[idx] = u_ev_i + u_od_i;
        if (both_hemi) {
            fq_re[plane + idx] = q_ev_r - q_od_r; fq_im[plane + idx] = q_ev_i - q_od_i;
            fu_re[plane + idx] = u_ev_r - u_od_r; fu_im[plane + idx] = u_ev_i - u_od_i;
        }
    }
}

extern "C" __global__ void leg_synth_fused_kqu_f32(
    const float* kr, const float* ki, const float* er, const float* ei, const float* br, const float* bi,
    const double* x, const double* s, const double* l2s, const double* l2cm, const int* moff,
    float* fkr, float* fki, float* fqr, float* fqi, float* fur, float* fui,
    int lmax, int nrings, int both_hemi, int has_kappa
) { leg_synth_fused_kqu_impl<float>(kr, ki, er, ei, br, bi, x, s, l2s, l2cm, moff, fkr, fki, fqr, fqi, fur, fui, lmax, nrings, both_hemi, has_kappa); }

extern "C" __global__ void leg_synth_fused_kqu_f64(
    const double* kr, const double* ki, const double* er, const double* ei, const double* br, const double* bi,
    const double* x, const double* s, const double* l2s, const double* l2cm, const int* moff,
    double* fkr, double* fki, double* fqr, double* fqi, double* fur, double* fui,
    int lmax, int nrings, int both_hemi, int has_kappa
) { leg_synth_fused_kqu_impl<double>(kr, ki, er, ei, br, bi, x, s, l2s, l2cm, moff, fkr, fki, fqr, fqi, fur, fui, lmax, nrings, both_hemi, has_kappa); }

// ---------------------------------------------------------------------------
// Spin-2 Analysis (Q, U -> E, B, 32-l buffered warp reduction)
// ---------------------------------------------------------------------------
template <typename Real>
__device__ void leg_ana_spin2_impl(
    const Real* __restrict__ qp_re, const Real* __restrict__ qp_im,
    const Real* __restrict__ qm_re, const Real* __restrict__ qm_im,
    const Real* __restrict__ up_re, const Real* __restrict__ up_im,
    const Real* __restrict__ um_re, const Real* __restrict__ um_im,
    const double* __restrict__ x_nh,
    const double* __restrict__ sin_nh,
    const double* __restrict__ log2_sin,
    const double* __restrict__ log2_cm,
    const int* __restrict__ m_off,
    Real* __restrict__ e_re, Real* __restrict__ e_im,
    Real* __restrict__ b_re, Real* __restrict__ b_im,
    int lmax, int nhalf
) {
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const int t0 = blockIdx.y * blockDim.x + tid;
    if (m > lmax) return;

    const int t_last = min((int)((blockIdx.y + 1) * blockDim.x) - 1, nhalf - 1);
    const double mf = (double)m;
    if (m > 0 && (double)lmax * sin_nh[t_last] + 28.0 * sqrt(mf) + 28.0 < mf) return;

    const int lane = tid & 31;
    const int warp = tid >> 5;

    __shared__ double s_a[BLK_L], s_inva[BLK_L];
    __shared__ double s_k0[BLK_L], s_k1[BLK_L], s_k2[BLK_L], s_k4[BLK_L], s_k5[BLK_L];
    __shared__ Real s_er[TILE_A][8], s_ei[TILE_A][8], s_br[TILE_A][8], s_bi[TILE_A][8];

    const int base = m_off[m];
    const int idx_g = m * nhalf + t0;
    Real qpr = 0, qpi = 0, qmr = 0, qmi = 0, upr = 0, upi = 0, umr = 0, umi = 0;
    if (t0 < nhalf) {
        qpr = qp_re[idx_g]; qpi = qp_im[idx_g]; qmr = qm_re[idx_g]; qmi = qm_im[idx_g];
        upr = up_re[idx_g]; upi = up_im[idx_g]; umr = um_re[idx_g]; umi = um_im[idx_g];
    }

    double x = 0.0, inv_s2 = 0.0, x_inv_s2 = 0.0, pe = 0.0, po = 0.0;
    int k = 0;
    const double a1 = sqrt(2.0 * mf + 3.0);
    if (t0 < nhalf) {
        x = x_nh[t0];
        double s = sin_nh[t0];
        inv_s2 = 1.0 / (s * s);
        x_inv_s2 = x * inv_s2;
        double l2 = log2_cm[m] + mf * log2_sin[t0];
        int kf = (l2 > -500.0) ? 0 : (int)ceil(l2 / 500.0);
        double p0 = exp2(l2 - (double)kf * 500.0);
        if (m & 1) p0 = -p0;
        pe = p0;
        po = x * a1 * pe;
        k = kf;
    }

    auto flush_tile = [&](int l_rel_start, int n_buf) {
        __syncthreads();
        if (tid < n_buf) {
            Real er = 0, ei = 0, br = 0, bi = 0;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                er += s_er[tid][w]; ei += s_ei[tid][w];
                br += s_br[tid][w]; bi += s_bi[tid][w];
            }
            int dst = base + l_rel_start + tid;
            if (er != (Real)0) atomicAdd(&e_re[dst], er);
            if (ei != (Real)0 && m > 0) atomicAdd(&e_im[dst], ei);
            if (br != (Real)0) atomicAdd(&b_re[dst], br);
            if (bi != (Real)0 && m > 0) atomicAdd(&b_im[dst], bi);
        }
        __syncthreads();
    };

    auto push_l = [&](int slot, Real mxp, Real xm, int is_even) {
        // E = -X^+ Q - i X^- U  ->  (-i U = +U_im - i U_re)
        // B = -X^+ U + i X^- Q  ->  (+i Q = -Q_im + i Q_re)
        Real qr_e = is_even ? qpr : qmr, qi_e = is_even ? qpi : qmi;
        Real ur_e = is_even ? upr : umr, ui_e = is_even ? upi : umi;
        Real qr_o = is_even ? qmr : qpr, qi_o = is_even ? qmi : qpi;
        Real ur_o = is_even ? umr : upr, ui_o = is_even ? umi : upi;
        Real er = fma_t<Real>(mxp, qr_e,  xm * ui_o);
        Real ei = fma_t<Real>(mxp, qi_e, -xm * ur_o);
        Real br = fma_t<Real>(mxp, ur_e, -xm * qi_o);
        Real bi = fma_t<Real>(mxp, ui_e,  xm * qr_o);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            er += __shfl_down_sync(0xffffffff, er, off);
            ei += __shfl_down_sync(0xffffffff, ei, off);
            br += __shfl_down_sync(0xffffffff, br, off);
            bi += __shfl_down_sync(0xffffffff, bi, off);
        }
        if (lane == 0) {
            s_er[slot][warp] = er; s_ei[slot][warp] = ei;
            s_br[slot][warp] = br; s_bi[slot][warp] = bi;
        }
    };

    auto eval_init = [&](int l, double yc, double yp, double ac, int slot, int is_even) {
        Real mxp = (Real)0, xm = (Real)0;
        if (t0 < nhalf && k == 0 && l >= 2) {
            double ld = (double)l;
            double Nl = rsqrt((ld - 1.0) * ld * (ld + 1.0) * (ld + 2.0));
            double c_prev = (2.0 * ld + 1.0) * ac * yp;
            mxp = -(Real)(Nl * (fma(2.0 * (mf * mf - ld), inv_s2, -ld * (ld - 1.0)) * yc + 2.0 * x_inv_s2 * c_prev));
            xm  =  (Real)(Nl * (2.0 * mf * inv_s2) * (-(ld - 1.0) * x * yc + c_prev));
        }
        push_l(slot, mxp, xm, is_even);
    };

    int init_cnt = 1;
    eval_init(m, pe, 0.0, 0.0, 0, 1);
    if (m + 1 <= lmax) {
        eval_init(m + 1, po, pe, 1.0 / a1, 1, 0);
        init_cnt = 2;
    }
    flush_tile(0, init_cnt);

    double a_prev = 1.0 / a1;
    const int n_steps = max(0, lmax - m - 1);
    const double m2 = mf * mf;

    for (int blk = 0; blk < n_steps; blk += BLK_L) {
        const int cnt = min(BLK_L, n_steps - blk);
        for (int i = tid; i < cnt; i += blockDim.x) {
            double ld = (double)(m + 2 + blk + i);
            double a = sqrt((ld * ld - m2) / ((2.0 * ld - 1.0) * (2.0 * ld + 1.0)));
            double Nl = rsqrt((ld - 1.0) * ld * (ld + 1.0) * (ld + 2.0));
            double c21a = (2.0 * ld + 1.0) * a * Nl;
            s_a[i] = a; s_inva[i] = 1.0 / a;
            s_k0[i] = -Nl * 2.0 * (m2 - ld);
            s_k1[i] =  Nl * ld * (ld - 1.0);
            s_k2[i] = -2.0 * c21a;
            s_k4[i] =  2.0 * mf * c21a;
            s_k5[i] = -2.0 * mf * (ld - 1.0) * Nl;
        }
        __syncthreads();

        for (int sub = 0; sub < cnt; sub += TILE_A) {
            const int n_sub = min(TILE_A, cnt - sub);
            for (int s = 0; s < n_sub; ++s) {
                int i = sub + s;
                double a_cur = s_a[i];
                double inva = s_inva[i];
                int is_even = ((i & 1) == 0);
                if (t0 < nhalf) {
                    if (is_even) pe = fma(x, po, -a_prev * pe) * inva;
                    else         po = fma(x, pe, -a_prev * po) * inva;
                    if (k < 0 && (fabs(pe) > 1.0 || fabs(po) > 1.0)) {
                        pe *= INV_SCALE; po *= INV_SCALE; k += 1;
                    }
                }
                a_prev = a_cur;
                Real mxp = (Real)0, xm = (Real)0;
                if (t0 < nhalf && k == 0) {
                    double yc = is_even ? pe : po;
                    double yp = is_even ? po : pe;
                    mxp = (Real)fma(fma(s_k0[i], inv_s2, s_k1[i]), yc, x_inv_s2 * s_k2[i] * yp);
                    xm  = (Real)(inv_s2 * fma(s_k5[i] * x, yc, s_k4[i] * yp));
                }
                push_l(s, mxp, xm, is_even);
            }
            flush_tile(2 + blk + sub, n_sub);
        }
    }
}

extern "C" __global__ void leg_ana_spin2_f32(
    const float* qpr, const float* qpi, const float* qmr, const float* qmi,
    const float* upr, const float* upi, const float* umr, const float* umi,
    const double* x, const double* s, const double* l2s, const double* l2cm, const int* moff,
    float* er, float* ei, float* br, float* bi, int lmax, int nhalf
) { leg_ana_spin2_impl<float>(qpr, qpi, qmr, qmi, upr, upi, umr, umi, x, s, l2s, l2cm, moff, er, ei, br, bi, lmax, nhalf); }

extern "C" __global__ void leg_ana_spin2_f64(
    const double* qpr, const double* qpi, const double* qmr, const double* qmi,
    const double* upr, const double* upi, const double* umr, const double* umi,
    const double* x, const double* s, const double* l2s, const double* l2cm, const int* moff,
    double* er, double* ei, double* br, double* bi, int lmax, int nhalf
) { leg_ana_spin2_impl<double>(qpr, qpi, qmr, qmi, upr, upi, umr, umi, x, s, l2s, l2cm, moff, er, ei, br, bi, lmax, nhalf); }

// ---------------------------------------------------------------------------
// 12-point ES-windowed sinc interpolation on half-integer uniform grid
// ---------------------------------------------------------------------------
__device__ __forceinline__ void essinc12_weights(float f, float w[12]) {
    const float PI = 3.14159265358979323846f;
    const float BETA = 10.25f;
    const float INV_H = 1.0f / 6.0f;
    float sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < 12; ++i) {
        float d = f - (float)(i - 5);
        float s;
        if (fabsf(d) < 1e-6f) {
            s = 1.0f;
        } else {
            float pd = PI * d;
            s = __sinf(pd) / pd;
        }
        float t = d * INV_H;
        float r2 = fmaxf(1.0f - t * t, 0.0f);
        float val = s * __expf(BETA * (sqrtf(r2) - 1.0f));
        w[i] = val;
        sum += val;
    }
    float inv_sum = 1.0f / sum;
    #pragma unroll
    for (int i = 0; i < 12; ++i) w[i] *= inv_sum;
}

extern "C" __global__ void interp12_kqu_f32(
    const float* __restrict__ map_k,
    const float* __restrict__ map_q,
    const float* __restrict__ map_u,
    const double* __restrict__ theta,
    const double* __restrict__ phi,
    float* __restrict__ out_k,
    float* __restrict__ out_q,
    float* __restrict__ out_u,
    int N, int N_th_full, int j0, int nrings_stored, int nphi, int has_kappa, int has_qu
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    const double PI = 3.14159265358979323846;
    const double TWO_PI = 6.28318530717958647692;
    double th = theta[idx];
    double ph = phi[idx];

    double ut = th * ((double)N_th_full / PI) - 0.5;
    int jt0 = (int)floor(ut);
    float ft = (float)(ut - (double)jt0);

    double up = ph * ((double)nphi / TWO_PI);
    int jp0 = (int)floor(up);
    float fp = (float)(up - (double)jp0);

    float wt[12], wp[12];
    essinc12_weights(ft, wt);
    essinc12_weights(fp, wp);

    const int half_phi = nphi >> 1;
    jp0 = jp0 % nphi;
    if (jp0 < 0) jp0 += nphi;

    float sk = 0.0f, sq = 0.0f, su = 0.0f;
    #pragma unroll
    for (int it = 0; it < 12; ++it) {
        int jt = jt0 + (it - 5);
        int phi_shift = 0;
        if (jt < 0) {
            jt = -1 - jt;
            phi_shift = half_phi;
        } else if (jt >= N_th_full) {
            jt = 2 * N_th_full - 1 - jt;
            phi_shift = half_phi;
        }
        int row = jt - j0;
        const size_t row_off = (size_t)row * (size_t)nphi;
        float rk = 0.0f, rq = 0.0f, ru = 0.0f;
        int kp = jp0 - 5 + phi_shift;
        if (kp < 0) kp += nphi;
        else if (kp >= nphi) kp -= nphi;
        #pragma unroll
        for (int ip = 0; ip < 12; ++ip) {
            int col = kp + ip;
            if (col >= nphi) col -= nphi;
            float w = wp[ip];
            if (has_kappa) rk = fmaf(w, map_k[row_off + col], rk);
            if (has_qu) {
                rq = fmaf(w, map_q[row_off + col], rq);
                ru = fmaf(w, map_u[row_off + col], ru);
            }
        }
        float wti = wt[it];
        if (has_kappa) sk = fmaf(wti, rk, sk);
        if (has_qu) {
            sq = fmaf(wti, rq, sq);
            su = fmaf(wti, ru, su);
        }
    }
    if (has_kappa) out_k[idx] = sk;
    if (has_qu) {
        out_q[idx] = sq;
        out_u[idx] = su;
    }
}
"""


class _NVRTCModule:
    def __init__(self) -> None:
        self.cuda = ctypes.CDLL("libcuda.so.1")
        nvrtc_path = _find_libnvrtc()
        if nvrtc_path is None:
            raise RuntimeError("libnvrtc.so not found")
        nvrtc = ctypes.CDLL(nvrtc_path)
        nvrtc.nvrtcCreateProgram.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        nvrtc.nvrtcCompileProgram.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_char_p),
        ]
        nvrtc.nvrtcGetPTXSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
        nvrtc.nvrtcGetPTX.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        nvrtc.nvrtcGetProgramLogSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
        nvrtc.nvrtcGetProgramLog.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        nvrtc.nvrtcDestroyProgram.argtypes = [ctypes.POINTER(ctypes.c_void_p)]

        self.cuda.cuCtxGetDevice.argtypes = [ctypes.POINTER(ctypes.c_int)]
        self.cuda.cuDeviceGetAttribute.argtypes = [
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int,
            ctypes.c_int,
        ]
        self.cuda.cuModuleLoadData.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p]
        self.cuda.cuModuleGetFunction.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_void_p,
            ctypes.c_char_p,
        ]
        self.cuda.cuLaunchKernel.argtypes = (
            [ctypes.c_void_p]
            + [ctypes.c_uint] * 6
            + [ctypes.c_uint, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
        )
        self.cuda.cuCtxSynchronize.argtypes = []

        # Ensure JAX's primary CUDA context is initialized before querying device.
        _ = jnp.zeros(1).block_until_ready()
        dev, maj, min_ = ctypes.c_int(0), ctypes.c_int(0), ctypes.c_int(0)
        self.cuda.cuCtxGetDevice(ctypes.byref(dev))
        self.cuda.cuDeviceGetAttribute(ctypes.byref(maj), 75, dev.value)
        self.cuda.cuDeviceGetAttribute(ctypes.byref(min_), 76, dev.value)
        arch = f"compute_{maj.value}{min_.value}"

        prog = ctypes.c_void_p()
        rc = nvrtc.nvrtcCreateProgram(
            ctypes.byref(prog), _CUDA_SRC.encode(), b"narcissus_gpu_sht.cu", 0, None, None
        )
        if rc != 0:
            raise RuntimeError(f"nvrtcCreateProgram failed with code {rc}")
        opts = (ctypes.c_char_p * 1)(f"--gpu-architecture={arch}".encode())
        rc = nvrtc.nvrtcCompileProgram(prog, 1, opts)
        if rc != 0:
            log_sz = ctypes.c_size_t()
            nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(log_sz))
            buf = ctypes.create_string_buffer(log_sz.value)
            nvrtc.nvrtcGetProgramLog(prog, buf)
            nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
            raise RuntimeError(f"NVRTC compilation failed ({arch}):\n{buf.value.decode()}")
        ptx_sz = ctypes.c_size_t()
        nvrtc.nvrtcGetPTXSize(prog, ctypes.byref(ptx_sz))
        ptx = ctypes.create_string_buffer(ptx_sz.value)
        nvrtc.nvrtcGetPTX(prog, ptx)
        nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))

        self.mod = ctypes.c_void_p()
        rc = self.cuda.cuModuleLoadData(ctypes.byref(self.mod), ptx)
        if rc != 0:
            raise RuntimeError(f"cuModuleLoadData failed with code {rc}")
        self.kernels: dict[str, ctypes.c_void_p] = {}
        for name in (
            "leg_synth_spin0_f32_b1",
            "leg_synth_spin0_f32_b4",
            "leg_synth_spin0_f64_b1",
            "leg_synth_spin0_f64_b4",
            "leg_ana_spin0_f32_b1",
            "leg_ana_spin0_f32_b4",
            "leg_ana_spin0_f64_b1",
            "leg_ana_spin0_f64_b4",
            "leg_synth_fused_kqu_f32",
            "leg_synth_fused_kqu_f64",
            "leg_ana_spin2_f32",
            "leg_ana_spin2_f64",
            "interp12_kqu_f32",
        ):
            fn = ctypes.c_void_p()
            rc = self.cuda.cuModuleGetFunction(ctypes.byref(fn), self.mod, name.encode())
            if rc != 0:
                raise RuntimeError(f"cuModuleGetFunction({name}) failed with code {rc}")
            self.kernels[name] = fn

    def launch(
        self,
        name: str,
        grid: tuple[int, int, int],
        block: tuple[int, int, int],
        args: list[ctypes._SimpleCData],
    ) -> None:
        arr = (ctypes.c_void_p * len(args))(*[ctypes.addressof(a) for a in args])
        rc = self.cuda.cuLaunchKernel(
            self.kernels[name],
            grid[0],
            grid[1],
            grid[2],
            block[0],
            block[1],
            block[2],
            0,
            None,
            arr,
            None,
        )
        if rc != 0:
            raise RuntimeError(f"cuLaunchKernel({name}) failed with code {rc}")
        self.cuda.cuCtxSynchronize()


@functools.lru_cache(maxsize=1)
def _get_module() -> _NVRTCModule:
    return _NVRTCModule()


def _ptr(a: jax.Array) -> ctypes.c_uint64:
    return ctypes.c_uint64(a.unsafe_buffer_pointer())


@functools.lru_cache(maxsize=32)
def _cached_m_tables(lmax: int) -> tuple[jax.Array, jax.Array]:
    """Return GPU-resident `(log2_cm, m_off)` for `0..lmax`."""
    m_arr = np.arange(lmax + 1, dtype=np.float64)
    log2_cm = np.empty(lmax + 1, dtype=np.float64)
    log2_cm[0] = -0.5 * math.log2(4.0 * math.pi)
    if lmax >= 1:
        log2_cm[1:] = log2_cm[0] + np.cumsum(
            0.5 * np.log2((2.0 * m_arr[1:] + 1.0) / (2.0 * m_arr[1:]))
        )
    m_int = np.arange(lmax + 1, dtype=np.int64)
    m_off = (m_int * (2 * lmax + 3 - m_int) // 2).astype(np.int32)
    with jax.enable_x64():
        return jnp.asarray(log2_cm, dtype=jnp.float64), jnp.asarray(m_off, dtype=jnp.int32)


@functools.lru_cache(maxsize=32)
def _cached_gl_tables(ntheta: int, nphi: int) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Return GPU-resident northern-hemisphere `(x_nh, sin_nh, log2_sin, w_nh)` for GL grid."""
    thetas = ducc0.misc.GL_thetas(ntheta)
    weights = ducc0.misc.GL_weights(ntheta, nphi)
    nhalf = (ntheta + 1) // 2
    x_nh = np.cos(thetas[:nhalf]).astype(np.float64)
    sin_nh = np.sin(thetas[:nhalf]).astype(np.float64)
    log2_sin = np.log2(np.maximum(sin_nh, 1e-300))
    w_nh = weights[:nhalf].astype(np.float64).copy()
    if (ntheta % 2) == 1:
        w_nh[-1] *= 0.5
    with jax.enable_x64():
        return (
            jnp.asarray(x_nh, dtype=jnp.float64),
            jnp.asarray(sin_nh, dtype=jnp.float64),
            jnp.asarray(log2_sin, dtype=jnp.float64),
            jnp.asarray(w_nh, dtype=jnp.float64),
        )


def _gpu_smooth_nphi(n: int) -> int:
    """Smallest even 2^a * 3^b * 5^c >= n (optimal cuFFT radix)."""
    best = 1 << 30
    a = 2
    while a < best:
        b = a
        while b < best:
            c = b
            while c < n:
                c *= 5
            best = min(best, c)
            b *= 3
        a *= 2
    return best


@functools.partial(jax.jit, static_argnames=("ntheta", "nphi", "lmax"))
def _fourier_to_gl_map(fr: jax.Array, fi: jax.Array, *, ntheta: int, nphi: int, lmax: int) -> jax.Array:
    """Convert `(2, lmax+1, nhalf)` north/south Fourier rings to `(ntheta, nphi)` real map."""
    nhalf = (ntheta + 1) // 2
    n_south = ntheta - nhalf
    fn = jax.lax.complex(fr[0], fi[0]).T  # (nhalf, lmax+1)
    if n_south > 0:
        fs = jax.lax.complex(fr[1, :, :n_south], fi[1, :, :n_south])[:, ::-1].T
        fc = jnp.concatenate([fn, fs], axis=0)
    else:
        fc = fn
    pad_m = (nphi // 2 + 1) - (lmax + 1)
    if pad_m > 0:
        fc = jnp.pad(fc, ((0, 0), (0, pad_m)))
    return jnp.fft.irfft(fc, n=nphi, axis=-1, norm="forward")


@functools.partial(jax.jit, static_argnames=("ntheta", "lmax", "use_weights"))
def _gl_map_to_fourier(
    maps_b: jax.Array, w_half: jax.Array, *, ntheta: int, lmax: int, use_weights: bool
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Convert `(B, ntheta, nphi)` real maps to `(B, lmax+1, nhalf)` even/odd Fourier rings."""
    nhalf = (ntheta + 1) // 2
    g = jnp.fft.rfft(maps_b, axis=-1)[:, :, : lmax + 1]  # (B, ntheta, lmax+1)
    gn = g[:, :nhalf, :]
    gs = g[:, ::-1, :][:, :nhalf, :]
    gp = gn + gs
    gm = gn - gs
    if use_weights:
        wf = w_half.astype(maps_b.dtype)[None, :, None]
        gp = gp * wf
        gm = gm * wf
    elif (ntheta % 2) == 1:
        # Adjoint (unweighted): equator appears in both gn and gs, so halve it.
        gp = gp.at[:, nhalf - 1, :].multiply(0.5)
    gp = gp.transpose(0, 2, 1)  # (B, lmax+1, nhalf)
    gm = gm.transpose(0, 2, 1)
    return jnp.asarray(gp.real), jnp.asarray(gp.imag), jnp.asarray(gm.real), jnp.asarray(gm.imag)


def alm2map_gl_spin0_batch_gpu(
    alms_b: jax.Array, *, lmax: int, ntheta: int, nphi: int
) -> tuple[jax.Array, jax.Array]:
    """Run batched (B<=4) spin-0 Legendre synthesis returning `(out_re, out_im)` of shape `(B, 2, lmax+1, nhalf)`."""
    mod = _get_module()
    alms_b = jnp.asarray(alms_b)
    B, nalm = alms_b.shape
    if B < 1 or B > 4:
        raise ValueError(f"Batch size B must be in 1..4, got {B}")
    is_f64 = alms_b.dtype == jnp.complex128
    rdtype = jnp.float64 if is_f64 else jnp.float32
    nhalf = (ntheta + 1) // 2
    x_nh, sin_nh, l2s, _ = _cached_gl_tables(ntheta, nphi)
    l2cm, moff = _cached_m_tables(lmax)

    ar = jnp.asarray(alms_b.real, dtype=rdtype)
    ai = jnp.asarray(alms_b.imag, dtype=rdtype)
    out_re = jnp.empty((B, 2, lmax + 1, nhalf), dtype=rdtype)
    out_im = jnp.empty((B, 2, lmax + 1, nhalf), dtype=rdtype)
    jax.block_until_ready((ar, ai, x_nh, sin_nh, l2s, l2cm, moff, out_re, out_im))

    kname = (
        ("leg_synth_spin0_f64_b1" if B == 1 else "leg_synth_spin0_f64_b4")
        if is_f64
        else ("leg_synth_spin0_f32_b1" if B == 1 else "leg_synth_spin0_f32_b4")
    )
    block = 256
    gy = (nhalf + block - 1) // block
    mod.launch(
        kname,
        (lmax + 1, gy, 1),
        (block, 1, 1),
        [
            _ptr(ar),
            _ptr(ai),
            _ptr(x_nh),
            _ptr(sin_nh),
            _ptr(l2s),
            _ptr(l2cm),
            _ptr(moff),
            _ptr(out_re),
            _ptr(out_im),
            ctypes.c_int(lmax),
            ctypes.c_int(nhalf),
            ctypes.c_int(nalm),
            ctypes.c_int(B),
        ],
    )
    return out_re, out_im


def alm2map_gl_gpu(
    alm: jax.Array, *, lmax: int, spin: int, ntheta: int, nphi: int
) -> jax.Array:
    """Synthesize spin-0 `(nalm,)` or spin-2 `(2, nalm)` `alm` onto a GL `(ntheta, nphi)` grid on GPU."""
    alm = jnp.asarray(alm)
    if spin == 0:
        out_re, out_im = alm2map_gl_spin0_batch_gpu(
            alm[None, :], lmax=lmax, ntheta=ntheta, nphi=nphi
        )
        return _fourier_to_gl_map(out_re[0], out_im[0], ntheta=ntheta, nphi=nphi, lmax=lmax)
    if spin != 2:
        raise ValueError(f"GPU GL SHT supports spin=0 or spin=2, got spin={spin}")

    mod = _get_module()
    is_f64 = alm.dtype == jnp.complex128
    rdtype = jnp.float64 if is_f64 else jnp.float32
    nhalf = (ntheta + 1) // 2
    x_nh, sin_nh, l2s, _ = _cached_gl_tables(ntheta, nphi)
    l2cm, moff = _cached_m_tables(lmax)

    er, ei = jnp.asarray(alm[0].real, dtype=rdtype), jnp.asarray(alm[0].imag, dtype=rdtype)
    br, bi = jnp.asarray(alm[1].real, dtype=rdtype), jnp.asarray(alm[1].imag, dtype=rdtype)
    dummy = jnp.empty(1, dtype=rdtype)
    fqr = jnp.empty((2, lmax + 1, nhalf), dtype=rdtype)
    fqi = jnp.empty((2, lmax + 1, nhalf), dtype=rdtype)
    fur = jnp.empty((2, lmax + 1, nhalf), dtype=rdtype)
    fui = jnp.empty((2, lmax + 1, nhalf), dtype=rdtype)
    jax.block_until_ready((er, ei, br, bi, dummy, x_nh, sin_nh, l2s, l2cm, moff, fqr, fqi, fur, fui))

    kname = "leg_synth_fused_kqu_f64" if is_f64 else "leg_synth_fused_kqu_f32"
    block = 256
    gy = (nhalf + block - 1) // block
    mod.launch(
        kname,
        (lmax + 1, gy, 1),
        (block, 1, 1),
        [
            _ptr(dummy),
            _ptr(dummy),
            _ptr(er),
            _ptr(ei),
            _ptr(br),
            _ptr(bi),
            _ptr(x_nh),
            _ptr(sin_nh),
            _ptr(l2s),
            _ptr(l2cm),
            _ptr(moff),
            _ptr(dummy),
            _ptr(dummy),
            _ptr(fqr),
            _ptr(fqi),
            _ptr(fur),
            _ptr(fui),
            ctypes.c_int(lmax),
            ctypes.c_int(nhalf),
            ctypes.c_int(1),  # both_hemi
            ctypes.c_int(0),  # has_kappa
        ],
    )
    q_map = _fourier_to_gl_map(fqr, fqi, ntheta=ntheta, nphi=nphi, lmax=lmax)
    u_map = _fourier_to_gl_map(fur, fui, ntheta=ntheta, nphi=nphi, lmax=lmax)
    return jnp.stack([q_map, u_map], axis=0)


def map2alm_gl_spin0_batch_gpu(
    maps_b: jax.Array, *, lmax: int, adjoint: bool = False
) -> jax.Array:
    """Exact GL analysis (or adjoint synthesis when `adjoint=True`) of `(B, ntheta, nphi)` maps on GPU."""
    mod = _get_module()
    maps_b = jnp.asarray(maps_b)
    B, ntheta, nphi = maps_b.shape
    is_f64 = maps_b.dtype == jnp.float64
    rdtype = jnp.float64 if is_f64 else jnp.float32
    nalm = (lmax + 1) * (lmax + 2) // 2
    nhalf = (ntheta + 1) // 2
    x_nh, sin_nh, l2s, w_nh = _cached_gl_tables(ntheta, nphi)
    l2cm, moff = _cached_m_tables(lmax)

    out_chunks = []
    block = 256
    gy = (nhalf + block - 1) // block
    for start in range(0, B, 4):
        sub = maps_b[start : start + 4]
        nb = sub.shape[0]
        gpr, gpi, gmr, gmi = _gl_map_to_fourier(
            sub, w_nh, ntheta=ntheta, lmax=lmax, use_weights=not adjoint
        )
        alm_re = jnp.zeros((nb, nalm), dtype=rdtype)
        alm_im = jnp.zeros((nb, nalm), dtype=rdtype)
        jax.block_until_ready((gpr, gpi, gmr, gmi, alm_re, alm_im, x_nh, sin_nh, l2s, l2cm, moff))
        kname = (
            ("leg_ana_spin0_f64_b1" if nb == 1 else "leg_ana_spin0_f64_b4")
            if is_f64
            else ("leg_ana_spin0_f32_b1" if nb == 1 else "leg_ana_spin0_f32_b4")
        )
        mod.launch(
            kname,
            (lmax + 1, gy, 1),
            (block, 1, 1),
            [
                _ptr(gpr),
                _ptr(gpi),
                _ptr(gmr),
                _ptr(gmi),
                _ptr(x_nh),
                _ptr(sin_nh),
                _ptr(l2s),
                _ptr(l2cm),
                _ptr(moff),
                _ptr(alm_re),
                _ptr(alm_im),
                ctypes.c_int(lmax),
                ctypes.c_int(nhalf),
                ctypes.c_int(nalm),
                ctypes.c_int(nb),
            ],
        )
        alm_c = jax.lax.complex(alm_re, alm_im)
        out_chunks.append(alm_c)
    return jnp.concatenate(out_chunks, axis=0)


def map2alm_gl_gpu(m: jax.Array, *, lmax: int, spin: int, adjoint: bool = False) -> jax.Array:
    """Exact GL analysis (or adjoint synthesis when `adjoint=True`) for spin-0 `(ntheta, nphi)` or spin-2 `(2, ntheta, nphi)`."""
    m = jnp.asarray(m)
    if spin == 0:
        return map2alm_gl_spin0_batch_gpu(m[None, :, :], lmax=lmax, adjoint=adjoint)[0]
    if spin != 2:
        raise ValueError(f"GPU GL SHT supports spin=0 or spin=2, got spin={spin}")

    mod = _get_module()
    _, ntheta, nphi = m.shape
    is_f64 = m.dtype == jnp.float64
    rdtype = jnp.float64 if is_f64 else jnp.float32
    nalm = (lmax + 1) * (lmax + 2) // 2
    nhalf = (ntheta + 1) // 2
    x_nh, sin_nh, l2s, w_nh = _cached_gl_tables(ntheta, nphi)
    l2cm, moff = _cached_m_tables(lmax)

    qpr, qpi, qmr, qmi = _gl_map_to_fourier(
        m[0:1], w_nh, ntheta=ntheta, lmax=lmax, use_weights=not adjoint
    )
    upr, upi, umr, umi = _gl_map_to_fourier(
        m[1:2], w_nh, ntheta=ntheta, lmax=lmax, use_weights=not adjoint
    )
    e_re = jnp.zeros(nalm, dtype=rdtype)
    e_im = jnp.zeros(nalm, dtype=rdtype)
    b_re = jnp.zeros(nalm, dtype=rdtype)
    b_im = jnp.zeros(nalm, dtype=rdtype)
    jax.block_until_ready(
        (qpr, qpi, qmr, qmi, upr, upi, umr, umi, e_re, e_im, b_re, b_im, x_nh, sin_nh, l2s, l2cm, moff)
    )
    kname = "leg_ana_spin2_f64" if is_f64 else "leg_ana_spin2_f32"
    block = 256
    gy = (nhalf + block - 1) // block
    mod.launch(
        kname,
        (lmax + 1, gy, 1),
        (block, 1, 1),
        [
            _ptr(qpr),
            _ptr(qpi),
            _ptr(qmr),
            _ptr(qmi),
            _ptr(upr),
            _ptr(upi),
            _ptr(umr),
            _ptr(umi),
            _ptr(x_nh),
            _ptr(sin_nh),
            _ptr(l2s),
            _ptr(l2cm),
            _ptr(moff),
            _ptr(e_re),
            _ptr(e_im),
            _ptr(b_re),
            _ptr(b_im),
            ctypes.c_int(lmax),
            ctypes.c_int(nhalf),
        ],
    )
    eb = jnp.stack([jax.lax.complex(e_re, e_im), jax.lax.complex(b_re, b_im)], axis=0)
    return eb


@functools.partial(jax.jit, static_argnames=("nphi", "lmax"))
def _band_irfft(fc_re: jax.Array, fc_im: jax.Array, *, nphi: int, lmax: int) -> jax.Array:
    """Convert `(lmax+1, nrings)` Fourier band to `(nrings, nphi)` real map."""
    fc = jax.lax.complex(fc_re, fc_im).T
    pad_m = (nphi // 2 + 1) - (lmax + 1)
    if pad_m > 0:
        fc = jnp.pad(fc, ((0, 0), (0, pad_m)))
    return jnp.fft.irfft(fc, n=nphi, axis=-1, norm="forward")


@jax.jit
def _deg_to_rad_th_ph_gpu(ra_deg: jax.Array, dec_deg: jax.Array) -> tuple[jax.Array, jax.Array]:
    th = jnp.deg2rad(jnp.asarray(90.0, dtype=jnp.float64) - dec_deg.astype(jnp.float64))
    ph = jnp.deg2rad(jnp.mod(ra_deg.astype(jnp.float64), 360.0))
    return th, ph


def synthesis_points_kqu_gpu(
    kappa_alm: jax.Array | None,
    shear_alm: jax.Array | None,
    ra_deg: np.ndarray | jax.Array,
    dec_deg: np.ndarray | jax.Array,
    *,
    lmax: int,
) -> tuple[jax.Array | None, jax.Array | None, jax.Array | None]:
    """Evaluate spin-0 `kappa_alm` and/or spin-2 `shear_alm` at arbitrary `(ra_deg, dec_deg)` on GPU.

    Synthesizes on a footprint-restricted half-integer uniform `(theta, phi)` grid
    at ~2.3x Nyquist oversampling using the fused spin-0+spin-2 NVRTC kernel, then
    interpolates with a 12-point ES-windowed sinc stencil in FP64 coordinates
    (`rel_err <= 1e-5` vs `ducc0.sht.synthesis_general`, including right up to the poles).
    """
    if kappa_alm is None and shear_alm is None:
        raise ValueError("Provide at least one of kappa_alm or shear_alm")
    n_pts = int(np.shape(ra_deg)[0])
    if n_pts == 0:
        empty = jnp.empty(0, dtype=jnp.float32)
        return (
            empty if kappa_alm is not None else None,
            empty if shear_alm is not None else None,
            empty if shear_alm is not None else None,
        )

    on_gpu = isinstance(ra_deg, jax.Array) and isinstance(dec_deg, jax.Array)
    if on_gpu:
        with jax.enable_x64():
            th_gpu, ph_gpu = _deg_to_rad_th_ph_gpu(ra_deg, dec_deg)
        th_min = float(jnp.min(th_gpu))
        th_max = float(jnp.max(th_gpu))
        th_np = ph_np = None
    else:
        ra_np = np.asarray(ra_deg, dtype=np.float64)
        dec_np = np.asarray(dec_deg, dtype=np.float64)
        th_min = math.radians(max(0.0, 90.0 - float(np.max(dec_np))))
        th_max = math.radians(min(180.0, 90.0 - float(np.min(dec_np))))
        th_gpu = ph_gpu = None
        th_np, ph_np = ra_np, dec_np  # convert to radians on GPU per chunk!

    # Half-integer uniform grid: theta_j = (j + 0.5) * pi / N_th_full, N_th_full even
    n_th_full = max(32, 2 * math.ceil(1.15 * max(lmax, 8)))
    nphi = _gpu_smooth_nphi(max(32, math.ceil(4.6 * max(lmax, 8))))
    dtheta = math.pi / n_th_full

    j_min = max(0, math.floor(th_min / dtheta - 0.5) - 8)
    j_max = min(n_th_full - 1, math.floor(th_max / dtheta - 0.5) + 9)
    half_th = n_th_full // 2

    # Choose optimal northern/symmetric synthesis band covering [j_min..j_max]
    if j_max < half_th:
        # Pure northern hemisphere (e.g. UNIONS): synthesize ONLY [j_min..j_max], 1 hemisphere!
        synth_j0, synth_j1 = j_min, j_max
        both_hemi = 0
        j0_stored = j_min
        nrings_stored = j_max - j_min + 1
    elif j_min >= half_th:
        # Pure southern hemisphere: mirror to north, synthesize ONLY those rings with both_hemi=1
        synth_j0 = n_th_full - 1 - j_max
        synth_j1 = n_th_full - 1 - j_min
        both_hemi = 1
        j0_stored = j_min
        nrings_stored = j_max - j_min + 1
    else:
        # Spans equator: symmetric northern union covers both hemispheres with equator symmetry!
        synth_j0 = min(j_min, n_th_full - 1 - j_max)
        synth_j1 = half_th - 1
        both_hemi = 1
        j0_stored = synth_j0
        nrings_stored = n_th_full - 2 * synth_j0

    nrings_synth = synth_j1 - synth_j0 + 1
    thetas = (np.arange(synth_j0, synth_j1 + 1, dtype=np.float64) + 0.5) * dtheta
    with jax.enable_x64():
        x_j = jnp.asarray(np.cos(thetas), dtype=jnp.float64)
        s_j = jnp.asarray(np.sin(thetas), dtype=jnp.float64)
        l2s_j = jnp.asarray(np.log2(np.maximum(np.sin(thetas), 1e-300)), dtype=jnp.float64)
    l2cm_j, moff_j = _cached_m_tables(lmax)

    has_kappa = 1 if kappa_alm is not None else 0
    has_qu = 1 if shear_alm is not None else 0
    dummy = jnp.empty(1, dtype=jnp.float32)

    mod = _get_module()
    block = 256
    gy = (nrings_synth + block - 1) // block
    n_hemi = 2 if both_hemi else 1

    if has_qu:
        sh = jnp.asarray(shear_alm, dtype=jnp.complex64)
        er_j, ei_j = jnp.asarray(sh[0].real), jnp.asarray(sh[0].imag)
        br_j, bi_j = jnp.asarray(sh[1].real), jnp.asarray(sh[1].imag)
        fqr = jnp.empty((n_hemi, lmax + 1, nrings_synth), dtype=jnp.float32)
        fqi = jnp.empty((n_hemi, lmax + 1, nrings_synth), dtype=jnp.float32)
        fur = jnp.empty((n_hemi, lmax + 1, nrings_synth), dtype=jnp.float32)
        fui = jnp.empty((n_hemi, lmax + 1, nrings_synth), dtype=jnp.float32)
        if has_kappa:
            kp = jnp.asarray(kappa_alm, dtype=jnp.complex64)
            kr_j, ki_j = jnp.asarray(kp.real), jnp.asarray(kp.imag)
            fkr = jnp.empty((n_hemi, lmax + 1, nrings_synth), dtype=jnp.float32)
            fki = jnp.empty((n_hemi, lmax + 1, nrings_synth), dtype=jnp.float32)
        else:
            kr_j = ki_j = fkr = fki = dummy
        jax.block_until_ready(
            (kr_j, ki_j, er_j, ei_j, br_j, bi_j, x_j, s_j, l2s_j, l2cm_j, moff_j, fkr, fki, fqr, fqi, fur, fui)
        )
        mod.launch(
            "leg_synth_fused_kqu_f32",
            (lmax + 1, gy, 1),
            (block, 1, 1),
            [
                _ptr(kr_j), _ptr(ki_j), _ptr(er_j), _ptr(ei_j), _ptr(br_j), _ptr(bi_j),
                _ptr(x_j), _ptr(s_j), _ptr(l2s_j), _ptr(l2cm_j), _ptr(moff_j),
                _ptr(fkr), _ptr(fki), _ptr(fqr), _ptr(fqi), _ptr(fur), _ptr(fui),
                ctypes.c_int(lmax), ctypes.c_int(nrings_synth), ctypes.c_int(both_hemi), ctypes.c_int(has_kappa),
            ],
        )
    else:
        # Pure spin-0 point synthesis (e.g. lens density field / kappa only)
        kp = jnp.asarray(kappa_alm, dtype=jnp.complex64)
        kr_j, ki_j = jnp.asarray(kp.real), jnp.asarray(kp.imag)
        nalm = kp.shape[0]
        fkr = jnp.empty((2, lmax + 1, nrings_synth), dtype=jnp.float32)
        fki = jnp.empty((2, lmax + 1, nrings_synth), dtype=jnp.float32)
        jax.block_until_ready((kr_j, ki_j, x_j, s_j, l2s_j, l2cm_j, moff_j, fkr, fki))
        mod.launch(
            "leg_synth_spin0_f32_b1",
            (lmax + 1, gy, 1),
            (block, 1, 1),
            [
                _ptr(kr_j), _ptr(ki_j), _ptr(x_j), _ptr(s_j), _ptr(l2s_j), _ptr(l2cm_j), _ptr(moff_j),
                _ptr(fkr), _ptr(fki),
                ctypes.c_int(lmax), ctypes.c_int(nrings_synth), ctypes.c_int(nalm), ctypes.c_int(1),
            ],
        )
        fqr = fqi = fur = fui = dummy

    def _assemble_band(fr: jax.Array, fi: jax.Array) -> jax.Array:
        if j_max < half_th:
            return _band_irfft(fr[0], fi[0], nphi=nphi, lmax=lmax)
        if j_min >= half_th:
            return _band_irfft(fr[1, :, ::-1], fi[1, :, ::-1], nphi=nphi, lmax=lmax)
        mn = _band_irfft(fr[0], fi[0], nphi=nphi, lmax=lmax)
        ms = _band_irfft(fr[1, :, ::-1], fi[1, :, ::-1], nphi=nphi, lmax=lmax)
        return jnp.concatenate([mn, ms], axis=0)

    mk = _assemble_band(fkr, fki) if has_kappa else dummy
    mq = _assemble_band(fqr, fqi) if has_qu else dummy
    mu = _assemble_band(fur, fui) if has_qu else dummy
    del fkr, fki, fqr, fqi, fur, fui

    # Chunk point interpolation to keep coordinate/output VRAM bounded even for 200M+ galaxies
    chunk_pts = 32_000_000
    out_k_parts: list[jax.Array] = []
    out_q_parts: list[jax.Array] = []
    out_u_parts: list[jax.Array] = []
    for lo in range(0, n_pts, chunk_pts):
        hi = min(lo + chunk_pts, n_pts)
        nc = hi - lo
        if on_gpu:
            assert th_gpu is not None and ph_gpu is not None
            th_c = th_gpu[lo:hi]
            ph_c = ph_gpu[lo:hi]
        else:
            assert th_np is not None and ph_np is not None
            with jax.enable_x64():
                th_c, ph_c = _deg_to_rad_th_ph_gpu(
                    jnp.asarray(th_np[lo:hi], dtype=jnp.float64),
                    jnp.asarray(ph_np[lo:hi], dtype=jnp.float64),
                )
        ok_c = jnp.empty(nc, dtype=jnp.float32) if has_kappa else dummy
        oq_c = jnp.empty(nc, dtype=jnp.float32) if has_qu else dummy
        ou_c = jnp.empty(nc, dtype=jnp.float32) if has_qu else dummy
        jax.block_until_ready((mk, mq, mu, th_c, ph_c, ok_c, oq_c, ou_c))
        mod.launch(
            "interp12_kqu_f32",
            ((nc + 255) // 256, 1, 1),
            (256, 1, 1),
            [
                _ptr(mk), _ptr(mq), _ptr(mu), _ptr(th_c), _ptr(ph_c),
                _ptr(ok_c), _ptr(oq_c), _ptr(ou_c),
                ctypes.c_int(nc), ctypes.c_int(n_th_full), ctypes.c_int(j0_stored),
                ctypes.c_int(nrings_stored), ctypes.c_int(nphi),
                ctypes.c_int(has_kappa), ctypes.c_int(has_qu),
            ],
        )
        if has_kappa:
            out_k_parts.append(ok_c)
        if has_qu:
            out_q_parts.append(oq_c)
            out_u_parts.append(ou_c)

    out_k = (out_k_parts[0] if len(out_k_parts) == 1 else jnp.concatenate(out_k_parts)) if has_kappa else None
    out_q = (out_q_parts[0] if len(out_q_parts) == 1 else jnp.concatenate(out_q_parts)) if has_qu else None
    out_u = (out_u_parts[0] if len(out_u_parts) == 1 else jnp.concatenate(out_u_parts)) if has_qu else None
    return out_k, out_q, out_u
