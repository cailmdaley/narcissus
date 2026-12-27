"""Chunked, memory-safe catalogue-based pseudo-Cl estimator using ducc0 + NaMaster.

Accumulates exact continuous-position spin-2 field alms, mask alms, and shot-noise terms
chunk-by-chunk (keeping peak RAM well below 1 GB even for 140M galaxies), with zero
HEALPix pixel-window bias. Supports exact leave-one-out sky jackknife by subtracting
per-region alms without re-running the galaxy spherical harmonic transform.

Sign convention: DES Y6 catalogue shear (g1, g2) maps to HEALPix/NaMaster (Q, U) = (-g1, +g2).
"""
import ducc0
import healpy as hp
import numpy as np
import pymaster as nmt


class CatalogAccumulator:
    """Linearly accumulates exact catalogue-based spin-2 alms, mask alms, and shot-noise sums."""

    def __init__(self, lmax=2048, nthreads=2):
        self.lmax = int(lmax)
        self.nthreads = int(nthreads)
        self.nalm = hp.Alm.getsize(self.lmax)
        self.alm = np.zeros((2, self.nalm), dtype=np.complex128)
        self.alm_mask = np.zeros(self.nalm, dtype=np.complex128)
        self.Nw = 0.0
        self.Nf = 0.0
        self.n_gal = 0
        self.w_sum = 0.0

    def add_chunk(self, ra, dec, w, g1, g2, sub_chunk=10_000_000, compute_mask=True):
        """Add galaxies in memory-safe sub-chunks (10M ~ 0.4 GB RAM)."""
        n = len(ra)
        if n == 0:
            return
        for start in range(0, n, sub_chunk):
            end = min(n, start + sub_chunk)
            m = end - start
            loc = np.empty((m, 2), dtype=np.float64)
            loc[:, 0] = np.radians(90.0 - np.asarray(dec[start:end], dtype=np.float64))
            loc[:, 1] = np.radians(np.asarray(ra[start:end], dtype=np.float64))
            w_c = np.asarray(w[start:end], dtype=np.float64)
            g1_c = np.asarray(g1[start:end], dtype=np.float64)
            g2_c = np.asarray(g2[start:end], dtype=np.float64)

            val = np.empty((2, m), dtype=np.float64)
            val[0] = -w_c * g1_c
            val[1] = w_c * g2_c
            self.alm += ducc0.sht.adjoint_synthesis_general(
                map=val, spin=2, lmax=self.lmax, loc=loc, nthreads=self.nthreads, epsilon=1e-5
            )
            del val
            if compute_mask:
                self.alm_mask += ducc0.sht.adjoint_synthesis_general(
                    map=w_c[None, :], spin=0, lmax=self.lmax, loc=loc, nthreads=self.nthreads, epsilon=1e-5
                )[0]
                self.Nw += float(np.sum(w_c * w_c)) / (4.0 * np.pi)
            self.Nf += 0.5 * float(np.sum(w_c * w_c * (g1_c * g1_c + g2_c * g2_c))) / (4.0 * np.pi)
            self.n_gal += m
            self.w_sum += float(np.sum(w_c))
            del loc, w_c, g1_c, g2_c

    def add_accumulator(self, other, sign=1.0):
        """Add or subtract another CatalogAccumulator (e.g. for leave-one-out jackknife)."""
        assert self.lmax == other.lmax
        self.alm += sign * other.alm
        self.alm_mask += sign * other.alm_mask
        self.Nw += sign * other.Nw
        self.Nf += sign * other.Nf
        self.n_gal += int(sign) * other.n_gal
        self.w_sum += sign * other.w_sum

    def build_workspace(self, bn):
        """Construct the exact NaMaster NmtWorkspace from the accumulated mask alms and Nw."""
        pcl_mask = hp.alm2cl(self.alm_mask, lmax=self.lmax) - self.Nw
        beam = np.ones(self.lmax + 1, dtype=np.float64)
        wsp = nmt.NmtWorkspace()
        wsp.wsp = nmt.nmtlib.comp_coupling_matrix(
            2,
            2,
            int(self.lmax),
            int(self.lmax),
            0,
            0,
            0,
            0,
            0,
            0.0,
            beam,
            beam,
            pcl_mask.flatten(),
            bn.bin,
            0,
            -1,
            -1,
            -1,
        )
        wsp.has_unbinned = True
        return wsp

    def coupled_cl(self):
        """Return shot-noise-subtracted coupled [EE, EB, BE, BB] pseudo-Cl up to lmax."""
        c_ee = hp.alm2cl(self.alm[0], lmax=self.lmax) - self.Nf
        c_eb = hp.alm2cl(self.alm[0], self.alm[1], lmax=self.lmax)
        c_bb = hp.alm2cl(self.alm[1], lmax=self.lmax) - self.Nf
        return np.array([c_ee, c_eb, c_eb, c_bb])

    def decouple(self, wsp):
        """Return decoupled bandpowers [EE, EB, BE, BB] using workspace wsp."""
        return wsp.decouple_cell(self.coupled_cl())


def make_linear_bins(lmax=2048, ell_min=2, dell=100):
    """Yamamoto+25-style linear binning: [2, 102), [102, 202), ..., up to lmax."""
    n_bins = (lmax - ell_min + 1) // dell
    ells = np.arange(ell_min, ell_min + n_bins * dell, dtype=int)
    bpws = (ells - ell_min) // dell
    return nmt.NmtBin(ells=ells, bpws=bpws, lmax=lmax)


def band_mean(cl, cov, mask):
    """Inverse-variance (full covariance) weighted mean over selected multipole bands."""
    c = cl[mask]
    C = cov[np.ix_(mask, mask)]
    Ci = np.linalg.inv(C)
    ones = np.ones(c.size)
    denom = float(ones @ Ci @ ones)
    mu = float((ones @ Ci @ c) / denom)
    err = float(np.sqrt(1.0 / denom))
    return mu, err
