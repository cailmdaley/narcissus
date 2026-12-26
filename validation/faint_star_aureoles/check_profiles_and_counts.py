"""Check Gaia DR3 + Euclid Q1 faint star counts (17.5 < r <= 21.5) and compare MegaCam vs Narcissus PSF wings."""
from __future__ import annotations

import sys
import numpy as np
import pyarrow.parquet as pq
import galsim

# Pure-numpy copy of src/narcissus/images/bright_stars.py (19 UNIONS r-band exposures)
UNIT = 1e-8
HALO_SLOPE = 2.39
SHELF, SHELF_SCALE = 1.15, 560.0
DISC, DISC_RADIUS = 1.0, 265.0
SPIKE, SPIKE_SLOPE, SPIKE_SCALE = 580.0, 1.36, 128.0
SPIKE_WIDTH, SPIKE_SPREAD = 2.82, 0.015
JOIN = (22.0, 32.0)
SPIKE_START = (9.0, 16.0)
HALOS = (6.7, 9.1, 10.9, 10.9, 11.1, 11.2, 11.4, 11.6, 11.6, 17.4, 17.7, 18.9, 21.4, 22.5, 24.8, 26.0, 26.5, 29.5, 30.9)

def _step(r, lo, hi):
    w = np.clip((r - lo) / (hi - lo), 0.0, 1.0)
    return w * w * (3.0 - 2.0 * w)

def _smooth(r, wing, halo):
    r = np.maximum(r, 1.0)
    return wing * (r / 30.0) ** (-11.0 / 3.0) + halo * (r / 60.0) ** (-HALO_SLOPE) + SHELF * np.exp(-r / SHELF_SCALE)

def _spike(along, across):
    along = np.maximum(np.abs(along), 1.0)
    width = SPIKE_WIDTH + SPIKE_SPREAD * along
    line = SPIKE * (along / 100.0) ** (-SPIKE_SLOPE) / (1.0 + (along / SPIKE_SCALE) ** 2)
    return line * 2.0 / (np.pi * width) / (1.0 + (across / width) ** 2) ** 2

def wing_of(psf_light, halo):
    return max(psf_light - float(_smooth(30.0, 0.0, halo)) - DISC, 0.0)

PIX = 0.187  # arcsec / pixel (CFHT MegaCam)

def check_star_counts():
    # Exact 10 deg^2 Gaia DR3 counts in (17.5, 18.0]
    for label, fn in [("high|b| (+68 deg)", "unions_highb_10deg2.parquet"),
                      ("low|b| (+34 deg)", "unions_lowb_10deg2.parquet")]:
        t = pq.read_table(f"/Users/cm280186/data/public/gaia/dr3/{fn}")
        g = t["phot_g_mean_mag"].to_numpy()
        n_175_180 = np.sum((g > 17.5) & (g <= 18.0))
        print(f"{label}: N(17.5 < G <= 18.0) in 10 deg^2 = {n_175_180} ({n_175_180/10.0:.1f} deg^-2 / 0.5 mag)")

    # Luminosity function shape from lsx_stars_hiding_patches.parquet (Gaia DR3 to G~21)
    t_all = pq.read_table(
        "/Users/cm280186/data/public/gaia/dr3/lsx_stars_hiding_patches.parquet",
        columns=["b", "phot_g_mean_mag", "bp_rp"],
    )
    g_all = t_all["phot_g_mean_mag"].to_numpy()
    b_all = np.abs(t_all["b"].to_numpy())
    bins = [(17.5, 18.0), (18.0, 18.5), (18.5, 19.0), (19.0, 19.5), (19.5, 20.0), (20.0, 20.5)]
    for label, bmask, anchor_10deg2 in [
        ("high|b| (>60 deg)", b_all > 60.0, 1196.0 / 10.0),
        ("low|b| (30-40 deg)", (b_all >= 30.0) & (b_all <= 40.0), 4689.0 / 10.0),
    ]:
        n0 = np.sum(bmask & (g_all > 17.5) & (g_all <= 18.0))
        print(f"\nGaia DR3 LF anchored to {label} ({anchor_10deg2:.1f} deg^-2 in 17.5-18.0):")
        tot = 0.0
        for lo, hi in bins:
            n = np.sum(bmask & (g_all > lo) & (g_all <= hi))
            dens = anchor_10deg2 * (n / n0)
            tot += dens
            print(f"  G in ({lo:4.1f}, {hi:4.1f}]: ratio={n/n0:5.3f}, density={dens:7.1f} deg^-2")
        print(f"  Total (17.5, 20.5]: {tot:.1f} deg^-2  ({tot/3600.0:.4f} arcmin^-2)")

    # Cross-check with Euclid Q1 EDF-N r-band stars (complete to r=22)
    t_q1 = pq.read_table(
        "/Users/cm280186/data/public/euclid/q1/edfn_mer_ugrizYJH.parquet",
        columns=["ra", "dec", "point_like_prob", "fr"],
    )
    plp = t_q1["point_like_prob"].to_numpy()
    fr = t_q1["fr"].to_numpy()
    rmag = np.where(fr > 0, 23.9 - 2.5 * np.log10(np.maximum(fr, 1e-12)), 99.0)
    n0_q1 = np.sum((plp > 0.8) & (rmag > 17.5) & (rmag <= 18.0))
    print(f"\nEuclid Q1 EDF-N stars (plp > 0.8) r-band LF ratios (n0={n0_q1} in 17.5-18.0):")
    for lo, hi in bins + [(20.5, 21.0), (21.0, 21.5)]:
        n = np.sum((plp > 0.8) & (rmag > lo) & (rmag <= hi))
        print(f"  r in ({lo:4.1f}, {hi:4.1f}]: N={n:4d}, ratio={n/n0_q1:5.3f}")

def check_psf_profiles():
    fwhm = 0.70
    beta = 3.4
    moffat = galsim.Moffat(beta=beta, fwhm=fwhm)
    # Moffat surface brightness per pixel at r_pix
    # Normalize via galsim drawImage on a large 201x201 grid
    im = moffat.drawImage(nx=201, ny=201, scale=PIX, method="no_pixel").array
    im /= im.sum()
    cy, cx = 100, 100
    psf_at_30 = im[cy, cx + 30] / UNIT  # in 1e-8 / pix
    halo_med = float(np.median(HALOS))  # 17.7
    halo_p90 = float(np.percentile(HALOS, 90))
    w_med = wing_of(psf_at_30, halo_med)
    print(f"\nMoffat (FWHM={fwhm}\", beta={beta}) at 30 px (5.61\"): {psf_at_30:.2f} x 1e-8/pix")
    print(f"bright_stars.py: median halo={halo_med}, p90 halo={halo_p90}, wing_of(psf_30, med)={w_med:.2f}")

    # Also check what Moffat beta=3.0 (used in Run 4) gives at 30 px
    m3 = galsim.Moffat(beta=3.0, fwhm=fwhm).drawImage(nx=201, ny=201, scale=PIX, method="no_pixel").array
    m3 /= m3.sum()
    print(f"Moffat (FWHM={fwhm}\", beta=3.0) at 30 px (5.61\"): {m3[cy, cx+30]/UNIT:.2f} x 1e-8/pix")

    print("\nSurface brightness [1e-8 of flux per pixel] vs theta [arcsec]:")
    print(f"{'theta_as':>7} {'r_px':>6} {'Mof3.4':>10} {'Mof3.0':>10} {'EmpSm':>10} {'EmpSpk0':>10} {'Rac2.3':>10} {'Dusty2.0':>10}")
    for th in [1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 15.0]:
        r_px = th / PIX
        ir = int(round(r_px))
        m34_v = im[cy, cx + ir] / UNIT
        m30_v = m3[cy, cx + ir] / UNIT
        # Empirical bright_stars.py (smooth + spike at phi=0)
        # Inside JOIN=(22,32), blend Moffat -> smooth; spikes turn on at SPIKE_START=(9,16)
        sl_sm = m34_v * (1 - _step(r_px, *JOIN)) + _smooth(r_px, max(w_med, 20.0), halo_med) * _step(r_px, *JOIN)
        sl_sp = sl_sm + _spike(r_px, 0.0) * _step(r_px, *SPIKE_START)
        # Racine/Sandin/Duc fiducial: A10 = 2e-5 arcsec^-2, beta=2.3 -> per pixel = A10 * PIX^2
        rac_v = (2.0e-5 * (th / 10.0) ** (-2.3)) * (PIX ** 2) / UNIT
        dus_v = (6.0e-5 * (th / 10.0) ** (-2.0)) * (PIX ** 2) / UNIT
        print(f"{th:7.1f} {r_px:6.1f} {m34_v:10.1f} {m30_v:10.1f} {sl_sm:10.1f} {sl_sp:10.1f} {rac_v:10.1f} {dus_v:10.1f}")

if __name__ == "__main__":
    check_star_counts()
    check_psf_profiles()
