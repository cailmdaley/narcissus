"""How much scatter per shape component survives averaging the four draws.

    pairing_scatter.py TRUTH.npz OUT/every_star

Prints the scatter of calibrated shapes for one draw, for each pair of draws and for all four, with the
galaxies matched across draws, and the leftover variance that selection adds when they are not."""
import sys

import h5py
import numpy as np
from scipy.spatial import cKDTree

from truth import ARMS, tangent_plane


def snr_of(c):
    """S/N as the survey's catalogs define and cut it: flux over its error.

    ShapePipe scales the error by the chi2 of the fit, so this is about 1.4 to 1.6 times `NGMIX_SNR`, differently in each field."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return c["NGMIX_FLUX_NOSHEAR"] / c["NGMIX_FLUX_ERR_NOSHEAR"]


def size_of(c):
    with np.errstate(divide="ignore", invalid="ignore"):
        return c["NGMIX_T_NOSHEAR"] / c["NGMIX_T_PSF_RECONV_NOSHEAR"]


def read_arm(out, arm, truth, r_match=1.0, mag_match=25.5):
    """Selected objects of one arm: catalog columns, response-corrected shapes, matched input galaxy, row in `catalog`."""
    with h5py.File(f"{out}/catalog.h5") as h:
        c = {k: v[:] for k, v in h[f"{arm}/catalog"].items()}
    angle = ARMS[arm][0]
    bright = np.flatnonzero(truth["gal_MAG"] < mag_match)
    x, y = tangent_plane(*truth["centre"]).all_world2pix(np.stack([c["XWIN_WORLD"], c["YWIN_WORLD"]], 1), 0).T * 3600
    xt, yt = truth[f"gal_X{angle}"][bright], truth[f"gal_Y{angle}"][bright]
    d, i = cKDTree(np.c_[xt, yt]).query(np.c_[x, y])
    star, _ = cKDTree(np.c_[truth["star_X"], truth["star_Y"]]).query(np.c_[x, y])
    size, snr = size_of(c), snr_of(c)
    ok = (c["FLAGS"] <= 2) & (c["NGMIX_MCAL_FLAGS"] == 0) & (snr > 10) & (snr < 500)
    ok &= (size > 0.4) & (size < 9) & (d < r_match) & (star > 1.0)
    c = {k: v[ok] for k, v in c.items()}
    c["row"] = np.flatnonzero(ok)
    c["id"] = bright[i[ok]]
    c["response"] = np.array([(c["NGMIX_G1_1P"] - c["NGMIX_G1_1M"]).mean(), (c["NGMIX_G2_2P"] - c["NGMIX_G2_2M"]).mean()]) / 0.02
    c["e"] = np.stack([c["NGMIX_G1_NOSHEAR"], c["NGMIX_G2_NOSHEAR"]], 1) / c["response"]
    c["psf_e"] = np.stack([c["NGMIX_G1_PSF_ORIG_NOSHEAR"], c["NGMIX_G2_PSF_ORIG_NOSHEAR"]], 1)
    return c


def robust(v):
    return 1.4826 * np.median(np.abs(v - np.median(v, 0)), 0)


if __name__ == "__main__":
    truth = dict(np.load(sys.argv[1]))
    arms = {a: read_arm(sys.argv[2], a, truth) for a in ARMS}
    first = {}
    for a, c in arms.items():
        ids, i = np.unique(c["id"], return_index=True)
        first[a] = (ids, i)
        print(a, "selected", len(c["id"]), "response", c["response"].round(4), "scatter", c["e"].std(0).round(4))
    common = sorted(set.intersection(*(set(v[0]) for v in first.values())))
    e = {a: arms[a]["e"][first[a][1][np.searchsorted(first[a][0], common)]] for a in ARMS}
    psf = np.mean([arms[a]["psf_e"][first[a][1][np.searchsorted(first[a][0], common)]] for a in ARMS], 0)
    print(len(common), "galaxies selected in all four draws")
    show = lambda name, v: print(f"{name:32s} std {v.std(0).round(4)}  robust {robust(v).round(4)}")
    show("one draw", e["r0p"])
    show("turned pair (r0p, r9p)", (e["r0p"] + e["r9p"]) / 2)
    show("noise pair (r0p, r0m), halved diff", (e["r0p"] - e["r0m"]) / 2)
    four = sum(e.values()) / 4
    show("all four", four)
    mag, snr = truth["gal_MAG"][common], snr_of(arms["r0p"])[first["r0p"][1][np.searchsorted(first["r0p"][0], common)]]
    for lo, hi in ((10, 15), (15, 25), (25, 50), (50, 500)):
        m = (snr >= lo) & (snr < hi)
        show(f"  all four, S/N {lo}-{hi} ({m.mean():.2f})", four[m])
    groups = truth["gal_GROUP_SIZE"][common] > 1
    show(f"  all four, alone ({(~groups).mean():.2f})", four[~groups])
    show("  all four, in a group", four[groups])
    # Unmatched: every selected object counts in its own draw with weight 1/4.
    total = np.zeros((len(truth["gal_MAG"]), 2))
    for c in arms.values():
        np.add.at(total, c["id"], c["e"] / 4)
    n = np.mean([len(c["id"]) for c in arms.values()])
    print("all selected: effective scatter per galaxy", np.sqrt((total**2).sum(0) / n).round(4), "over", int(n), "galaxies per draw")
    a = [np.polyfit(psf[:, k], four[:, k], 1) for k in (0, 1)]
    print("slope on the fitted PSF's ellipticity", [f"{s[0]:.4f} +- {four[:, k].std() / psf[:, k].std() / len(four)**0.5:.4f}" for k, s in enumerate(a)])
