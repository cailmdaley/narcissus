"""How much of its shear each redshift bin takes from galaxies at other redshifts.

    slice_responses.py CATALOGUES OUT BLOCK [BLOCK ...] [--neighbors BLOCK ...] [--photoz MODEL.pkl 'SKILLS/*.feather'] [-j 8]

Reads the catalogues of tiles in which one redshift slice alone is sheared (slice_catalogues.py); sp_validation's
`zslice_blending` measures. Entry (i, s) is the change of bin i's calibrated mean shear per unit shear of slice s. For other
slices than its own the table is `NeighborResponse`: what a pair of galaxies gives, by separation and brightness, summed
over the neighbors of the bin's own galaxies closer than 2 arcsec. `slice_response` reads the same entries from each bin
directly, with more noise, as the check. The pair response comes from all BLOCKs; ``--neighbors`` names those whose sky
is the more realistic, and the table then counts their neighbors only.

Cuts and weights are those of the survey (sp_validation's image-simulation config), on each metacalibrated image's
own rows. ``--smooth`` weights by S/N and size alone instead, for almost the same galaxies.
A row lies in the bin of the brightest true galaxy within 1 arcsec at the positions before shear.

With ``--photoz`` the same is done in photometric bins (photometric_bins.py): T[i, a, s] is the response to slice s
of the rows of photometric bin i that are truly in slice a. "Averaged" is what a 3x2pt analysis would use without it,
the table in true redshift weighted with the bin's shares of the true slices.

"Added to m" is what a cosmic-shear signal that grows with redshift adds to the shear bias measured with one shear for
all: the responses to other slices times (signal there over the bin's own, minus 1). Errors: a jackknife over 5 x 5 patches per tile.
OUT.txt has the numbers and OUT.npz the arrays; products of `*_deviations` add up to the covariance."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import yaml

from photometric_bins import N_BINS, input_magnitudes, photometric_bins
from sp_validation import response, score_weight
from sp_validation import zslice_blending as zb
from truth import N_SLICES as N
from truth import SHEAR, SLICES, tangent_plane

SIDE = 5  # patches along a tile's side
NAMES = [f"<{SLICES[0]:.2f}", *(f"{lo:.2f}-{hi:.2f}" for lo, hi in zip(SLICES, SLICES[1:])), f">{SLICES[-1]:.2f}"]
CONFIG = yaml.safe_load((response.ROOT / "config/calibration/mask_per_image_detection_im_sim.yaml").read_text())["metacal"]
CUTS, SCORE = response.Cuts.from_config(CONFIG), score_weight.read_table(response.ROOT / CONFIG["weight_table"])
COLUMNS = ["ra", "dec", "image", "g1", "g2", "T", "T_psf_reconv", "s2n", "flags", "flags_tile", "n_epoch", "flux", "slot", "tile_row", "z_brightest_unsheared"]
# Cosmic-shear power between slices, C_l(s, t) at l = 300 over that of slice 4 with itself (Limber, CAMB's
# nonlinear spectrum, redshifts of block 02's galaxies above S/N 10).
POWER = np.array([[0.0041, 0.0089, 0.0099, 0.0102, 0.0104, 0.0107], [0.0089, 0.0788, 0.1258, 0.1454, 0.1585, 0.1711],
                  [0.0099, 0.1258, 0.2537, 0.3316, 0.3844, 0.4352], [0.0102, 0.1454, 0.3316, 0.5119, 0.6616, 0.8068],
                  [0.0104, 0.1585, 0.3844, 0.6616, 1.0, 1.4028], [0.0107, 0.1711, 0.4352, 0.8068, 1.4028, 2.5824]])
MAGNITUDES = []  # ugriz of every input galaxy; read before the workers fork


def ramp(x, lo, hi):
    """0 below ``lo``, 1 above ``hi``, smooth in log x between."""
    t = np.clip(np.log(np.maximum(x, 1e-9) / lo) / np.log(hi / lo), 0, 1)
    return t * t * (3 - 2 * t)


def shapes_and_weights(t, u, v, smooth):
    e, snr, size = np.stack([t["g1"], t["g2"]]).astype(float), t["s2n"].astype(float), (t["T"] / t["T_psf_reconv"]).astype(float)
    if smooth:
        return e, ramp(snr, 7, 14) * ramp(size, 0.25, 0.65)
    keep = response.select(dict(g1=e[0], g2=e[1], snr=snr, snr_cut=snr, size=size, flag=t["flags"]), CUTS)
    keep &= ((t["flags_tile"] & ~19) == 0) & (t["n_epoch"] >= 2) & (np.abs(u) < 0.25) & (np.abs(v) < 0.25)  # the tile's own half degree
    e, w = score_weight.evaluate(SCORE, e, snr, size, np.zeros(len(size), int))
    return e, w * keep


def one_tile(task):
    """`slice_sums` of every arm, (arms, 5, groups, images, patches), and `neighbor_sums` of every slice, stacked on axis 3.
    A group is a photometric bin (one, without photo-z) times a true slice."""
    folder, model, smooth = task
    truth, seed = dict(np.load(folder.parent / "truth.npz")), int(folder.parent.name)
    plane, sets = tangent_plane(*truth["centre"]), 1 if model is None else N_BINS + 1
    xy, mag, slices = np.column_stack([truth["gal_X0"], truth["gal_Y0"]]).astype(float), truth["gal_MAG"], truth["gal_SLICE"]
    corner = pq.read_table(folder / "z0p.parquet", columns=["ra", "dec"])
    centre = [0.5 * (c.to_numpy().min() + c.to_numpy().max()) for c in corner.columns]

    def read(arm, s=None):
        names = COLUMNS + ([] if s is None else [f"sep_slice{s}"])
        t = {k: c.to_numpy() for k, c in zip(names, pq.read_table(folder / f"{arm}.parquet", columns=names).columns)}
        t["at"] = np.column_stack(plane.all_world2pix(t["ra"], t["dec"], 0)) * 3600
        photometric = 0 if model is None else photometric_bins(t, arm, truth, MAGNITUDES[0], model, seed)
        u, v = (t["ra"] - centre[0]) * np.cos(np.radians(centre[1])), t["dec"] - centre[1]
        t["shape"], t["weight"] = shapes_and_weights(t, u, v, smooth)
        i, j = (np.clip(((x + 0.26) / 0.52 * SIDE).astype(int), 0, SIDE - 1) for x in (u, v))
        t["patch"], t["group"] = i * SIDE + j, photometric * N + np.digitize(t["z_brightest_unsheared"], SLICES)
        ok = (t["flags"] == 0) & np.isfinite(t["z_brightest_unsheared"]) & np.isfinite(t["g1"] + t["g2"] + t["T"]) & (t["weight"] > 0)
        t = {k: t[k][..., ok] if k == "shape" else t[k][ok] for k in ("at", "image", "group", "patch", "weight", "shape", *names[len(COLUMNS):])}
        if s is not None:
            t["own"], t["cell"] = zb.neighbor_cell(t["at"], xy, mag, slices == s)
        return t

    def sums(t, near=None):
        return zb.slice_sums(t["group"], t["image"], t["patch"], t["weight"], t["shape"], sets * N, SIDE**2, near)

    direct, change = [], []
    for s in range(N):
        pair = [read(f"z{s}{sign}", s) for sign in "pm"]
        direct += [sums(t, t[f"sep_slice{s}"] <= zb.SEPARATION[-1]) for t in pair]
        change.append(zb.neighbor_sums(*pair, sets * N, SIDE**2))
    if (folder / "allm.parquet").exists():
        direct += [sums(read(f"all{sign}")) for sign in "pm"]
    return np.stack(direct), np.stack(change, 3)


def growth(share):
    """Signal of each slice over that of a bin with these shares of the true slices, minus one; rows a, zero for a = s."""
    signal = share @ POWER
    return (signal / (signal @ share) - 1) * (1 - np.eye(N))


GROWTH = np.array([growth(share)[i] for i, share in enumerate(np.eye(N))])


def error(d):
    return np.sqrt((d**2).sum(0))


def line(name, value, deviations, scale=1e3):
    print(f"{name:>44} " + " ".join(f"{scale * v:7.2f}±{scale * e:5.2f}" for v, e in zip(value, error(deviations))))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("catalogues", type=Path), p.add_argument("out"), p.add_argument("blocks", nargs="+")
    p.add_argument("--neighbors", nargs="+"), p.add_argument("--photoz", nargs=2), p.add_argument("--smooth", action="store_true")
    p.add_argument("-j", type=int, default=8)
    a = p.parse_args()
    if a.photoz:
        MAGNITUDES.append(input_magnitudes(a.photoz[1]))
    folders = [f.parent for b in a.blocks for f in sorted((a.catalogues / b).glob("*/z5m.parquet"))]
    with ProcessPoolExecutor(a.j) as pool:
        parts = list(pool.map(one_tile, [(f, a.photoz and a.photoz[0], a.smooth) for f in folders]))
    arms = min(len(d) for d, _ in parts)  # the all-sheared pair only if every tile has it
    direct, change = np.concatenate([d[:arms] for d, _ in parts], -1), np.concatenate([c for _, c in parts], 1)
    patches, sets = direct.shape[-1], direct.shape[2] // N
    counted = np.repeat([a.neighbors is None or f.parent.name in a.neighbors for f in folders], SIDE**2)

    def estimators(direct, change, own, reach=2.0):
        """The direct tables and the neighbors' one, as functions of the patch left out."""
        whole = direct.sum(-1)
        tables = lambda k: np.stack(zb.slice_response(whole if k is None else whole - direct[..., k], own, SHEAR))
        return tables, zb.NeighborResponse(change, zb.metacal_response(whole[: 2 * N, :3].sum(0)), own, SHEAR, reach, counted)

    # In true redshift, over all photometric bins
    by_set = lambda x, axis: x.reshape(*x.shape[:axis], sets, N, *x.shape[axis + 1 :]).sum(axis)
    direct_true, change_true = by_set(direct, 2), by_set(change, 2)
    tables, near = estimators(np.concatenate([direct_true, direct_true.sum(2, keepdims=True)], 2), np.concatenate([change_true, 0 * change_true[:, :, :1]], 2), np.r_[np.arange(N), -1])
    wide = estimators(direct_true, change_true, np.arange(N), 5.0)[1]
    T, dT = zb.patch_jackknife(lambda k: near.table(k)[:N], patches)
    D, dD = zb.patch_jackknife(tables, patches)
    save = dict(table=T, table_deviations=dT, direct=D[0], direct_deviations=dD[:, 0], far=D[1], far_deviations=dD[:, 1], power=POWER, slices=SLICES, blocks=a.blocks, neighbors=a.neighbors or a.blocks)
    print(f"{len(folders)} tiles, blocks {' '.join(a.blocks)}; neighbors of blocks {' '.join(a.neighbors or a.blocks)}; {'smooth' if a.smooth else 'survey'} weights; x 1e-3")
    for title, t, d in (("RESPONSE TO OTHER SLICES, neighbors within 2 arcsec", T, dT), ("RESPONSE, read directly from each bin", D[0], dD[:, 0]), ("NULL TEST, rows beyond 5 arcsec of the slice", D[1], dD[:, 1])):
        print(f"{title}; rows: true-redshift bin; columns: sheared slice\n{'':>44} " + " ".join(f"{n:>13}" for n in [*NAMES, "all"][: t.shape[1]]))
        for i, name in enumerate([*NAMES, "all"][: len(t)]):
            line(name, t[i], d[:, i])
    bins, added = slice(1, N - 1), lambda t: (t[:N, :N] * GROWTH).sum(1)[1 : N - 1]
    others = lambda t: (t[:N, :N] * (1 - np.eye(N))).sum(1)
    for title, f in ((f"ADDED TO M BY THE SIGNAL'S GROWTH, bins {', '.join(NAMES[bins])}", added), (f"RESPONSE TO ALL OTHER SLICES, bins {', '.join(NAMES)}", others)):
        print(title)
        for name, g in {"neighbors within 2 arcsec": lambda k: f(near.table(k)), "neighbors within 5 arcsec": lambda k: f(wide.table(k)), "directly": lambda k: f(tables(k)[0]),
                        "null test": lambda k: f(tables(k)[1])}.items():
            line(name, *zb.patch_jackknife(g, patches))
        if a.neighbors is None:
            v, d = zb.patch_jackknife(lambda k: f(tables(k)[0]) - f(near.table(k)), patches)
            line("directly minus within 2 arcsec", v, d)
            print(f"{'chi2':>44} {v @ np.linalg.solve(d.T @ d, v):7.2f} for {len(v)}")
    if arms > 2 * N:
        print("THE SLICES TOGETHER MINUS EVERY GALAXY SHEARED, the six bins and all galaxies")
        line("", *zb.patch_jackknife(lambda k: tables(k)[0][:, :N].sum(1) - tables(k)[0][:, N], patches))
    (cell, d_cell), (own, d_own) = (zb.patch_jackknife(lambda k: near.pair(k)[q], patches) for q in (0, 1))
    save |= dict(pair_response=cell, pair_response_deviations=d_cell, pair_weight=np.einsum("pgsmc,gs->c", near.weight, near.other)[: zb.NO_NEIGHBOR], own_factor=own, own_factor_deviations=d_own, separation=zb.SEPARATION, contrast=zb.CONTRAST, own_magnitude=zb.OWN_MAGNITUDE)
    print("PAIR RESPONSE in percent; rows: separation in arcsec; columns: neighbor's minus own magnitude\n" + " " * 45 + " ".join(f"{f'{x:g} to {y:g}':>13}" for x, y in zip(zb.CONTRAST, zb.CONTRAST[1:])))
    for i, (lo, hi) in enumerate(zip(zb.SEPARATION, zb.SEPARATION[1:])):
        c = slice(i * zb.N_CONTRAST, (i + 1) * zb.N_CONTRAST)
        line(f"{lo:.2f}-{hi:.2f}", cell[c], d_cell[:, c], 100)
    line(f"times, by the galaxy's own r, edges {zb.OWN_MAGNITUDE}", own, d_own, 1)

    if a.photoz:
        # A photometric bin holds few rows of some slices, so all rows of the slice give the metacal response.
        r, sizes = zb.metacal_response(direct_true.sum(-1)[: 2 * N, :3].sum(0)), (sets, N)
        near_bins = zb.NeighborResponse(change, np.tile(r, sets), np.tile(np.arange(N), sets), SHEAR, count_in=counted)
        calibration = np.tile(r.mean(0), sets)

        def shares(k):
            w = (near_bins.group_weight(k) * calibration).reshape(sizes)[:N_BINS]
            return w / w.sum(1, keepdims=True)

        def result(k):
            """Per photometric bin: measured, averaged from the true slices, and the difference."""
            G = np.array([share[:, None] * growth(share) for share in shares(k)])
            measured, averaged = (np.einsum("ias,ias->i", G, np.broadcast_to(x, G.shape)) for x in (near_bins.table(k).reshape(*sizes, N)[:N_BINS], near.table(k)[:N]))
            return np.stack([measured, averaged, measured - averaged])

        v, d = zb.patch_jackknife(result, patches)
        print(f"ADDED TO M IN {N_BINS} PHOTOMETRIC BINS, neighbors within 2 arcsec")
        for q, name in enumerate(("measured", "averaged from the true slices", "difference")):
            line(name, v[q], d[:, q])
        of_bin = np.repeat(np.eye(sets)[:N_BINS], N, 1)
        for within in (1.0, 2.0):
            line(f"pair response over the pooled one, <{within:g} arcsec", *zb.patch_jackknife(lambda k: near_bins.alike(of_bin, within, k), patches), 1)
        (P, dP), (share, d_share) = zb.patch_jackknife(lambda k: near_bins.table(k).reshape(*sizes, N)[:N_BINS], patches), zb.patch_jackknife(shares, patches)
        print("share of each true slice (rows: photometric bins)\n", np.round(share, 3))
        save |= dict(photometric_added=v, photometric_added_deviations=d, photometric_table=P, photometric_table_deviations=dP, photometric_shares=share, photometric_shares_deviations=d_share)
    np.savez(a.out, **save)
