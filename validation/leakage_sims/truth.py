"""Input galaxies and stars of one simulated block, and the arms to draw them in.

    truth.py BLOCK.json OUT.npz            galaxies at 0 and 90 degrees, noise sign + and -
    truth.py BLOCK.json OUT.npz --slices   one true-redshift slice sheared at a time, + and -
    truth.py BLOCK.json OUT.npz --shears   everything sheared by + and - 0.025 in one component at a time

SKiLLS galaxies (r < 27) keep their own clustering: their patch is moved onto the block's tiles.
By default their magnitudes are shifted to the deep-field counts in each redshift slice (`deep_counts.py`,
`$K/kit/cosmos2020_candels_colors.npz`, which also supplies five-band COSMOS2020 colors and spectral
moments; pass `--counts TABLE` for another table or `--no-counts` for raw SKiLLS counts).
Each galaxy brighter than r = 24.5 gathers those within 2.5" into a group that the second orientation
turns by 90 degrees about its flux-weighted centre; the rest turn in place. For the slices the link is
4" and 0.01 in redshift, and a slice's galaxies are sheared in shape and in position about their group's
centre while its other members stay put. Positions are arcsec toward West and North on
the tangent plane at ``centre``, good to 1 mas. A block with ``ebv`` (SFD E(B-V), mag) dims and reddens its galaxies
by the Milky Way's dust (``milky_way_dust``); every ``gal_`` magnitude and spectral moment is then as observed.
Stars are uniform at the block's density, with TRILEGAL magnitudes."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import glob
import json
import os
from pathlib import Path

import numpy as np
from astropy.wcs import WCS
from scipy.special import ndtr, ndtri

from narcissus.images.morphology import bulge_disk_parameters, shear_ellipticity
from narcissus.images.pairing import friends_of_friends, quarter_turn, shear_in_groups
from narcissus.images.psf.chromatic import chromatic_psf_moments, load_bandpass, star_bp_rp_from_bln, star_spectral_moments
from narcissus.survey.skymaps.foregrounds import extinction_coefficient, fitzpatrick99

R_ANCHOR, R_MAX = 24.5, 27.0
SLICES = (0.10, 0.38, 0.55, 0.75, 1.20)  # true-redshift edges; slice 0 lies below them, slice 5 above
N_SLICES = len(SLICES) + 1
SHEAR = 0.025  # per component
ARMS = {"r0p": ("0", 1), "r0m": ("0", -1), "r9p": ("90", 1), "r9m": ("90", -1)}  # turn angle, noise sign
COLOR_Z_EDGES = np.array([0.0, 0.20, 0.35, 0.50, 0.65, 0.80, 1.00, 1.25, 1.60, 2.20, 3.00, 10.0])
COLOR_R_EDGES = np.array([15.0, 20.5, 21.5, 22.25, 22.75, 23.25, 23.75, 24.25, 24.75, 25.5, 30.0])
# @sc [decision:images_and_psf.five_band_galaxy_colors]
COLOR_MORPH_RHO = 0.5  # Gaussian-copula rank correlation between Sérsic n and g - i color

DUST_BANDS = {"u": "cfht_megacam-u", "g": "hsc2017-g", "r": "cfht_megacam-r", "i": "panstarrs-i", "z": "hsc2017-z"}
MAUNAKEA_AIR = dict(pressure_kpa=61.5, temp_k=275.0, h2o_pressure_kpa=0.25)


def tangent_plane(ra, dec):
    """Plane centred on (ra, dec) with x toward West and y toward North, in degrees; use origin 0."""
    w = WCS(naxis=2)
    w.wcs.ctype, w.wcs.crval, w.wcs.crpix, w.wcs.cdelt = ["RA---TAN", "DEC--TAN"], [ra, dec], [1, 1], [-1, 1]
    return w


def near_exposures(plane, x, y, chips, margin=30 / 3600):
    """Which points of the plane fall on, or within ``margin`` degrees of, any exposure's focal plane."""
    keep = np.zeros(len(x), bool)
    for corners in chips:
        cx, cy = plane.all_world2pix(corners, 0).T
        keep |= (x > cx.min() - margin) & (x < cx.max() + margin) & (y > cy.min() - margin) & (y < cy.max() + margin)
    return keep


def read_skills(pattern, patch, half):
    import pyarrow.feather as feather

    cols = {"index": "SKILLS_INDEX", "ra": "ra", "dec": "dec", "r_SDSS_apparent_corr": "MAG", "zobs": "Z", "Re_arcsec": "RE",
            "BA": "Q", "shape/sersic_n": "N", "PA_random": "PA"}
    col_names = list(cols)
    cos_dec = float(np.cos(np.radians(patch[1])))

    def _read_one(path):
        t = feather.read_table(path, columns=col_names)
        d = {v: t[k].to_numpy() for k, v in cols.items()}
        ok = (np.abs(d["dec"] - patch[1]) < half) & (np.abs(d["ra"] - patch[0]) * cos_dec < half)
        ok &= (d["MAG"] >= 15) & (d["MAG"] < R_MAX)
        return {k: v[ok] for k, v in d.items()}

    paths = sorted(glob.glob(pattern))
    if len(paths) > 1:
        with ThreadPoolExecutor(max_workers=min(8, len(paths))) as pool:
            parts = list(pool.map(_read_one, paths))
    else:
        parts = [_read_one(p) for p in paths]
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def like_deep_counts(g, x, y, table, rng):
    """SKiLLS galaxies with the number of deep fields at each r magnitude and redshift.

    In a redshift slice the n-th brightest galaxy keeps its position and takes the magnitude at which the deep fields
    have as many (``table``, from `deep_counts.py`), with the size and profile of the SKiLLS galaxy of the slice nearest
    to that magnitude. So the clustering stays, and galaxies pushed beyond SKiLLS's limit drop out. SKiLLS ends at
    z = 2.5: galaxies beyond are copies of its z = 1.5 to 2.5 ones, turned by 180 degrees about the patch's centre."""
    far = (g["Z"] > 1.5) & (rng.uniform(size=len(x)) < np.interp(g["MAG"], table["mag"], table["far"]))
    beyond = {k: v[far] for k, v in g.items()} | {"Z": rng.choice(table["far_z"], far.sum())}
    own, donor = [], []
    slices = np.digitize(g["Z"], table["z"][1:-1])
    for k in range(len(table["z"]) - 1):
        i = np.flatnonzero(slices == k)
        i = i[np.argsort(g["MAG"][i], kind="stable")]
        nearest = np.searchsorted(g["MAG"][i], g["MAG"][i] + np.interp(g["MAG"][i], table["mag"], table["shift"][:, k]))
        keep = nearest < len(i)
        own.append(i[keep]), donor.append(i[nearest[keep]])
    own, donor = np.concatenate(own), np.concatenate(donor)
    out = {k: np.concatenate([v[donor if k in ("MAG", "RE", "Q", "N") else own], beyond[k]]) for k, v in g.items()}
    return out, np.concatenate([x[own], -x[far]]), np.concatenate([y[own], -y[far]])


# @sc [decision:images_and_psf.five_band_galaxy_colors]
def like_deep_colors(mag_r, z, sersic_n, table, rng):
    """Match each galaxy in ``(z, r)`` to COSMOS2020 UNIONS five-band colors and ``(b_ln, V_DCR)``.

    Within each ``(z, r)`` cell, pairs galaxies to COSMOS2020 templates via a Gaussian copula
    between Sérsic index ``n`` and ``g - i`` color (correlation ``COLOR_MORPH_RHO``), preserving
    the full joint 4D COSMOS2020 color distribution while keeping redder galaxies more concentrated.
    """
    n_gal = len(mag_r)
    cr, cz = table["col_r"], table["col_z"]
    cgi = table["col_gr"] + table["col_ri"]
    n_z = len(COLOR_Z_EDGES) - 1
    n_r = len(COLOR_R_EDGES) - 1
    gz = np.clip(np.digitize(z, COLOR_Z_EDGES) - 1, 0, n_z - 1)
    gr = np.clip(np.digitize(mag_r, COLOR_R_EDGES) - 1, 0, n_r - 1)
    tz = np.clip(np.digitize(cz, COLOR_Z_EDGES) - 1, 0, n_z - 1)
    tr = np.clip(np.digitize(cr, COLOR_R_EDGES) - 1, 0, n_r - 1)

    # Bucket galaxies and templates by (iz, ir) in one stable pass (preserves exact row order per cell).
    g_cell = gz * n_r + gr
    g_idx = np.argsort(g_cell, kind="stable")
    g_bounds = np.searchsorted(g_cell[g_idx], np.arange(n_z * n_r + 1))

    t_cell = tz * n_r + tr
    t_idx = np.argsort(t_cell, kind="stable")
    t_bounds = np.searchsorted(t_cell[t_idx], np.arange(n_z * n_r + 1))
    tz_idx = np.argsort(tz, kind="stable")
    tz_bounds = np.searchsorted(tz[tz_idx], np.arange(n_z + 1))
    all_t = np.arange(len(cr))
    sqrt_one_minus_rho2 = np.sqrt(1.0 - COLOR_MORPH_RHO**2)

    pick = np.empty(n_gal, dtype=np.int64)
    for iz in range(n_z):
        in_z_t = tz_idx[tz_bounds[iz] : tz_bounds[iz + 1]]
        if len(in_z_t) == 0:
            in_z_t = all_t
        in_z_sorted = None
        for ir in range(n_r):
            c = iz * n_r + ir
            gi = g_idx[g_bounds[c] : g_bounds[c + 1]]
            if len(gi) == 0:
                continue
            ti = t_idx[t_bounds[c] : t_bounds[c + 1]]
            if len(ti) < 20:
                if in_z_sorted is None:
                    in_z_sorted = in_z_t[np.argsort(cgi[in_z_t], kind="stable")]
                ti_sorted = in_z_sorted
            else:
                ti_sorted = ti[np.argsort(cgi[ti], kind="stable")]
            # Gaussian copula rank from Sérsic n + noise -> uniform quantile in (0, 1).
            perm = np.argsort(sersic_n[gi], kind="stable")
            order = np.empty(len(gi), dtype=np.intp)
            order[perm] = np.arange(len(gi))
            u_n = (order + 0.5) / len(gi)
            score = COLOR_MORPH_RHO * ndtri(u_n) + sqrt_one_minus_rho2 * rng.standard_normal(len(gi))
            q = ndtr(score)
            idx = np.clip((q * len(ti_sorted)).astype(np.int64), 0, len(ti_sorted) - 1)
            pick[gi] = ti_sorted[idx]

    r = np.asarray(mag_r, dtype=np.float64)
    return dict(
        MAG_u=(r + table["col_ur"][pick]).astype("f4"),
        MAG_g=(r + table["col_gr"][pick]).astype("f4"),
        MAG_i=(r - table["col_ri"][pick]).astype("f4"),
        MAG_z=(r - table["col_rz"][pick]).astype("f4"),
        B_LN=table["col_bln"][pick].astype("f4"),
        V_DCR=table["col_vdcr"][pick].astype("f4"),
    )


# @sc [decision:galaxies_and_survey.galactic_extinction_law]
def milky_way_dust(ebv):
    """Extinction in each band (mag), and the shifts of the r-band ``(b_ln, V_DCR)``, behind an SFD reddening ``ebv``.

    For a spectrum flat in ``f_lambda``, whose ``b_ln`` in MegaCam r (0.0048) is that of the mean UNIONS shear galaxy."""
    extinction, moments = {}, {}
    for band, curve in DUST_BANDS.items():
        lam, trans = load_bandpass(curve)
        extinction[band] = ebv * float(extinction_coefficient(10 * lam, trans, ebv_sfd=ebv))
        if band == "r":
            grid = np.linspace(lam[0], lam[-1], 400)
            photons = grid * np.interp(grid, lam, trans)
            one_micron = extinction_coefficient(np.array([9999.0, 10001.0]), np.ones(2))
            dimming = 10 ** (-0.4 * ebv * np.asarray(one_micron * fitzpatrick99(10 * grid) / fitzpatrick99(1e4)))
            for name, w in (("clear", photons), ("dusty", photons * dimming)):
                w = w / w.sum()
                m = chromatic_psf_moments(grid, w, fwhm_ref_arcsec=1.0, lam_ref_nm=644.20, zenith_deg=45.0, **MAUNAKEA_AIR)
                moments[name] = np.array([-np.sum(w * np.log(grid / 644.20)), m.dcr_var_arcsec2])
    return extinction, *(moments["dusty"] - moments["clear"])


def sample_stars(cfg, count, rng, *, with_colors=False):
    """Sample stars from the matching TRILEGAL field, adding five-band colors and ``(b_ln, V_DCR)`` when ``with_colors``."""
    pops = np.load(cfg["star_magnitudes"])
    pop = min(pops.files, key=lambda k: abs(len(pops[k]) / 10 - cfg["star_density"]))
    if with_colors:
        tri_path = Path(cfg["star_magnitudes"]).parents[1] / "skills/stars" / f"trilegal_9band_{pop}_10deg2_default.feather"
        if tri_path.is_file():
            import pyarrow.feather as feather

            t = feather.read_table(tri_path, columns=["u", "g", "r", "i", "Z"])
            r_all = t["r"].to_numpy()
            keep = (r_all >= 17.5) & (r_all < 26.0)
            idx = rng.integers(0, int(keep.sum()), count)
            u, g, r, i, z = (t[c].to_numpy()[keep][idx].astype("f4") for c in ("u", "g", "r", "i", "Z"))
            b_ln, v_dcr = star_spectral_moments(r_i=r - i, g_r=g - r)
            bp_rp = star_bp_rp_from_bln(b_ln, mag_r=r)
            return pop, dict(
                MAG=r, MAG_u=u, MAG_g=g, MAG_i=i, MAG_z=z,
                BP_RP=bp_rp.astype("f4"), B_LN=b_ln.astype("f4"), V_DCR=v_dcr.astype("f4"),
            )
    return pop, dict(MAG=rng.choice(pops[pop], count).astype("f4"))


def quarter_turns(x, y, e1, e2, flux, mag, z, disk=None, bulge=None):
    """Galaxies as catalogued and turned by 90 degrees, each under sky noise and its negative."""
    group = friends_of_friends(x, y, 2.5, anchor=mag < R_ANCHOR)
    x90, y90 = quarter_turn(x, y, flux, group)
    columns = dict(X90=x90, Y90=y90, G1_90=-e1, G2_90=-e2)
    if disk is not None:
        columns |= dict(DISK_G1_90=-disk[0], DISK_G2_90=-disk[1])
    if bulge is not None:
        columns |= dict(BG1_90=-bulge[0], BG2_90=-bulge[1])
    layers = {"0": (["X0", "Y0", "G1", "G2"], None), "90": (["X90", "Y90", "G1_90", "G2_90"], None)}
    return group, columns, layers, {arm: ([angle], sign) for arm, (angle, sign) in ARMS.items()}


def slices(x, y, e1, e2, flux, mag, z, disk=None, bulge=None):
    """One redshift slice sheared at a time (`z0p`, `z0m`, ... `z5m`) and all of them (`allp`, `allm`)."""
    group = friends_of_friends(x, y, 4.0, anchor=mag < R_ANCHOR, z=z)
    columns = dict(SLICE=np.digitize(z, SLICES))
    layers, n = {}, range(N_SLICES)
    for name, g in (("p", SHEAR), ("m", -SHEAR)):
        moved = shear_in_groups(x, y, e1, e2, flux, group, g, g)
        columns |= {f"{k}_{name}": v for k, v in zip(("X", "Y", "G1", "G2"), moved)}
        if disk is not None:
            dg1, dg2 = shear_ellipticity(disk[0], disk[1], g, g)
            columns |= {f"DISK_G1_{name}": dg1, f"DISK_G2_{name}": dg2}
        if bulge is not None:
            bg1, bg2 = shear_ellipticity(bulge[0], bulge[1], g, g)
            columns |= {f"BG1_{name}": bg1, f"BG2_{name}": bg2}
        layers |= {f"{s}{name}": ([f"X_{name}", f"Y_{name}", f"G1_{name}", f"G2_{name}"], s) for s in n}
    layers |= {f"{s}0": (["X0", "Y0", "G1", "G2"], s) for s in n}
    arms = {f"z{s}{name}": ([f"{t}{name if t == s else 0}" for t in n], 1) for s in n for name in "pm"}
    return group, columns, layers, arms | {f"all{name}": ([f"{t}{name}" for t in n], 1) for name in "pm"}


def shears(x, y, e1, e2, flux, mag, z, disk=None, bulge=None):
    """Every galaxy sheared by +-0.025 in one component (`1p2z`, `1m2z`, `1z2p`, `1z2m`), each close group about its centre."""
    group = friends_of_friends(x, y, 4.0, anchor=mag < R_ANCHOR)
    columns, layers = {}, {}
    for arm, g in {"1p2z": (SHEAR, 0.0), "1m2z": (-SHEAR, 0.0), "1z2p": (0.0, SHEAR), "1z2m": (0.0, -SHEAR)}.items():
        names = [f"{k}_{arm}" for k in ("X", "Y", "G1", "G2")]
        columns |= dict(zip(names, shear_in_groups(x, y, e1, e2, flux, group, *g)))
        if disk is not None:
            dg1, dg2 = shear_ellipticity(disk[0], disk[1], *g)
            columns |= {f"DISK_G1_{arm}": dg1, f"DISK_G2_{arm}": dg2}
        if bulge is not None:
            bg1, bg2 = shear_ellipticity(bulge[0], bulge[1], *g)
            columns |= {f"BG1_{arm}": bg1, f"BG2_{arm}": bg2}
        layers[arm] = (names, None)
    return group, columns, layers, {arm: ([arm], 1) for arm in layers}


def main(cfg, out, make_arms, counts=None, colors=None, bulge_disk=False):
    centre = np.mean(cfg["tile_centres"], 0)
    plane, patch = tangent_plane(*centre), tangent_plane(*cfg["patch_centre"])
    chips = [np.array(c) for c in cfg["exposure_corners"].values()]
    half = max(np.abs(plane.all_world2pix(c, 0)).max() for c in chips) + 0.05

    g = read_skills(cfg["skills"], cfg["patch_centre"], half)
    x, y = patch.all_world2pix(np.stack([g.pop("ra"), g.pop("dec")], 1), 0).T
    counts_table = np.load(counts) if counts else None
    if counts_table is not None:
        g, x, y = like_deep_counts(g, x, y, counts_table, np.random.default_rng([cfg["seed"], 2]))
    keep = near_exposures(plane, x, y, chips)
    g = {k: v[keep] for k, v in g.items()}
    x, y = x[keep] * 3600, y[keep] * 3600
    q = np.clip(g["Q"], 0.05, 1.0)
    hlr = g["RE"] * np.sqrt(q)
    sersic_n = np.clip(g["N"], 0.3, 6.2)
    e = (1 - q) / (1 + q)
    e1, e2 = e * np.cos(np.radians(2 * g["PA"])), e * np.sin(np.radians(2 * g["PA"]))
    if bulge_disk:
        bd = bulge_disk_parameters(hlr, sersic_n, q, g["PA"])
        disk_e = (bd["disk_e1"], bd["disk_e2"])
        bulge_e = (bd["bulge_e1"], bd["bulge_e2"])
    else:
        disk_e = bulge_e = None
    group, columns, layers, arms = make_arms(
        x, y, e1, e2, 10 ** (-0.4 * (g["MAG"] - 30)), g["MAG"], g["Z"], disk=disk_e, bulge=bulge_e
    )
    size = np.bincount(group)[group]
    gal = dict(X0=x, Y0=y, MAG=g["MAG"], Z=g["Z"], HLR=hlr, N=sersic_n, G1=e1, G2=e2,
               GROUP_SIZE=size, SKILLS_INDEX=g["SKILLS_INDEX"]) | columns
    if bulge_disk:
        gal |= dict(
            BULGE_FRAC=bd["bulge_frac_r"], BULGE_HLR=bd["bulge_hlr"], DISK_HLR=bd["disk_hlr"],
            BULGE_N=bd["bulge_n"], DISK_N=bd["disk_n"],
            DISK_G1=bd["disk_e1"], DISK_G2=bd["disk_e2"], BG1=bd["bulge_e1"], BG2=bd["bulge_e2"],
        )
    color_table = np.load(colors) if colors else (counts_table if (counts_table is not None and "col_r" in counts_table.files) else None)
    if color_table is not None:
        gal |= like_deep_colors(g["MAG"], g["Z"], sersic_n, color_table, np.random.default_rng([cfg["seed"], 4]))
    ebv = cfg.get("ebv", 0.0)
    if ebv:
        extinction, d_bln, d_vdcr = milky_way_dust(ebv)
        shift = {"MAG": extinction["r"], "B_LN": d_bln, "V_DCR": d_vdcr} | {f"MAG_{b}": extinction[b] for b in "ugiz"}
        gal |= {k: gal[k] + v for k, v in shift.items()}
        print(f"Milky Way dust E(B-V) = {ebv}: " + ", ".join(f"{k} {v:+.3g}" for k, v in shift.items()))
    gal = {k: v.astype("i4" if v.dtype.kind == "i" else "f4") for k, v in gal.items()}

    rng = np.random.default_rng([cfg["seed"], 1])
    n = rng.poisson(cfg["star_density"] * (2 * half) ** 2)
    sx, sy = rng.uniform(-half, half, (2, n))
    on = near_exposures(plane, sx, sy, chips)
    pop, star_cols = sample_stars(cfg, int(on.sum()), rng, with_colors=color_table is not None)
    np.savez(out, **{f"gal_{k}": v for k, v in gal.items()}, arms=json.dumps(dict(layers=layers, arms=arms)), centre=centre, ebv=ebv,
             star_X=(sx[on] * 3600).astype("f4"), star_Y=(sy[on] * 3600).astype("f4"),
             **{f"star_{k}": v for k, v in star_cols.items()})
    tags = []
    if color_table is not None:
        tags.append("COSMOS2020 colors")
    if bulge_disk:
        tags.append("bulge+disk")
    if "BP_RP" in star_cols:
        tags.append("star bp_rp")
    suffix = f" [{', '.join(tags)}]" if tags else ""
    print(f"{len(x)} galaxies ({(size > 1).mean():.2f} in groups, largest {size.max()}); {on.sum()} stars from {pop}; arms {' '.join(arms)}{suffix}")


DEFAULT_COUNTS_NAMES = ("cosmos2020_candels_colors.npz", "cosmos2020_candels_shift.npz")


def resolve_counts_path(cfg, counts=None, no_counts=False):
    """Deep-counts table to apply: explicit ``--counts``, block ``counts``, or ``$K/kit`` default."""
    if no_counts:
        return None
    if counts:
        return str(counts)
    kit = Path(os.environ.get("K", "/n17data/cdaley/scratch/psf-leakage-sims")) / "kit"
    if cfg.get("counts"):
        p = Path(cfg["counts"])
        return str(p if p.is_absolute() else kit / p)
    for name in DEFAULT_COUNTS_NAMES:
        cand = kit / name
        if cand.is_file():
            return str(cand)
    raise FileNotFoundError(
        f"Default deep-counts table not found in {kit} (tried {', '.join(DEFAULT_COUNTS_NAMES)}); "
        "pass --counts TABLE or --no-counts."
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("block"), p.add_argument("out")
    p.add_argument("--slices", action="store_true"), p.add_argument("--shears", action="store_true")
    p.add_argument("--counts", help="table of deep_counts.py (defaults to $K/kit/cosmos2020_candels_colors.npz)")
    p.add_argument("--no-counts", action="store_true", help="keep raw SKiLLS counts without deep-field magnitude shifting")
    p.add_argument("--colors", help="COSMOS2020 color table from deep_counts.py --farmer")
    p.add_argument("--bulge-disk", action="store_true", help="decompose galaxies into a redder, rounder bulge and bluer, flatter disk")
    a = p.parse_args()
    cfg = json.load(open(a.block))
    counts = resolve_counts_path(cfg, counts=a.counts, no_counts=a.no_counts)
    main(cfg, a.out, slices if a.slices else shears if a.shears else quarter_turns,
         counts, a.colors, a.bulge_disk)
