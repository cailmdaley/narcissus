"""Describe the 100 pairs of neighboring tiles that calibrate the shear bias of the survey.

    pairs.py SET --donors DONORS.csv --shapepipe COMMIT [--draw D]

The tiles are those of the 20 blocks of `leakage_sims/plan_blocks.py` ($K/blocks), whose exposures $K/kit/exp holds:
20 areas of the survey, each with its own star density. Each block gives five pairs of neighbors in one row of
tiles; pair 000 is 182.277 and 183.277. Half 1 (pairs 000 to 049) takes three pairs of the odd blocks and two of the
even ones, half 2 the rest, so both halves span every area and star density.

Each pair has its own seed and its own patch of SKiLLS, on a 10 x 10 grid over SKiLLS's 108 square degrees; the
halves alternate on the grid like the squares of a chessboard. A pair reads 2.7 to 3.6 degrees of SKiLLS on a side,
the reach of its exposures, but its two tiles cover 1 by 0.5 degrees, so a galaxy is measured in about one pair.

Draw D (1 by default) of the same tiles turns the galaxy catalog D - 1 times by 90 degrees and takes new seeds. Even
draws swap the halves' squares. So the draws share most of their galaxies, turned, under other PSFs and new noise.

Each pair takes after a real tile of the survey: its bands, with z from Subaru (z) or Pan-STARRS (z2), its dust, and the
noise, PSF and masks of its coadds. DONORS.csv names one for each pair (columns tile and bands, as survey/all_tiles.txt
gives them), drawn from the survey so that the set has its mix of bands and dust; they are dealt to the pairs at random.
COMMIT is the ShapePipe that will measure the pairs, whose PSF model and color terms the images take.
Writes SET/blocks/NNN.json, which says all this, and SET/pairs.csv."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from block import K, part
from narcissus.images.five_band.truth import tangent_plane

SKILLS_RA, SKILLS_DEC = (211.5, 223.5), (-4.5, 4.5)
SEED = 3000  # pair n of draw D has seed SEED + 1000 (D - 1) + n


def neighbors(tiles):
    """Pairs of tiles side by side in a row (x.yyy and x+1.yyy), every other one along each row, rows in turn."""
    rows = {}
    for t in tiles:
        x, y = t.split(".")
        rows.setdefault(y, []).append(int(x))
    per_row = [[(f"{x}.{y}", f"{x + 1}.{y}") for x in sorted(rows[y]) if x + 1 in rows[y]][::2] for y in sorted(rows)]
    # the first pair of even rows and the second of odd rows, then the others
    return [p[(r + s) % 2] for s in (0, 1) for r, p in enumerate(per_row) if len(p) > (r + s) % 2]


def half_width(cfg):
    """Half the side of the patch of sky truth.py reads, in degrees (as truth.main computes it)."""
    plane = tangent_plane(*np.mean(cfg["tile_centres"], 0))
    return max(np.abs(plane.all_world2pix(np.array(c), 0)).max() for c in cfg["exposure_corners"].values()) + 0.05


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("set", type=Path)
    ap.add_argument("--donors", type=Path, required=True)
    ap.add_argument("--shapepipe", required=True)
    ap.add_argument("--draw", type=int, default=1)
    a = ap.parse_args()
    out, turns = a.set, a.draw - 1
    seed = SEED + 1000 * turns
    (out / "blocks").mkdir(parents=True, exist_ok=True)
    halves = [[], []]
    for b in range(20):
        cfg = json.load(open(f"{K}/blocks/{b:02d}.json"))
        chosen = neighbors(cfg["tiles"])[:5]
        first = chosen[0::2] if b % 2 else chosen[1::2]
        halves[0] += [(b, p) for p in first]
        halves[1] += [(b, p) for p in chosen if p not in first]
    halves[0].sort(key=lambda bp: bp[1] != ("182.277", "183.277"))
    assert len(halves[0]) == len(halves[1]) == 50 and halves[0][0][1] == ("182.277", "183.277")

    rng = np.random.default_rng(seed)
    donors = list(csv.DictReader(a.donors.open()))
    assert len(donors) == 100, f"{a.donors} has {len(donors)} tiles for 100 pairs"
    donors = [donors[i] for i in rng.permutation(100)]
    grid = [(i, j) for j in range(10) for i in range(10)]
    cells = [[c for c in grid if (sum(c) + turns) % 2 == h] for h in (0, 1)]
    rows = []
    for h, pairs in enumerate(halves):
        for k, (b, tiles) in enumerate(pairs):
            n = 50 * h + k
            cfg = part(json.load(open(f"{K}/blocks/{b:02d}.json")), tiles)
            d = donors[n]
            if d.get("star_density"):
                cfg["star_density"] = float(d["star_density"])
            if d.get("n_exp"):
                want_n = int(d["n_exp"])
                if 1 <= want_n < 4 and want_n < len(cfg["rms"]):
                    # Keep the exposures whose focal plane best covers the pair's tiles.
                    from narcissus.images.five_band.draw_r import tile_header

                    tile_exps = [set(tile_header(t, kit_dir=K)[1]) for t in tiles]
                    ranked = sorted(cfg["rms"], key=lambda e: (-sum(e in s for s in tile_exps), e))
                    keep_e = set(ranked[:want_n])
                    cfg["rms"] = {e: v for e, v in cfg["rms"].items() if e in keep_e}
                    cfg["exposure_corners"] = {e: v for e, v in cfg["exposure_corners"].items() if e in keep_e}
            if d.get("r_seeing"):
                from narcissus.images.five_band.draw_r import tile_header

                block_iqs = [float(tile_header(t, kit_dir=K)[0].get("IQFINAL", 0.0) or 0.0) for t in tiles]
                block_iqs = [v for v in block_iqs if 0.3 < v < 1.3]
                want_iq = float(d["r_seeing"])
                if block_iqs and 0.3 < want_iq < 1.4:
                    zoom_s = float(np.clip(want_iq / float(np.median(block_iqs)), 0.78, 1.38))
                    if abs(zoom_s - 1.0) > 0.02:
                        cfg["psf_zoom"] = {e: round(zoom_s, 4) for e in cfg["rms"]}
            w = half_width(cfg)
            dec_lo, dec_hi = SKILLS_DEC[0] + w, SKILLS_DEC[1] - w
            i, j = cells[h][k]
            dec = dec_lo + (dec_hi - dec_lo) * j / 9
            ra_w = w / np.cos(np.radians(abs(dec) + w))
            ra = SKILLS_RA[0] + ra_w + (SKILLS_RA[1] - SKILLS_RA[0] - 2 * ra_w) * i / 9
            bands = [q for q in d["bands"].split(",") if q != "r"]
            cfg |= dict(donor=d["tile"], bands=bands, shapepipe=a.shapepipe, seed=seed + n, patch_centre=[round(ra, 3), round(dec, 3)], quarter_turns=turns,
                        skills=f"{K}/kit/skills/skills_v07Ds_input_part*.feather", star_magnitudes=f"{K}/kit/trial/stars_r.npz")
            json.dump(cfg, open(out / "blocks" / f"{n:03d}.json", "w"))
            rows.append(dict(pair=f"{n:03d}", half=h + 1, tiles=" ".join(tiles), block=f"{b:02d}", donor=d["tile"], bands=" ".join(bands),
                             seed=seed + n, patch_ra=round(ra, 3), patch_dec=round(dec, 3), half_width=round(w, 3),
                             exposures=len(cfg["rms"]), star_density=round(cfg["star_density"], 1)))
    with open(out / "pairs.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(), writer.writerows(rows)
    for h in (1, 2):
        mine = [r for r in rows if r["half"] == h]
        print(f"half {h}: {len(mine)} pairs, {sum('z' in r['bands'].split() for r in mine)} with Subaru z, "
              f"{sum(r['exposures'] for r in mine)} exposures, half-widths {min(r['half_width'] for r in mine)}-{max(r['half_width'] for r in mine)} deg")
