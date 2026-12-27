"""Clean angle- and subpixel-averaged synthetic pair curve m(d) from d = 0.6" to 4.5".

Tests with ~0.1 x 10^-3 precision:
  1. Unsheared pairs (uberseg vs no-uberseg): exact <1" (-) -> 1-2" (+) sign flip
  2. Co-sheared pairs (uberseg vs no-uberseg, per-image vs fixed det, 51x51 vs 101x101):
     whether pixel-discrete Voronoi uberseg has any intrinsic non-zero m on 1-3" pairs.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import galsim
import ngmix
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_neighbor_1_3_audit as mod


def run_grid():
    t0 = time.time()
    mod._init_worker([])
    seps = [0.6, 0.85, 1.15, 1.35, 1.65, 2.0, 2.5, 3.0, 3.5, 4.5]
    # Average over 8 pair angles (0, 22.5, ..., 157.5 deg) and 4 subpixel phase shifts
    angles = np.linspace(0.0, 180.0, 8, endpoint=False)
    phases = [(0.0, 0.0), (0.047, 0.0), (0.0, 0.047), (0.047, 0.047)]  # 0 and 0.25 pix

    pri = {"fr": 5.75, "mag_r": 22.0, "hlr": 0.40, "n": 1.0, "q": 0.70, "pa": 15.0}
    nbr = {"fr": 4.00, "mag_r": 22.4, "hlr": 0.35, "n": 1.0, "q": 0.75, "pa": 60.0}

    results = {}
    rng = np.random.RandomState(20261227)

    for d in seps:
        accs = {k: {"ep": [], "em": [], "rp": [], "rm": [], "deb": []}
                for k in ("unsh_ub", "unsh_no", "cosh_ub", "cosh_no", "cosh_fix", "cosh_51")}

        for ang in angles:
            rad = np.deg2rad(ang)
            dx0, dy0 = d * np.cos(rad), d * np.sin(rad)
            for ox, oy in phases:
                scene = {
                    "bin": "grid", "d_nn": d,
                    "pri": pri,
                    "nbrs": [{**nbr, "dx": dx0, "dy": dy0, "d": d}],
                }
                for rot_deg in (0.0, 90.0):
                    for sgn, g1 in ((+1, +mod.GAMMA_TRUE), (-1, -mod.GAMMA_TRUE)):
                        # Draw unsheared_pos and cosheared with subpixel shift (ox, oy)
                        for pmode, vlist in [
                            ("unsheared_pos", [("unsh_ub", True, True), ("unsh_no", False, True)]),
                            ("cosheared", [("cosh_ub", True, True), ("cosh_no", False, True), ("cosh_fix", True, False)]),
                        ]:
                            # Shift both galaxies by (ox, oy) via GalSim offset
                            obj_p = mod.make_galsim_obj(pri, rot_deg=rot_deg).shear(g1=g1, g2=0.0).shift(ox, oy)
                            a = np.deg2rad(rot_deg)
                            dx = np.cos(a) * dx0 - np.sin(a) * dy0
                            dy = np.sin(a) * dx0 + np.cos(a) * dy0
                            if pmode == "cosheared":
                                norm = 1.0 / np.sqrt(1.0 - g1 * g1)
                                dx_s, dy_s = norm * (1.0 + g1) * dx, norm * (1.0 - g1) * dy
                            else:
                                dx_s, dy_s = dx, dy
                            obj_n = mod.make_galsim_obj(nbr, rot_deg=rot_deg).shear(g1=g1, g2=0.0).shift(ox + dx_s, oy + dy_s)
                            im = galsim.Convolve(galsim.Add([obj_p, obj_n]), mod._PSF_R).drawImage(
                                nx=mod.PATCH_BIG, ny=mod.PATCH_BIG, scale=mod.SCALE_R
                            ).array

                            vr = mod.run_mcal_variants(im, mod._PSF_BIG, None, vlist, rng=rng, fixnoise=False)
                            for k, _, _ in vlist:
                                mc = vr[k]
                                if mc["noshear"] and mc["1p"] and mc["1m"]:
                                    if sgn > 0:
                                        accs[k]["ep"].append(mc["noshear"]["e1"])
                                    else:
                                        accs[k]["em"].append(mc["noshear"]["e1"])
                                    accs[k]["rp"].append(mc["1p"]["e1"])
                                    accs[k]["rm"].append(mc["1m"]["e1"])
                                    accs[k]["deb"].append(1 if mc["noshear"].get("n_nbr_det", 0) > 0 else 0)

                            if pmode == "cosheared":
                                im51 = im[mod._CROP_LO:mod._CROP_HI, mod._CROP_LO:mod._CROP_HI]
                                mc51 = mod.run_mcal_variants(im51, mod._PSF_51, None, [("c", True, True)], rng=rng, fixnoise=False)["c"]
                                if mc51["noshear"] and mc51["1p"] and mc51["1m"]:
                                    if sgn > 0:
                                        accs["cosh_51"]["ep"].append(mc51["noshear"]["e1"])
                                    else:
                                        accs["cosh_51"]["em"].append(mc51["noshear"]["e1"])
                                    accs["cosh_51"]["rp"].append(mc51["1p"]["e1"])
                                    accs["cosh_51"]["rm"].append(mc51["1m"]["e1"])
                                    accs["cosh_51"]["deb"].append(1 if mc51["noshear"].get("n_nbr_det", 0) > 0 else 0)

        row = {}
        parts = []
        for k, a in accs.items():
            dg = 0.5 * (np.mean(a["ep"]) - np.mean(a["em"])) / mod.GAMMA_TRUE
            rg = (np.mean(a["rp"]) - np.mean(a["rm"])) / (2.0 * mod.STEP)
            m = (dg / rg - 1.0) * 1e3
            row[k] = {"m_1e3": float(m), "dg": float(dg), "R": float(rg), "f_deb": float(np.mean(a["deb"]))}
            parts.append(f"{k}:{m:+6.1f}")
        results[str(d)] = row
        print(f"d={d:4.2f}\" (deb={row['cosh_ub']['f_deb']:.2f}) | " + " | ".join(parts), flush=True)

    out_path = Path(__file__).resolve().parents[1] / "results/neighbor_1_3_synthetic_grid.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"Saved {out_path} in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    run_grid()
