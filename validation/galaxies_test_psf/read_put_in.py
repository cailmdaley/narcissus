"""How much of a PSF error put in by put_in.py comes back, for stars and for galaxies of every kind? usage: read_put_in.py OUT.json SIM.fits ...

The slope of what each object asks for on what was put in at its own place: 1 if the fit returns all of it. No star's noise enters, unlike by_kind.py,
which compares with what the neighboring stars ask for.
"""
import json
import sys

from astropy.table import Table
import numpy as np

from by_kind import SPLITS, against_stars, measure

tables, result = [Table.read(f) for f in sys.argv[2:]], {}
for t in tables:
    t["psf_e1"], t["psf_e2"], t["psf_T"] = t["put_g1"], t["put_g2"], 1 + t["put_dT"]
for number in ("shape", "size"):
    if not any(np.any(t["put_g1" if number == "shape" else "put_dT"]) for t in tables):
        continue
    names, v, C, m, count = measure(tables, "leak " + number)
    print(f"== {number}: comes back")
    r = {n: dict(slope=v[i], error=C[i, i] ** 0.5, minus_stars=v[i] - v[0], minus_stars_error=(C[i, i] + C[0, 0] - 2 * C[i, 0]) ** 0.5, count=int(count[i])) for i, n in enumerate(names)}
    for n, q in r.items():
        print(f"   {n:36s} {q['slope']:+.3f}±{q['error']:.3f}   minus stars {q['minus_stars']:+.3f}±{q['minus_stars_error']:.3f}   {q['count']}")
    p = {s: against_stars(v, C, m, use, False)[3] for s, use in [("all galaxies", [1])] + [(s, [2 + 3 * i + k for k in range(3)]) for i, s in enumerate(SPLITS)]}
    print("   p, same as stars:", {k: round(q, 4) for k, q in p.items()})
    result[number] = dict(kinds=r, p=p)
json.dump(result, open(sys.argv[1], "w"), indent=1, default=float)
