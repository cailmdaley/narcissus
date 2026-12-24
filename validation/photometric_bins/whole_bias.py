"""The whole shear bias of each photometric bin on the simulated tiles.

    whole_bias.py OBJECTS OUT.json [--z Z_PHOT] [--edges 0.38 0.55 0.75]

A bin's bias is how its summed weighted shapes change with the shear of the sky, over how they change between the metacalibrated images, minus 1.
An object keeps its photo-z on all five images, as in the catalog, so this counts both galaxies that change bin and the response inside
the bin. OBJECTS are the tables of `objects.py` or `release.py`. Two references are subtracted: all galaxies together, and
bins of the true redshift with the same edges. The second belongs in a prior that was measured in bins of true redshift.
With `--against`, the difference of two settings of ShapePipe on the same tiles, whose galaxies and noise are the same, so its error is smaller.
Edges are moved together by up to 0.05: less noise, and the same expectation where the bias varies slowly with redshift.
An object is left out if its shapes change by more than `BROKEN` between the metacalibrated images: detection has then shredded it into tens of
pieces on one image only, and a single one can move a bin by 5 x 10^-3. Limits from 1000 to 5000 give the same bias to 0.4 x 10^-3.
Errors and correlations delete one 5' cell of sky at a time from all simulations at once."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from bin_bias import NEAR_EDGE, PAIRS, RANGE, membership, quantile_edges, with_photoz
from score import CELLS, G, error

BROKEN = 5000  # weight x shape per unit shear, summed over an object; 99.9% of the objects stay below about 300


def sums(d, z, edges, n):
    """Per cell of sky and bin: the change of the summed shapes with the shear of the sky, and between the images."""
    m = membership(z, edges, NEAR_EDGE) if edges is not None else np.ones((len(d), 1))
    add = lambda v: np.stack([np.bincount(d["cell"], x, n) for x in (v.to_numpy()[:, None] * m).T], 1)
    sky = sum(add(d[f"P{k}"] * ((d["shear"] == a) * 1.0 - (d["shear"] == b))) for k, (a, b) in enumerate(PAIRS, 1)) / (4 * G)
    return sky, add(d["M1"] + d["M2"]) / 8


def deleted(sky, images):
    """m in full, and with each cell deleted."""
    return np.vstack([sky.sum(0) / images.sum(0), (sky.sum(0) - sky) / (images.sum(0) - images)]) - 1


def table(folder, z):
    """The columns that the sums need, of every tile and shear, with ``cell`` counted over all tiles and shredded objects left out."""
    flux = "GAAP" if z == "Z_GAAP" else "SW"
    columns = ["cell", "W", "P1", "P2", "M1", "M2", "true_Z", z, *(f"OK_{b}" for b in "ugriz"), *(f"{q}_{flux}_{b}" for q in ("FLUX", "FLUXERR") for b in "griz")]
    files = sorted(folder.glob("*.parquet"))
    d = pd.concat([pd.read_parquet(f, columns=columns).assign(shear=f.stem.split("_")[1]) for f in files], ignore_index=True)
    broken = d[["M1", "M2"]].abs().max(axis=1) > BROKEN
    tiles = sorted({f.stem.split("_")[0] for f in files})
    print(f"{folder.name}: {len(tiles)} tiles, {int((d['W'] > 0).sum() / 4)} objects per simulation, {broken.sum()} shredded objects left out of all")
    d = d[~broken].reset_index(drop=True)
    return d.assign(z=with_photoz(d, z)), tiles


def biases(d, edges, n):
    """m of all galaxies and of the four bins less the two references, in full and with each cell deleted."""
    whole, photo, true = (deleted(*sums(d, d[k], e, n)) for k, e in (("z", None), ("z", edges), ("true_Z", edges)))
    return {"all galaxies": whole, "photometric bins less all": photo - whole, "true-redshift bins less all": true - whole, "photometric bins less true-redshift bins": photo - true}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("objects", type=Path), p.add_argument("out", type=Path)
    p.add_argument("--z", default="Z_PHOT", help="Z_PHOT, or Z_GAAP from Gaussian-aperture fluxes")
    p.add_argument("--edges", type=float, nargs=3, help="inner edges of the bins; without them, bins of equal weight")
    p.add_argument("--against", type=Path, help="tables of another ShapePipe setting on the same tiles: print OBJECTS less these, with the edges of these")
    a = p.parse_args()
    d, tiles = table(a.objects, a.z)
    other = table(a.against, a.z) if a.against else None
    if other and other[1] != tiles:
        p.error("the two settings must have the same tiles")
    n, first = len(tiles) * CELLS**2, other[0] if other else d
    edges = np.array([RANGE[0], *a.edges, RANGE[1]]) if a.edges else quantile_edges(first["z"].to_numpy(), first["W"].to_numpy())
    found, used = biases(d, edges, n), np.bincount(d["cell"], minlength=n) > 0
    if other:
        found = {k: v - w for (k, v), w in zip(found.items(), biases(other[0], edges, n).values())}
    record = dict(tiles=len(tiles), edges=edges.tolist(), against=str(a.against) if other else None)
    print(f"{f'{a.objects.name} less {a.against.name}, ' if other else ''}edges {edges.round(3)}\nm x1000 of bins 1 to 4, and the correlations 12 13 14 23 24 34")
    for name, v in found.items():
        v = 1e3 * v
        e, c = np.ravel(error(v[1:], used)), np.corrcoef(v[1:][used].T) if v.shape[1] > 1 else np.eye(1)
        record[name] = dict(m=v[0].tolist(), error=e.tolist(), correlation=c.tolist())
        chi2 = f"   chi2 {v[0] @ np.linalg.solve(np.outer(e, e) * c, v[0]):.1f}" if len(e) == 4 else ""
        print(f"  {name:42s}" + "  ".join(f"{x:+6.2f} +- {y:4.2f}" for x, y in zip(v[0], e)) + "   " + " ".join(f"{x:+.2f}" for x in c[np.triu_indices(len(e), 1)]) + chi2)
    a.out.write_text(json.dumps(record, indent=1))
