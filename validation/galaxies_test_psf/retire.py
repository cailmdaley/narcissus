"""Keep the cutouts of a measured tile and delete its two full mosaics, which are public and can be fetched again.

usage: retire.py TILE TABLE...   (the tables that must exist first: the tile's measurements)
Kept: stars of VIS 18 to 22, and galaxies of VIS 20 to 23 without a neighbour within 2.5 arcsec, in both images; the PSF files and catalogs stay.
Refuses unless fetch.log shows that this thread downloaded the file, the cutouts read back equal to the mosaics, and no process has the file open.
"""
from pathlib import Path
import subprocess
import sys

from astropy.table import Table
import numpy as np
from scipy.spatial import cKDTree

from leftover import CUT, DATA, FIT, one, open_tile

tile, tables = sys.argv[1], sys.argv[2:]
assert tables and all(len(Table.read(t)) > 1000 and str(Table.read(t).meta["TILE"]) == tile for t in tables)
folder = DATA / tile
files = [one(folder, "*BGSUB-MOSAIC-VIS_*"), one(folder, "*BGSUB-MOSAIC-CFIS-R_*")]
fetched = [line.split()[:2] for line in open("logs/fetch.log")]
assert all([tile, f.name] in fetched for f in files), "not downloaded by this thread"

V, U, c = open_tile(tile)
xy = np.column_stack(U.pixel(np.array(c["RIGHT_ASCENSION"]), np.array(c["DECLINATION"])))
mag, p = 23.9 - 2.5 * np.log10(np.maximum(np.array(c["FLUX_DETECTION_TOTAL"], float), 1e-9)), np.array(c["POINT_LIKE_PROB"])
real = np.array(c["SPURIOUS_FLAG"]) == 0
near = np.full(len(c), 0.0)
index = np.flatnonzero(real & (mag < 27))
near[index] = cKDTree(xy[index]).query(xy[index], k=2)[0][:, 1] * 0.1
want = np.flatnonzero(real & (((p > 0.9) & (mag > 18) & (mag < 22)) | ((p < 0.1) & (mag > 20) & (mag < 23) & (near > 2.5))))
cuts = [(i, V.cut(*xy[i], CUT)[0], U.cut(*xy[i], FIT)[0]) for i in want]
cuts = [q for q in cuts if q[1] is not None and q[2] is not None]
rows = np.array([q[0] for q in cuts])
out = folder / f"cutouts_{tile}.npz"
np.savez(out, row=rows, object_id=np.array(c["OBJECT_ID"])[rows], xy=xy[rows], vis=np.array([q[1] for q in cuts], np.float32), cfis_r=np.array([q[2] for q in cuts], np.float32))

back = np.load(out)
vis, cfis = back["vis"], back["cfis_r"]
assert len(rows) > 1000 and all(np.array_equal(vis[k], q[1].astype(np.float32)) and np.array_equal(cfis[k], q[2].astype(np.float32)) for k, q in enumerate(cuts))
del V, U
others = subprocess.run(["lsof", "-t", *map(str, files)], capture_output=True, text=True).stdout.split()
assert not set(others) - {str(__import__("os").getpid())}, f"open in {others}"
with open(DATA.parent / "SOURCE.md", "a") as f:
    f.write(f"- `MER/{tile}/`: both full mosaics deleted after measurement, to free disk. Fetch them again from `MER/{tile}/VIS/{files[0].name}` and `MER/{tile}/MEGACAM/{files[1].name}` in the bucket. "
            f"`{out.name}` keeps {len(rows)} objects in microjansky at 0.1\" (VIS {CUT} pixels, CFIS-R {FIT}), `row` counting from 0 in the final catalog.\n")
for path in files:
    path.unlink()
print(tile, len(rows), "objects kept,", round(out.stat().st_size / 1e6), "MB; deleted", *[f.name for f in files])
