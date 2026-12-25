"""Area of Euclid DR1's wide survey inside UNIONS: the whole tomographic footprint, and the tiles that v2.1.0-rc.2 has.

usage: overlap_area.py FOOTPRINT.npz TILES.fits PANDO_FOOTPRINT_DIR"""
import csv
from pathlib import Path
import sys

from astropy.table import Table
import healpy as hp
import numpy as np

NS = 4096
F, t, D = np.load(sys.argv[1])["fraction"], Table.read(sys.argv[2]), Path(sys.argv[3])
seen = []
for a, d, w in zip(np.array(t["RA_AVERAGE"], float), np.array(t["DEC_AVERAGE"], float), np.array(t["FILLING_FACTOR"], float)):
    if w > 0.5:
        p = hp.query_disc(NS, hp.ang2vec(a, d, lonlat=True), np.radians(0.4))
        lon, lat = hp.pix2ang(NS, p, lonlat=True)
        seen.append(p[(abs(((lon - a + 180) % 360 - 180) * np.cos(np.radians(d))) < 0.267) & (abs(lat - d) < 0.267)])
p = np.unique(np.concatenate(seen))
f, (lon, lat) = F[hp.vec2pix(512, *hp.pix2vec(NS, p))], hp.pix2ang(NS, p, lonlat=True)
have = set()
for row in csv.DictReader(open(D / "ledger.csv")):
    if row["rc2"] == "complete":
        have |= set((D / "units" / f"{row['unit']}.txt").read_text().split())
# UNIONS tile xxx.yyy: Dec = yyy/2 - 90, RA cos(Dec) = xxx/2.
y = np.rint((lat + 90) * 2).astype(int)
x = np.rint(lon * np.cos(np.radians(y / 2 - 90)) * 2).astype(int)
inside = np.array([f"{a:03d}.{b:03d}" in have for a, b in zip(x, y)])
A = hp.nside2pixarea(NS, degrees=True)
print(f"Euclid wide, Dec > 28: {len(p)*A:.0f} deg2; in UNIONS's tomographic footprint {f.sum()*A:.0f}; of which in v2.1.0-rc.2 {f[inside].sum()*A:.0f} (rc.2 has {len(have)} tiles)")
