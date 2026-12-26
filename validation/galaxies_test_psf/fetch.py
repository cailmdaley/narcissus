"""Choose wide-survey tiles of Euclid DR1 that carry the UNIONS r mosaic, by a seeded draw, and fetch what the test needs.

`fetch.py more N SEED TILE ...` draws N further tiles from the same list, without the ones named; `fetch.py lean TILE ...` leaves out the PSF stamps.
`fetch.py list` finds the tiles north of Dec 28 in Euclid's tile table and draws; `fetch.py get TILE ...` downloads
(3.7 GB a tile); `fetch.py subaru TILE` adds a deep tile's Subaru r and i.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re, sys, time, urllib.parse, urllib.request

from astropy.table import Table
import numpy as np

HOST = "https://nasa-irsa-euclid-dr1.s3.us-east-1.amazonaws.com/"
DATA = Path.home() / "data/public/euclid/dr1/MER"
CHUNK = 8 << 20
WANTED = {"MER/{}/VIS/": ("BGSUB-MOSAIC-VIS", "CATALOG-PSF-VIS"), "MER/{}/MEGACAM/": ("BGSUB-MOSAIC-CFIS-R", "CATALOG-PSF-CFIS-R"),
          "catalogs/MER_FINAL_CATALOG/{}/": ("FINAL-CAT", "FINAL-MORPH-CAT")}


def draw(n=6, seed=20261225, without=()):
    """One tile from each of ``n`` equal-number slices of right ascension: whole in VIS and in UNIONS's tomographic footprint."""
    t = Table.read("logs/dr1/overlap_tiles.fits")
    ok = (t["UNIONS_FRACTION"] > 0.95) & (t["FILLING_FACTOR"] > 0.99) & (t["MOSAIC_MASKED_FRACTION_VIS"] < 0.01) & (abs(t["VIS_EXPTIME_MEAN"] - 2280) < 250)
    t = t[ok & ~np.isin(t["TILE_INDEX"], without)]
    t.sort("RA_AVERAGE")
    rng = np.random.default_rng(seed)
    picks = [rng.choice(s) for s in np.array_split(np.arange(len(t)), n)]
    return t[rng.permutation(picks)], len(t)


def listing(prefix):
    text = urllib.request.urlopen(f"{HOST}?list-type=2&prefix={urllib.parse.quote(prefix)}", timeout=60).read().decode()
    return [(k, int(s)) for k, s in re.findall(r"<Key>([^<]+)</Key>.*?<Size>(\d+)", text)]


def part(key, a, b):
    for k in range(8):
        try:
            r = urllib.request.urlopen(urllib.request.Request(HOST + key, headers={"Range": f"bytes={a}-{b-1}"}), timeout=60).read()
            if len(r) == b - a:
                return r
        except Exception as e:
            print("retry", k, e, flush=True)
        time.sleep(2 * k + 1)
    raise IOError(key)


def newest(files):
    """One file a product, the last made: a few tiles also hold earlier runs that stopped with an empty mosaic or catalog."""
    last = {}
    for key, size in files:
        product, _, made = key.split("/")[-1].partition("_TILE")
        last[product] = max(last.get(product, ("",)), (made.split("_")[1], key, size))
    return [(key, size) for _, key, size in last.values()]


def get(tile, wanted=WANTED):
    out = DATA / str(tile)
    out.mkdir(parents=True, exist_ok=True)
    for folder, names in wanted.items():
        found = listing("dr1/" + folder.format(tile))
        for key, size in newest([f for f in found if f[0].endswith(".fits") and any(f"EUC_MER_{n}_TILE" in f[0] for n in names)]):
            name = key.split("/")[-1]
            if (out / name).exists():
                continue
            t0, tmp = time.time(), out / (name + ".part")
            with ThreadPoolExecutor(8) as ex, open(tmp, "wb") as f:
                for r in ex.map(lambda s: part(key, s, min(s + CHUNK, size)), range(0, size, CHUNK)):
                    f.write(r)
            tmp.rename(out / name)
            print(tile, name, f"{size/1e6:.0f} MB, {size/1e6/(time.time()-t0):.0f} MB/s", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "list":
        t, n = draw()
        print("from", n, "tiles")
        t["TILE_INDEX", "RA_AVERAGE", "DEC_AVERAGE", "VIS_EXPTIME_MEAN", "GAIA_MATCHES", "UNIONS_FRACTION"].pprint()
    elif sys.argv[1] == "more":
        t, n = draw(int(sys.argv[2]), int(sys.argv[3]), [int(v) for v in sys.argv[4:]])
        print("from", n, "tiles:", *t["TILE_INDEX"])
    elif sys.argv[1] == "lean":
        for tile in sys.argv[2:]:
            get(tile, {k: v[:1] if k.startswith("MER/") else v for k, v in WANTED.items()})
    elif sys.argv[1] == "subaru":  # of a deep tile, to compare a galaxy's size in r and i with VIS
        get(sys.argv[2], {"MER/{}/HSC/": ("BGSUB-MOSAIC-WISHES-R2", "CATALOG-PSF-WISHES-R2", "BGSUB-MOSAIC-WISHES-I2", "CATALOG-PSF-WISHES-I2")})
    else:
        for tile in sys.argv[2:]:
            get(tile)
