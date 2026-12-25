"""Fetch the Euclid files: the DR1 deep VIS tile whole, and of Q1's CFIS-r mosaics the rows that overlap it."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys, time, urllib.request
from astropy.io import fits
from astropy.wcs import WCS

DATA = Path.home() / "data/public/euclid"
DR1, Q1 = ("https://nasa-irsa-euclid-dr1.s3.us-east-1.amazonaws.com/dr1/", "https://nasa-irsa-euclid-q1.s3.us-east-1.amazonaws.com/q1/")
CHUNK = 8 << 20

def get(url, a, b):
    for k in range(8):
        try:
            r = urllib.request.urlopen(urllib.request.Request(url, headers={"Range": f"bytes={a}-{b-1}"}), timeout=60).read()
            if len(r) == b - a: return r
        except Exception as e: print("retry", k, e, flush=True)
        time.sleep(2 * k + 1)
    raise IOError(url)

def size(url): return int(urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=60).headers["Content-Length"])

def fetch(url, out, a=0, b=None, head=b"", tail=b""):
    if out.exists(): return print("have", out.name, flush=True)
    b = b or size(url)
    t = time.time(); part = out.with_suffix(".part")
    with ThreadPoolExecutor(8) as ex, open(part, "wb") as f:
        f.write(head)
        for r in ex.map(lambda s: get(url, s, min(s + CHUNK, b)), range(a, b, CHUNK)): f.write(r)
        f.write(tail)
    part.rename(out); print("done", out.name, f"{(b-a)/1e6:.0f} MB {(b-a)/1e6/(time.time()-t):.1f} MB/s", flush=True)

def fetch_rows(url, out, dec_lo, dec_hi):
    raw = get(url, 0, 2880 * 40)
    h = fits.Header.fromstring(raw.decode("latin1")); end = len(h.tostring())
    ny, nx, bp = h["NAXIS2"], h["NAXIS1"], abs(h["BITPIX"]) // 8
    w = WCS(h)
    y = [int(w.all_world2pix(h["CRVAL1"], d, 0)[1]) for d in (dec_lo, dec_hi)]
    y0, y1 = max(0, y[0]), min(ny, y[1])
    h["NAXIS2"] = y1 - y0; h["CRPIX2"] -= y0; h["ROW0"] = (y0, "first row kept of the archive's mosaic")
    n = (y1 - y0) * nx * bp
    fetch(url, out, end + y0 * nx * bp, end + y1 * nx * bp, h.tostring().encode("latin1"), b"\0" * (-n % 2880))

if __name__ == "__main__":
    d = DATA / "dr1/MER/101834045"
    m, c = DR1 + "MER/101834045/VIS/", DR1 + "catalogs/MER_FINAL_CATALOG/101834045/"
    for u in (c + "EUC_MER_FINAL-CAT_TILE101834045-8B89FC_20250831T162300.799048Z_00.00.fits",
              c + "EUC_MER_FINAL-MORPH-CAT_TILE101834045-7EF0C4_20250831T162259.442916Z_00.00.fits",
              m + "EUC_MER_CATALOG-PSF-VIS_TILE101834045-B21679_20250830T154842.445993Z_00.00.fits",
              m + "EUC_MER_BGSUB-MOSAIC-VIS_TILE101834045-514292_20250830T145959.190686Z_00.00.fits",
              m + "EUC_MER_MOSAIC-VIS-RMS_TILE101834045-76830C_20250829T214722.975396Z_00.00.fits"):
        fetch(u, d / u.split("/")[-1])
    q, d = Q1 + "MER/102159192/MEGACAM/", DATA / "q1/MER/102159192"
    for n in ("EUC_MER_BGSUB-MOSAIC-CFIS-R_TILE102159192-6F2476_20241024T202008.093243Z_00.00.fits",
              "EUC_MER_MOSAIC-CFIS-R-RMS_TILE102159192-821416_20241024T200226.002680Z_00.00.fits"):
        fetch_rows(q + n, d / n.replace(".fits", "_rows.fits"), 65.85, 66.15)
    n = "EUC_MER_CATALOG-PSF-CFIS-R_TILE102159192-FE8956_20241024T200226.002731Z_00.00.fits"
    fetch(q + n, d / n)
    print("ALLDONE")
