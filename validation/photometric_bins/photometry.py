"""ShapePipe's five-band photometry and photo-z of a finished tile whose other bands were drawn afterwards.

    photometry.py FINAL_CAT.hdf5 TILE R_IMAGES BANDS BUNDLE.npz OUT.parquet -j 4

FINAL_CAT is ShapePipe's catalogue of the tile, whose detections are measured again: positions, magnitudes and flags of
each object and its group of close neighbors, once. R_IMAGES holds the tile's r coadd and weight as `draw.py` writes them (SP_tiles), the coadd of the
exposures the shapes come from, and BANDS the files of `draw_coadd.py`. The calls and settings are those of ShapePipe's
workflow, without dust. OUT has Tractor's columns and frostz's, one row per object."""
import argparse
import os
import tempfile
from pathlib import Path

import h5py
import numpy as np
import pyarrow.parquet as pq

from shapepipe.modules.tractor_package.tractor import TractorPhotometry

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("catalogue", "tile", "r_images", "bands", "bundle", "out"):
        p.add_argument(name)
    p.add_argument("-j", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 1)))
    a = p.parse_args()
    with h5py.File(a.catalogue) as f:
        first = np.unique(f["NUMBER"][:], return_index=True)[1]
        objects = {k: f[k][:][first] for k in ("NUMBER", "OBJECT_ID", "XWIN_WORLD", "YWIN_WORLD", "MAG_AUTO", "FLUX_RADIUS", "FLAGS", "BLEND_ID", "STAR_FLAG")}
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for kind, name in (("image", f"CFIS.{a.tile}.r.fits"), ("weight", f"CFIS.{a.tile}.r.weight.fits")):
            (tmp / name).symlink_to(Path(a.r_images, f"CFIS_simu_{kind}-{a.tile.replace('.', '-')}.fits").resolve())
        np.savez(tmp / "objects.npz", **objects)
        TractorPhotometry(tmp / "objects.npz", a.tile, [a.bands, tmp], tmp / "tractor.parquet", bands="ugriz", n_workers=a.j, backend="cpu",
                          frostz_bundle_path=a.bundle, frostz_output_path=tmp / "frostz.parquet").process()
        table, redshifts = pq.read_table(tmp / "tractor.parquet"), pq.read_table(tmp / "frostz.parquet")
    assert table["OBJECT_ID"].equals(redshifts["OBJECT_ID"])
    for name in redshifts.column_names:
        if name not in table.column_names:
            table = table.append_column(name, redshifts[name])
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, a.out)
