"""True u, g, i and z magnitudes of the galaxies of a pair of simulated tiles, as `draw_coadd.py` draws them: colors.py TRUTH.npz SKILLS OUT.npz, with SKILLS the folder of SKiLLS' feather files."""
import sys
from pathlib import Path

import numpy as np
import pyarrow.feather as feather

truth, skills, out = sys.argv[1:]
index = np.load(truth)["gal_SKILLS_INDEX"]
mags = {b: np.full(len(index), np.nan, "f4") for b in "ugiz"}
for path in sorted(Path(skills).glob("skills_v07Ds_input_part*.feather")):
    t = feather.read_table(path, columns=["index", *(f"{b}_SDSS_apparent_corr" for b in mags)])
    k = t["index"].to_numpy()
    order = np.argsort(k)
    at = order[np.clip(np.searchsorted(k, index, sorter=order), 0, len(k) - 1)]
    hit = k[at] == index
    for b in mags:
        mags[b][hit] = t[f"{b}_SDSS_apparent_corr"].to_numpy()[at[hit]]
np.savez(out, **mags)
print(out, "galaxies without a magnitude:", int(np.isnan(mags["i"]).sum()))
