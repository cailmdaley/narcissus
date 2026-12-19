# UNIONS Real-Pipeline Referee (`validation/real_pipeline`)

Compact `obs/` / `truth/` cache (`/mnt/cail/unions-emu/cache/`), frozen dark-rc2 block split (`split.json`), single exact sheared-arm scorer (`scorer.py`), baseline ladder (`baselines.json`), and UNIONS 3x2pt/shear $\sigma(S_8)$ map (`s8_map.py`).

## Load cached data

```python
from validation.real_pipeline import load_obs, load_truth, tiles_for_split

train_tiles = tiles_for_split("train")  # blocks 2,3,6,7,10,11,14,15,18,19 (200 tiles)
val_tiles = tiles_for_split("val")  # blocks 1,5,9,13,17 (100 tiles)
test_tiles = tiles_for_split("test")  # blocks 0,4,8,12,16 (100 tiles)

obs = load_obs(
    "dark_rc2",
    train_tiles[0],
    "1p2z",
    columns=["NGMIX_G1_NOSHEAR", "MAG_AUTO", "NEIGH_DIST_ARCSEC"],
)
truth = load_truth(
    "dark_rc2", train_tiles[0], "1p2z", columns=["Z_TRUE", "N_TRUTH", "TRUTH_ID"]
)
```

Rows in `obs/` and `truth/` align 1-to-1 (both carry `TILE_UNIQUE_ID`). Across arms (`1p2z` vs `1m2z`), match the same galaxy via `TRUTH_ID` (dark-rc2/syn) or `INJ_OBJECT_ID` (Balrog). Note: in Balrog arm parquets only matched injections are present, so `NEIGH_*` sees injection-to-injection neighbours only.

## Score a candidate weight or estimator

```python
import numpy as np
from validation.real_pipeline import (
    metacal_select,
    preselect_mask,
    score_candidate,
    compare_candidates,
    predict_s8_from_scorer,
)


def my_weight(obs):  # obs is one metacal branch of one arm (observables only!)
    sel = preselect_mask(obs) & metacal_select(obs, snr_min=10.0, size_min=0.4)
    return np.where(sel, 1.0 / (0.26**2 + obs["g1_err"] ** 2 + obs["g2_err"] ** 2), 0.0)


res_val = score_candidate(my_weight, dataset="dark_rc2", split="val", name="my_weight")
res_test = score_candidate(
    my_weight, dataset="dark_rc2", split="test", name="my_weight"
)
res_brg = score_candidate(my_weight, dataset="balrog_combined40", name="my_weight")
```

Return either `w` (`>= 0`, shape `(n,)`) or `(w, e_hat)` (`e_hat` shape `(2, n)`). Every test-block call logs to `/mnt/cail/unions-emu/test_ledger.jsonl`. Use `compare_candidates(res_a, res_b)` for paired jackknife differences and `predict_s8_from_scorer(res_test, release_test, m_prior=0.01, delta_m=...)` for $(\sigma(S_8), \Delta S_8)$.
