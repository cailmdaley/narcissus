# Unrecognized blends: Narcissus against the sky

These scripts fit and test [`narcissus.observe.blends`](../../docs/tools/blends.md), and estimate what hidden blends do to a UNIONS 3×2pt analysis.
Run them from the repository root with `PYTHONPATH=src:validation/blends`; outputs go to `logs/`, which git ignores.
They use public data only: Euclid Q1 and DR1 from the [IRSA buckets](https://irsa.ipac.caltech.edu/), including the UNIONS r mosaics released with them.

| Step | Script | What it does |
|---|---|---|
| 1 | `fields.py` | Downloads strips of public tiles (0.4 GB each). `Field(tile)` reads any other DR1 wide tile into memory instead. Detects with SEP at UNIONS's settings. |
| 2 | `pairs.py logs/pairs.npz` | Draws 20,000 pairs, detects them, and fits the five numbers of `SplitModel` |
| 3 | `sky.py TILE logs/TILE.npz` | Compares one field's image, a drawn image of the same galaxies, and the rule |
| 4 | `pool.py logs/A.npz logs/B.npz ...` | Pools fields |
| 5 | `figure.py OUT.png logs/A.npz ...` | Draws the figure of the docs page |
| 6 | `effects.py` | Merges Euclid Q1's galaxies at three seeings and finds each redshift bin's change of $n(z)$, the counts, and the magnification slope. Two controls: the same pairs without merging their light, and chance pairs only |
| 7 | `s8.py PATH_TO_CROSSCHECK` | Turns the changes of $n(z)$ into a shift of $S_8$, with the forecast code of `sp_validation` |

The fields of the last test, chosen by a seeded draw before the test, are 102163917, 102160552, 102161096, and 102156639.
The figure adds 102152918, 102163952, 102162351, and 102164437, which were measured after the rule was frozen too.
