"""Canonical schema and observable/truth allowlist for the UNIONS real-pipeline referee.

``OBSERVABLES`` is the single allowlist of columns that a real UNIONS catalogue
carries (plus features derived strictly from those observable columns of the
same arm). ``TRUTH_COLUMNS`` is the disjoint list of simulation-only columns
stored in separate ``truth/`` files and never exposed to candidate estimators.
"""

from __future__ import annotations

from pathlib import Path

CACHE_DIR = Path("/mnt/cail/unions-emu/cache")
TEST_LEDGER_PATH = Path("/mnt/cail/unions-emu/test_ledger.jsonl")
DARK_RC2_TARS_DIR = Path("/mnt/cail/unions-kit/03-dark-rc2/tiles")
BALROG_RESULTS_DIR = Path("/mnt/cail/unions-kit/02-balrog-v210-rc2/results")
BALROG_DATASETS: tuple[str, ...] = (
    "b0_balrog",
    "b3_balrog",
    "b3_balrog_rc2psf",
    "b0_syn_clean",
    "b3_syn",
)
BALROG_INJECTION_DATASETS: frozenset[str] = frozenset(
    {"b0_balrog", "b3_balrog", "b3_balrog_rc2psf"}
)
ALL_DATASETS: tuple[str, ...] = ("dark_rc2",) + BALROG_DATASETS

ARMS: tuple[str, ...] = ("1p2z", "1m2z", "1z2p", "1z2m")
BRANCHES: tuple[str, ...] = ("ns", "p1", "m1", "p2", "m2")
BRANCH_SUFFIX: dict[str, str] = {
    "ns": "NOSHEAR",
    "p1": "1P",
    "m1": "1M",
    "p2": "2P",
    "m2": "2M",
}
Z_EDGES: tuple[float, ...] = (0.1, 0.38, 0.55, 0.75, 1.2)
Z_BIN_NAMES: tuple[str, ...] = (
    "0.1<z<0.38",
    "0.38<z<0.55",
    "0.55<z<0.75",
    "0.75<z<1.2",
)
G_IN: float = 0.025
H_MCAL: float = 0.01
PIX_SCALE: float = 0.187  # CFIS MegaCam arcsec / pixel
FWHM_FROM_SIGMA: float = 2.3548200450309493  # 2 * sqrt(2 * ln 2)

# Per-branch ngmix bases (each exists for NOSHEAR, 1P, 1M, 2P, 2M).
_BRANCH_NGMIX_BASES: tuple[str, ...] = (
    "NGMIX_G1",
    "NGMIX_G2",
    "NGMIX_G1_ERR",
    "NGMIX_G2_ERR",
    "NGMIX_FLAGS",
    "NGMIX_T",
    "NGMIX_T_ERR",
    "NGMIX_T_PSF_RECONV",
    "NGMIX_FLUX",
    "NGMIX_FLUX_ERR",
)

PER_BRANCH_NGMIX_OBSERVABLES: tuple[str, ...] = tuple(
    f"{base}_{suffix}"
    for suffix in BRANCH_SUFFIX.values()
    for base in _BRANCH_NGMIX_BASES
)

# Observable columns that do not vary across metacal branches.
STATIC_OBSERVABLES: tuple[str, ...] = (
    # Positions and catalogue identifiers
    "XWIN_WORLD",
    "YWIN_WORLD",
    "TILE_ID",
    "TILE_UNIQUE_ID",
    "NUMBER",
    # Flags, masks, epoch counts
    "FLAGS",
    "PRIMARY",
    "MASK_4_Stars",
    "MASK_8_Manual",
    "MASK_64_r",
    "MASK_1024_Maximask",
    "N_EPOCH",
    "NGMIX_N_EPOCH",
    "NGMIX_N_EPOCH_FAILED",
    "NGMIX_MCAL_FLAGS",
    "NGMIX_MCAL_TYPES_FAIL",
    "NGMIX_NEIGHBOUR_FLAG",
    "NGMIX_N_EPOCH_INTERP",
    "NGMIX_IMAFLAGS_ISO",
    "NGMIX_N_EPOCH_INTERP_ISO",
    "NGMIX_MIN_DIST_INTERP",
    "NGMIX_MIN_DIST_NOISEFILL",
    # Object-level PSF properties
    "NGMIX_G1_PSF_ORIG_NOSHEAR",
    "NGMIX_G2_PSF_ORIG_NOSHEAR",
    "NGMIX_T_PSF_ORIG_NOSHEAR",
    # SExtractor photometry and shape proxies
    "MAG_AUTO",
    "MAGERR_AUTO",
    "MAG_WIN",
    "MAGERR_WIN",
    "FLUX_AUTO",
    "FLUXERR_AUTO",
    "FLUX_APER",
    "FLUXERR_APER",
    "FLUX_RADIUS",
    "SNR_WIN",
    "FWHM_IMAGE",
    "FWHM_WORLD",
    # Derived observable neighbour & tile-condition features (same arm only)
    "NEIGH_DIST_ARCSEC",
    "NEIGH_DMAG",
    "NEIGH_COUNT_2ARCSEC",
    "NEIGH_COUNT_5ARCSEC",
    "TILE_SEEING_FWHM",
    "TILE_DEPTH_MAG",
    "TILE_DET_DENSITY",
)

# THE single observable allowlist.
OBSERVABLES: tuple[str, ...] = STATIC_OBSERVABLES + PER_BRANCH_NGMIX_OBSERVABLES

# Branch-generic keys exposed to a candidate function on a single metacal branch.
BRANCH_SCALAR_KEYS: tuple[str, ...] = (
    "g1",
    "g2",
    "g1_err",
    "g2_err",
    "ngmix_flags",
    "T",
    "T_err",
    "T_psf_reconv",
    "flux",
    "flux_err",
    "snr",
    "size",
)
BRANCH_OBSERVABLE_KEYS: tuple[str, ...] = STATIC_OBSERVABLES + BRANCH_SCALAR_KEYS

# Simulation-only columns stored exclusively under truth/.
DARK_RC2_TRUTH_COLUMNS: tuple[str, ...] = (
    "G1_TRUE",
    "G2_TRUE",
    "TRUTH_ID",
    "SKILLS_INDEX",
    "Z_TRUE",
    "MAG_TRUE",
    "N_TRUTH",
    "FLUX_FRAC",
    "Z_FLUX_WEIGHTED",
    "STAR_MAG",
)

BALROG_TRUTH_COLUMNS: tuple[str, ...] = (
    "G1_TRUE",
    "G2_TRUE",
    "INJ_OBJECT_ID",
    "DETECTED",
    "INJECTED",
    "INJ_FLAG",
    "MATCH_SEP",
    "IS_GOOD_MATCH",
    "HAS_REAL_1P5",
    "MATCH_FLAG_1P5",
    "Z_TRUE",
    "MAG_TRUE",
    "HLR_TRUE",
    "SERSIC_N_TRUE",
    "FLUX_INJ_ZP30",
    "R_REAL_ARCSEC",
    "N_REAL_1P5",
    "F_REAL_1P5_AUTO",
    "F_REAL_NEAR_AUTO",
    "MAG_REAL_NEAR",
    "F_REAL_FRAC",
)

TRUTH_COLUMNS: tuple[str, ...] = tuple(
    dict.fromkeys(DARK_RC2_TRUTH_COLUMNS + BALROG_TRUTH_COLUMNS)
)

# Columns stored as int32 instead of float32 for compact lossless Parquet storage.
INT_LIKE_NGMIX_COLS: frozenset[str] = frozenset(
    {
        "NGMIX_MCAL_FLAGS",
        "NGMIX_MCAL_TYPES_FAIL",
        "NGMIX_NEIGHBOUR_FLAG",
        "NGMIX_N_EPOCH_INTERP",
        "NGMIX_N_EPOCH",
        "NGMIX_N_EPOCH_FAILED",
        "NGMIX_FLAGS_NOSHEAR",
        "NGMIX_FLAGS_1P",
        "NGMIX_FLAGS_1M",
        "NGMIX_FLAGS_2P",
        "NGMIX_FLAGS_2M",
    }
)

# Columns that stay float64 (sky positions and tile key); all other floats are float32.
FLOAT64_OBSERVABLES: frozenset[str] = frozenset({"XWIN_WORLD", "YWIN_WORLD", "TILE_ID"})

# Redundant reconvolved PSF columns deduplicated on disk when bit-equal to NOSHEAR.
REDUNDANT_T_PSF_RECONV: tuple[str, ...] = (
    "NGMIX_T_PSF_RECONV_1P",
    "NGMIX_T_PSF_RECONV_1M",
    "NGMIX_T_PSF_RECONV_2P",
    "NGMIX_T_PSF_RECONV_2M",
)
