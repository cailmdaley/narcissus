"""Generate the deterministic synthetic one-tile fixture for contract tests.

Produces:
    - `truth_catalog.parquet`: 500-object UNIONS-like `cfis_megacam_r` truth catalogue
      (450 galaxies split across Sérsic and BDF profiles with 5-tier Balrog importance
      weights + 1/3 unweighted anchor and 90-deg ring-clone pair IDs, 45 point-source
      stars, and 5 quasars).
    - `exposure_table.parquet`: 3 overlapping trimmed MegaCam-like `cfis_megacam_r`
      CCDs with `-32` px overscan trim offset, and CRN seed manifest.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from narcissus.contracts import (
    CatalogMetadata,
    EllipticityType,
    ExposureMetadata,
    ExposureTable,
    MorphType,
    ObjectType,
    Reddening,
    Spin2Convention,
    TruthCatalog,
)
from narcissus.survey.surveys.unions_conditions import GAIN

TILE_RA_MIN = 253.0
TILE_RA_MAX = 253.5
TILE_DEC_MIN = 24.6
TILE_DEC_MAX = 25.1
BAND_R = "cfis_megacam_r"
SEED_MANIFEST = {
    "population": 42,
    "shot_noise": 1001,
    "background": 2002,
    "measurement": 3003,
}


def _minimal_tan_wcs(
    crval1: float, crval2: float, crpix1: float, crpix2: float, scale_deg: float
) -> str:
    cards = [
        "NAXIS   =                    2",
        "CTYPE1  = 'RA---TAN'",
        "CTYPE2  = 'DEC--TAN'",
        f"CRVAL1  = {crval1:18.10f}",
        f"CRVAL2  = {crval2:18.10f}",
        f"CRPIX1  = {crpix1:18.4f}",
        f"CRPIX2  = {crpix2:18.4f}",
        f"CD1_1   = {-scale_deg:18.12e}",
        f"CD1_2   = {0.0:18.12e}",
        f"CD2_1   = {0.0:18.12e}",
        f"CD2_2   = {scale_deg:18.12e}",
        "EQUINOX =               2000.0",
    ]
    return "\n".join(cards)


def build_one_tile_truth(n_objects: int = 500, seed: int = 42) -> TruthCatalog:
    """Build a deterministic 500-object synthetic UNIONS `cfis_megacam_r` truth catalogue."""
    rng = np.random.default_rng(seed)

    n_gal = int(0.90 * n_objects)
    n_star = int(0.09 * n_objects)
    n_qso = n_objects - n_gal - n_star

    object_id = np.arange(1, n_objects + 1, dtype=np.int64)
    object_type = np.concatenate(
        [
            np.full(n_gal, ObjectType.GALAXY, dtype=np.uint8),
            np.full(n_star, ObjectType.STAR, dtype=np.uint8),
            np.full(n_qso, ObjectType.QUASAR, dtype=np.uint8),
        ]
    )

    ra = rng.uniform(TILE_RA_MIN, TILE_RA_MAX, size=n_objects).astype(np.float64)
    dec = rng.uniform(TILE_DEC_MIN, TILE_DEC_MAX, size=n_objects).astype(np.float64)

    z_true = np.zeros(n_objects, dtype=np.float32)
    z_true[:n_gal] = rng.gamma(shape=2.5, scale=0.25, size=n_gal).astype(np.float32)
    z_true[n_gal + n_star :] = rng.uniform(0.8, 3.0, size=n_qso).astype(np.float32)

    # AB magnitudes ~ 18..24.5 converted to nanomaggies: F = 10^((22.5 - m) / 2.5)
    mags = rng.uniform(19.0, 24.5, size=n_objects)
    mags[n_gal : n_gal + n_star] = rng.uniform(17.5, 22.5, size=n_star)
    flux_r = (10.0 ** ((22.5 - mags) / 2.5)).astype(np.float32)

    e1_int = np.zeros(n_objects, dtype=np.float32)
    e2_int = np.zeros(n_objects, dtype=np.float32)
    e1_int[:n_gal] = np.clip(rng.normal(0.0, 0.25, size=n_gal), -0.8, 0.8).astype(np.float32)
    e2_int[:n_gal] = np.clip(rng.normal(0.0, 0.25, size=n_gal), -0.8, 0.8).astype(np.float32)

    gamma1 = np.zeros(n_objects, dtype=np.float32)
    gamma2 = np.zeros(n_objects, dtype=np.float32)
    kappa = np.zeros(n_objects, dtype=np.float32)
    extragal = object_type != ObjectType.STAR
    gamma1[extragal] = rng.normal(0.0, 0.02, size=int(extragal.sum())).astype(np.float32)
    gamma2[extragal] = rng.normal(0.0, 0.02, size=int(extragal.sum())).astype(np.float32)
    kappa[extragal] = rng.normal(0.0, 0.02, size=int(extragal.sum())).astype(np.float32)

    weight = np.ones(n_objects, dtype=np.float32)
    sed_id = np.full(n_objects, -1, dtype=np.int32)
    sed_id[:n_gal] = rng.integers(0, 6, size=n_gal, dtype=np.int32)
    sed_id[n_gal : n_gal + n_star] = rng.integers(100, 110, size=n_star, dtype=np.int32)
    sed_id[n_gal + n_star :] = 200

    morph_type = np.full(n_objects, MorphType.POINT, dtype=np.uint8)
    is_bdf = rng.random(n_gal) < 0.4
    morph_type[:n_gal] = np.where(is_bdf, MorphType.BDF, MorphType.SERSIC).astype(np.uint8)

    hlr = np.full(n_objects, np.nan, dtype=np.float32)
    sersic_n = np.full(n_objects, np.nan, dtype=np.float32)
    bulge_frac = np.full(n_objects, np.nan, dtype=np.float32)
    bulge_hlr = np.full(n_objects, np.nan, dtype=np.float32)

    hlr[:n_gal] = rng.lognormal(mean=np.log(0.45), sigma=0.4, size=n_gal).astype(np.float32)
    sersic_n[:n_gal] = np.where(
        is_bdf,
        1.0,
        rng.uniform(0.8, 4.0, size=n_gal),
    ).astype(np.float32)
    bulge_frac[:n_gal] = np.where(
        is_bdf,
        rng.uniform(0.1, 0.8, size=n_gal),
        0.0,
    ).astype(np.float32)
    bulge_hlr[:n_gal] = np.where(
        is_bdf,
        hlr[:n_gal] * rng.uniform(0.3, 0.8, size=n_gal),
        np.nan,
    ).astype(np.float32)

    tomo_bin = np.full(n_objects, -1, dtype=np.int16)
    tomo_bin[:n_gal] = np.digitize(z_true[:n_gal], bins=[0.3, 0.6, 0.9, 1.2]).astype(np.int16)

    # Tier 0 = 1/3 unweighted anchor; tiers 1..4 = importance-weighted tiers.
    inj_tier = np.zeros(n_objects, dtype=np.uint8)
    tier_weights = np.array([1.0, 0.6, 0.4, 0.25, 0.15], dtype=np.float32)
    n_anchor = n_gal // 3
    inj_tier[n_anchor:n_gal] = rng.integers(1, 5, size=n_gal - n_anchor, dtype=np.uint8)
    inj_weight = tier_weights[inj_tier].astype(np.float32)

    # First 40 galaxies form 20 orthogonal 90-degree ring pairs for variance reduction tests.
    pair_id = np.full(n_objects, -1, dtype=np.int64)
    rot_angle = np.zeros(n_objects, dtype=np.float32)
    n_pairs = min(20, n_gal // 2)
    for idx in range(n_pairs):
        pair_id[2 * idx] = idx
        pair_id[2 * idx + 1] = idx
        rot_angle[2 * idx] = np.float32(0.0)
        rot_angle[2 * idx + 1] = np.float32(0.5 * np.pi)

    metadata = CatalogMetadata(
        spin2=Spin2Convention.IAU,
        ellipticity_type=EllipticityType.SHEAR,
        reddening=Reddening.EXTINCTED,
        bands=(BAND_R,),
        seed_manifest=SEED_MANIFEST,
    )
    return TruthCatalog.from_arrays(
        {
            "object_id": object_id,
            "object_type": object_type,
            "ra": ra,
            "dec": dec,
            "z_true": z_true,
            "e1_int": e1_int,
            "e2_int": e2_int,
            "gamma1": gamma1,
            "gamma2": gamma2,
            "kappa": kappa,
            "weight": weight,
            "sed_id": sed_id,
            "morph_type": morph_type,
            "hlr": hlr,
            "sersic_n": sersic_n,
            "bulge_frac": bulge_frac,
            "bulge_hlr": bulge_hlr,
            "tomo_bin": tomo_bin,
            "inj_tier": inj_tier,
            "inj_weight": inj_weight,
            "pair_id": pair_id,
            "rot_angle": rot_angle,
            f"flux_{BAND_R}": flux_r,
        },
        metadata=metadata,
    )


def build_one_tile_exposures() -> ExposureTable:
    """Build a deterministic 3-exposure trimmed MegaCam-like `cfis_megacam_r` exposure table."""
    pixel_scale = 0.187
    scale_deg = pixel_scale / 3600.0
    centers = [
        (253.20, 24.80),
        (253.26, 24.86),
        (253.30, 24.90),
    ]
    half_ra = 0.28
    half_dec = 0.28

    metadata = ExposureMetadata(
        spin2=Spin2Convention.IAU,
        seed_manifest=SEED_MANIFEST,
        survey="unions_cfis",
    )
    return ExposureTable.from_columns(
        {
            "exp_id": np.array([2410001, 2410002, 2410003], dtype=np.int64),
            "ccd_id": np.array([12, 13, 14], dtype=np.int32),
            "band": [BAND_R, BAND_R, BAND_R],
            "ra_min": np.array([c[0] - half_ra for c in centers], dtype=np.float64),
            "ra_max": np.array([c[0] + half_ra for c in centers], dtype=np.float64),
            "dec_min": np.array([c[1] - half_dec for c in centers], dtype=np.float64),
            "dec_max": np.array([c[1] + half_dec for c in centers], dtype=np.float64),
            "wcs_header": [
                _minimal_tan_wcs(c[0], c[1], 1024.0, 2306.0, scale_deg) for c in centers
            ],
            "naxis1": np.array([2048, 2048, 2048], dtype=np.int32),
            "naxis2": np.array([4612, 4612, 4612], dtype=np.int32),
            "pixel_scale": np.array([pixel_scale] * 3, dtype=np.float32),
            "trim_offset_x": np.array([-32.0, -32.0, -32.0], dtype=np.float32),
            "trim_offset_y": np.array([0.0, 0.0, 0.0], dtype=np.float32),
            "zeropoint": np.array([30.00, 29.96, 30.04], dtype=np.float32),
            "exptime": np.array([300.0, 300.0, 300.0], dtype=np.float32),
            "sky_bg": np.array([245.0, 260.0, 238.0], dtype=np.float32),
            "noise_var": np.array([34.5, 38.0, 33.0], dtype=np.float32),
            "gain": np.full(3, GAIN, dtype=np.float32),
            "blank_sky_var_ratio": np.array([1.0, 1.0, 1.0], dtype=np.float32),
            "saturation_adu": np.array([32600.0, 32600.0, 32600.0], dtype=np.float32),
            "airmass": np.array([1.08, 1.15, 1.24], dtype=np.float32),
            "zenith_pa": np.array([12.0, 28.5, -18.0], dtype=np.float32),
            "mjd": np.array([59012.314, 59013.341, 59015.298], dtype=np.float64),
            "mask_flags": np.array([0, 0, 0], dtype=np.int32),
            "image_path": ["", "", ""],
            "weight_path": ["", "", ""],
            "mask_path": ["", "", ""],
            "noise_corr_path": ["", "", ""],
        },
        metadata=metadata,
    )


def main() -> None:
    out_dir = Path(__file__).resolve().parent
    build_one_tile_truth().write_parquet(out_dir / "truth_catalog.parquet")
    build_one_tile_exposures().write_parquet(out_dir / "exposure_table.parquet")


if __name__ == "__main__":
    main()
