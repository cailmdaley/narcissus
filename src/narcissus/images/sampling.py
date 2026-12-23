"""Balrog paired-arm `TruthCatalog` sampler on a UNIONS tile hexagonal MixedGrid.

Places galaxies (from SKiLLS) and pure delta-function stars (from TRILEGAL) on a
20-arcsec hexagonal lattice with a 250-pixel pre-shear tile-edge buffer, 5-tier
importance weighting reserving a 1/3 unweighted anchor, and locked CRN seeds across
`noshear`, `1p`, `1m`, `mag_p`, and `dark` arms.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Literal
import zlib

import numpy as np
import pyarrow as pa
from scipy.spatial import cKDTree

from narcissus.contracts import (
    CatalogMetadata,
    EllipticityType,
    MorphType,
    ObjectType,
    Reddening,
    Spin2Convention,
    TruthCatalog,
)
from narcissus.survey.surveys.unions_tiles import (
    UNIONS_BAND_R,
    GalaxyParentPool,
    StarParentPool,
    TileCoverage,
    TileGeometry,
)


@dataclass(frozen=True)
class ImportanceTierSpec:
    """Definition of one Balrog importance-sampling tier."""

    tier_id: int
    name: str
    fraction: float
    mag_cut: float | None = None
    mag_width: float = 0.30
    z_min: float | None = None
    z_width: float = 0.15


# DES Y6-inspired 5-tier scheme adapted to UNIONS cfis_megacam_r:
# 1/3 unweighted anchor (tier 0) + four 1/6 importance-weighted tiers (tiers 1..4).
DEFAULT_BALROG_TIERS: tuple[ImportanceTierSpec, ...] = (
    ImportanceTierSpec(tier_id=0, name="unweighted_anchor", fraction=1.0 / 3.0),
    ImportanceTierSpec(
        tier_id=1, name="lss_bright", fraction=1.0 / 6.0, mag_cut=21.5, mag_width=0.30
    ),
    ImportanceTierSpec(
        tier_id=2, name="lss_mid", fraction=1.0 / 6.0, mag_cut=22.5, mag_width=0.30
    ),
    ImportanceTierSpec(
        tier_id=3, name="wl_source", fraction=1.0 / 6.0, mag_cut=24.0, mag_width=0.30
    ),
    ImportanceTierSpec(
        tier_id=4,
        name="wl_highz",
        fraction=1.0 / 6.0,
        mag_cut=24.8,
        mag_width=0.30,
        z_min=0.70,
        z_width=0.15,
    ),
)


def ab_mag_to_nanomaggies(mag: np.ndarray) -> np.ndarray:
    """Convert AB magnitudes to linear nanomaggies (`m_AB = 22.5 - 2.5 log10 F_nmgy`)."""
    return np.power(10.0, (22.5 - np.asarray(mag, dtype=np.float64)) / 2.5).astype(np.float32)


def build_seed_manifest(seed: int, tile_id: str) -> dict[str, int]:
    """Derive deterministic per-stage 31-bit integer seeds locked across all paired arms."""
    tile_hash = zlib.crc32(tile_id.encode("utf-8")) & 0xFFFFFFFF
    ss = np.random.SeedSequence([int(seed), int(tile_hash)])
    stage_names = (
        "layout",
        "population",
        "orientation",
        "shot_noise",
        "background",
        "measurement",
    )
    children = ss.spawn(len(stage_names))
    manifest: dict[str, int] = {"master": int(seed)}
    for name, child in zip(stage_names, children, strict=True):
        manifest[name] = int(child.generate_state(1, dtype=np.uint32)[0] & 0x7FFFFFFF)
    return manifest


def _tile_object_id_base(tile_id: str) -> int:
    parts = tile_id.split(".")
    if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
        return (int(parts[0]) * 1000 + int(parts[1])) * 1_000_000
    return (zlib.crc32(tile_id.encode("utf-8")) % 1_000_000) * 1_000_000


def generate_hex_grid_pixels(
    naxis1: int,
    naxis2: int,
    *,
    spacing_px: float,
    edge_buffer_px: int = 250,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a randomly rotated/shifted equilateral hex lattice inside the buffered tile."""
    x_min = float(edge_buffer_px)
    x_max = float(naxis1 - 1 - edge_buffer_px)
    y_min = float(edge_buffer_px)
    y_max = float(naxis2 - 1 - edge_buffer_px)
    if x_max <= x_min or y_max <= y_min:
        raise ValueError(
            f"edge_buffer_px={edge_buffer_px} leaves no interior area for tile ({naxis1}, {naxis2})."
        )

    cx = 0.5 * (naxis1 - 1)
    cy = 0.5 * (naxis2 - 1)
    # Random orientation within the 60-deg symmetry sector and random unit-cell phase.
    theta = float(rng.uniform(0.0, math.pi / 3.0))
    phase_u, phase_v = rng.uniform(0.0, 1.0, size=2)

    a1 = np.array([spacing_px * math.cos(theta), spacing_px * math.sin(theta)], dtype=np.float64)
    a2 = np.array(
        [
            spacing_px * math.cos(theta + math.pi / 3.0),
            spacing_px * math.sin(theta + math.pi / 3.0),
        ],
        dtype=np.float64,
    )

    # Bounding index radius guaranteed to cover the full rotated rectangle.
    half_diag = 0.5 * math.hypot(x_max - x_min, y_max - y_min)
    n_steps = int(math.ceil(half_diag / (spacing_px * math.sqrt(3.0) / 2.0))) + 2
    grid_i = np.arange(-n_steps, n_steps + 1, dtype=np.float64) + phase_u
    grid_j = np.arange(-n_steps, n_steps + 1, dtype=np.float64) + phase_v
    ii, jj = np.meshgrid(grid_i, grid_j, indexing="ij")

    x = cx + ii.ravel() * a1[0] + jj.ravel() * a2[0]
    y = cy + ii.ravel() * a1[1] + jj.ravel() * a2[1]

    inside = (x >= x_min) & (x <= x_max) & (y >= y_min) & (y <= y_max)
    return x[inside], y[inside]


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(np.clip(x, -60.0, 60.0)))


def _tier_scores(galaxies: GalaxyParentPool, tier: ImportanceTierSpec) -> np.ndarray:
    """Evaluate non-negative selection scores `s_t(j) in [0, 1]` on the parent pool."""
    n = len(galaxies)
    if tier.mag_cut is None and tier.z_min is None:
        return np.ones(n, dtype=np.float64)

    prob = np.ones(n, dtype=np.float64)
    if tier.mag_cut is not None:
        prob *= _sigmoid((galaxies.mag_r.astype(np.float64) - tier.mag_cut) / tier.mag_width)
    if tier.z_min is not None:
        prob *= _sigmoid((tier.z_min - galaxies.z_true.astype(np.float64)) / tier.z_width)
    return prob


def _allocate_tier_counts(n_gal: int, tiers: tuple[ImportanceTierSpec, ...]) -> list[int]:
    fracs = np.array([t.fraction for t in tiers], dtype=np.float64)
    if not np.isclose(np.sum(fracs), 1.0, atol=1e-6):
        raise ValueError(f"Tier fractions must sum to 1.0, got {np.sum(fracs):.6f}.")
    raw = fracs * n_gal
    counts = np.floor(raw).astype(int)
    remainder = n_gal - int(np.sum(counts))
    if remainder > 0:
        order = np.argsort(-(raw - counts))
        counts[order[:remainder]] += 1
    return [int(c) for c in counts]


def _sample_indices(scores: np.ndarray, size: int, rng: np.random.Generator) -> np.ndarray:
    """Sample `size` indices from the parent pool proportional to `scores`."""
    if np.all(scores == 1.0):
        return rng.integers(0, len(scores), size=size)

    cdf = np.cumsum(scores, dtype=np.float64)
    total = float(cdf[-1])
    if total <= 0.0:
        raise ValueError("Importance tier has zero total weight on the parent pool.")
    cdf /= total
    cdf[-1] = 1.0
    idx = np.searchsorted(cdf, rng.random(size), side="right")
    return np.clip(idx, 0, len(scores) - 1)


# @sc [decision:images_and_psf.balrog_sampling_scheme]
def sample_tile_balrog(
    tile: TileGeometry,
    galaxies: GalaxyParentPool,
    stars: StarParentPool,
    *,
    seed: int = 42,
    grid_spacing_arcsec: float = 20.0,
    edge_buffer_px: int = 250,
    star_fraction: float = 0.10,
    tiers: tuple[ImportanceTierSpec, ...] = DEFAULT_BALROG_TIERS,
    band: str = UNIONS_BAND_R,
    reddening: Reddening = Reddening.EXTINCTED,
) -> TruthCatalog:
    """Sample a Balrog `TruthCatalog` on a UNIONS tile 20\" HexGrid/MixedGrid.

    Returns the unsheared (`noshear`) base catalogue with `prelensed_ra`/`prelensed_dec`
    initialized to `(ra, dec)` and a deterministic CRN `seed_manifest`.
    """
    if not (0.0 <= star_fraction <= 1.0):
        raise ValueError(f"star_fraction must be in [0, 1], got {star_fraction!r}.")
    if len(galaxies) == 0:
        raise ValueError("GalaxyParentPool is empty.")
    if star_fraction > 0.0 and len(stars) == 0:
        raise ValueError("StarParentPool is empty while star_fraction > 0.")

    seed_manifest = build_seed_manifest(seed, tile.tile_id)
    rng_layout = np.random.default_rng(seed_manifest["layout"])
    rng_pop = np.random.default_rng(seed_manifest["population"])
    rng_orient = np.random.default_rng(seed_manifest["orientation"])

    spacing_px = float(grid_spacing_arcsec) / float(tile.pixel_scale)
    x_px, y_px = generate_hex_grid_pixels(
        tile.naxis1,
        tile.naxis2,
        spacing_px=spacing_px,
        edge_buffer_px=edge_buffer_px,
        rng=rng_layout,
    )
    n_total = x_px.shape[0]
    ra, dec = tile.wcs.pixel_to_sky(x_px, y_px)

    # MixedGrid: uniformly interleave 10% delta-stars and 5 galaxy tiers across the hex sites.
    site_perm = rng_pop.permutation(n_total)
    n_star = int(round(star_fraction * n_total))
    n_gal = n_total - n_star

    star_sites = site_perm[:n_star]
    gal_sites = site_perm[n_star:]

    object_id = _tile_object_id_base(tile.tile_id) + np.arange(1, n_total + 1, dtype=np.int64)
    object_type = np.full(n_total, int(ObjectType.GALAXY), dtype=np.uint8)
    z_true = np.zeros(n_total, dtype=np.float32)
    flux = np.zeros(n_total, dtype=np.float32)
    e1_int = np.zeros(n_total, dtype=np.float32)
    e2_int = np.zeros(n_total, dtype=np.float32)
    gamma1 = np.zeros(n_total, dtype=np.float32)
    gamma2 = np.zeros(n_total, dtype=np.float32)
    kappa = np.zeros(n_total, dtype=np.float32)
    weight = np.ones(n_total, dtype=np.float32)
    sed_id = np.full(n_total, -1, dtype=np.int32)
    morph_type = np.full(n_total, int(MorphType.SERSIC), dtype=np.uint8)
    hlr = np.full(n_total, np.nan, dtype=np.float32)
    sersic_n = np.full(n_total, np.nan, dtype=np.float32)
    bulge_frac = np.full(n_total, np.nan, dtype=np.float32)
    bulge_hlr = np.full(n_total, np.nan, dtype=np.float32)
    tomo_bin = np.full(n_total, -1, dtype=np.int16)
    inj_tier = np.zeros(n_total, dtype=np.uint8)
    inj_weight = np.ones(n_total, dtype=np.float32)
    pair_id = np.full(n_total, -1, dtype=np.int64)
    rot_angle = np.zeros(n_total, dtype=np.float32)
    parent_id = np.full(n_total, -1, dtype=np.int64)

    # Populate pure delta-function stars (ObjectType.STAR, MorphType.POINT, zero ellipticity).
    if n_star > 0:
        star_idx = rng_pop.integers(0, len(stars), size=n_star)
        object_type[star_sites] = int(ObjectType.STAR)
        morph_type[star_sites] = int(MorphType.POINT)
        flux[star_sites] = ab_mag_to_nanomaggies(stars.mag_r[star_idx])
        parent_id[star_sites] = stars.parent_id[star_idx]

    # Populate 5-tier importance-weighted SKiLLS galaxies with Balance-Heuristic MIS weights:
    # inj_weight(j) = p_base(j) / q_mix(j) = 1 / sum_t (pi_t * s_t(j) / mean(s_t)),
    # strictly bounded above by 1 / pi_0 (~3.0) because tier 0 is the 1/3 unweighted anchor.
    if n_gal > 0:
        tier_counts = _allocate_tier_counts(n_gal, tiers)
        q_mix_rel = np.zeros(len(galaxies), dtype=np.float64)
        sampled_blocks: list[tuple[np.ndarray, np.ndarray, int]] = []
        cursor = 0
        for tier, count in zip(tiers, tier_counts, strict=True):
            scores = _tier_scores(galaxies, tier)
            mean_score = float(np.mean(scores))
            if count > 0:
                q_mix_rel += (count / float(n_gal)) * (scores / mean_score)
                sites = gal_sites[cursor : cursor + count]
                cursor += count
                g_idx = _sample_indices(scores, count, rng_pop)
                sampled_blocks.append((sites, g_idx, tier.tier_id))

        for sites, g_idx, tier_id in sampled_blocks:
            count = sites.shape[0]
            q = galaxies.q[g_idx].astype(np.float64)
            g_mod = (1.0 - q) / (1.0 + q)
            pa_rad = rng_orient.uniform(0.0, math.pi, size=count)

            z_true[sites] = galaxies.z_true[g_idx]
            flux[sites] = ab_mag_to_nanomaggies(galaxies.mag_r[g_idx])
            e1_int[sites] = (g_mod * np.cos(2.0 * pa_rad)).astype(np.float32)
            e2_int[sites] = (g_mod * np.sin(2.0 * pa_rad)).astype(np.float32)
            hlr[sites] = galaxies.hlr[g_idx]
            sersic_n[sites] = galaxies.sersic_n[g_idx]
            bulge_frac[sites] = np.float32(0.0)
            inj_tier[sites] = np.uint8(tier_id)
            inj_weight[sites] = (1.0 / q_mix_rel[g_idx]).astype(np.float32)
            parent_id[sites] = galaxies.parent_id[g_idx]

    metadata = CatalogMetadata(
        spin2=Spin2Convention.IAU,
        ellipticity_type=EllipticityType.SHEAR,
        reddening=reddening,
        bands=(band,),
        seed_manifest=seed_manifest,
    )
    return TruthCatalog.from_arrays(
        {
            "object_id": object_id,
            "object_type": object_type,
            "ra": ra,
            "dec": dec,
            "prelensed_ra": ra.copy(),
            "prelensed_dec": dec.copy(),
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
            "parent_id": parent_id,
            f"flux_{band}": flux,
        },
        metadata=metadata,
    )


def with_zero_flux(truth: TruthCatalog) -> TruthCatalog:
    """Return a paired `dark` arm with all band fluxes set to zero and all other fields locked."""
    updated = truth.table
    zeros = pa.array(np.zeros(len(truth), dtype=np.float32), type=pa.float32())
    for band in truth.metadata.bands:
        col = f"flux_{band}"
        idx = updated.schema.get_field_index(col)
        updated = updated.set_column(idx, col, zeros)
    return TruthCatalog(table=updated, metadata=truth.metadata)


def _with_shear_slice(truth: TruthCatalog, shear_slice: np.ndarray) -> TruthCatalog:
    arr = pa.array(np.asarray(shear_slice, dtype=np.int16), type=pa.int16())
    updated = truth._with_column(truth.table, "shear_slice", arr)
    return TruthCatalog(table=updated, metadata=truth.metadata)


def assign_shear_slices(
    truth: TruthCatalog,
    z_slices: Sequence[tuple[float, float]],
) -> np.ndarray:
    """Assign each extragalactic row to its 0-indexed `[z_lo, z_hi)` slice (`-1` for stars/outside)."""
    z = truth["z_true"].astype(np.float64)
    extragal = truth["object_type"] != int(ObjectType.STAR)
    out = np.full(len(truth), -1, dtype=np.int16)
    for alpha, (z_lo, z_hi) in enumerate(z_slices):
        in_slice = extragal & (z >= float(z_lo)) & (z < float(z_hi))
        out[in_slice] = np.int16(alpha)
    return out


def with_slice_shear(
    truth: TruthCatalog,
    z_range: tuple[float, float],
    dg1: float,
    dg2: float = 0.0,
    *,
    background_dg1: float = 0.0,
    background_dg2: float = 0.0,
    shear_positions: bool = True,
    tangent_center: tuple[float | np.ndarray, float | np.ndarray] | None = None,
) -> TruthCatalog:
    """Apply `(dg1, dg2)` only to extragalactic rows with `z_range[0] <= z_true < z_range[1]`.

    Optionally applies `(background_dg1, background_dg2)` to extragalactic rows outside
    `z_range` (for DES Y3 `minus`-background mode). Stars are never sheared or moved.
    """
    z = truth["z_true"].astype(np.float64)
    in_slice = (z >= float(z_range[0])) & (z < float(z_range[1]))
    out = truth.with_added_shear(
        dg1,
        dg2,
        shear_positions=shear_positions,
        tangent_center=tangent_center,
        mask=in_slice,
    )
    if background_dg1 != 0.0 or background_dg2 != 0.0:
        out = out.with_added_shear(
            background_dg1,
            background_dg2,
            shear_positions=shear_positions,
            tangent_center=tangent_center,
            mask=~in_slice,
        )
    return out


def make_paired_arms(
    truth_base: TruthCatalog,
    *,
    tangent_center: tuple[float | np.ndarray, float | np.ndarray],
    dg1: float = 0.025,
    dg2: float = 0.0,
    dkappa: float = 0.01,
    z_slice: tuple[float, float] | None = None,
    shear_positions: bool = True,
    include_g2_arms: bool = False,
) -> dict[str, TruthCatalog]:
    """Build CRN paired Balrog arms (`noshear`, `1p`, `1m`, optional `2p`/`2m`, `mag_p`, `dark`).

    - `1p` / `1m`: extragalactic shear `(±dg1, ±dg2)` with optional gnomonic position shearing
      around `tangent_center` (set `shear_positions=False` for exact real-sky CRN cancellation;
      stars are always unmoved and unsheared). When `z_slice=(z_lo, z_hi)` is given, only galaxies
      with `z_lo <= z_true < z_hi` receive the shear and position displacement, and `shear_slice`
      is recorded (`0` inside the slice, `-1` outside/stars).
    - `2p` / `2m` (when `include_g2_arms=True`): orthogonal shear `(0, ±dg1)` for isotropic `m_iso`.
    - `mag_p`: extragalactic `dkappa` added while keeping pre-magnification `flux_<band>` and
      `hlr` unmutated so `images.injection` applies magnification once without double-counting.
    - `dark`: zero flux in all bands with locked positions, IDs, and CRN `seed_manifest`.
    """
    g2_amp = dg1 if dg2 == 0.0 else dg2
    if z_slice is None:
        arms: dict[str, TruthCatalog] = {
            "noshear": truth_base,
            "1p": truth_base.with_added_shear(
                +dg1, +dg2, shear_positions=shear_positions, tangent_center=tangent_center
            ),
            "1m": truth_base.with_added_shear(
                -dg1, -dg2, shear_positions=shear_positions, tangent_center=tangent_center
            ),
        }
        if include_g2_arms:
            arms["2p"] = truth_base.with_added_shear(
                0.0, +g2_amp, shear_positions=shear_positions, tangent_center=tangent_center
            )
            arms["2m"] = truth_base.with_added_shear(
                0.0, -g2_amp, shear_positions=shear_positions, tangent_center=tangent_center
            )
        arms["mag_p"] = truth_base.with_magnification(dkappa)
        arms["dark"] = with_zero_flux(truth_base)
        return arms

    base = _with_shear_slice(truth_base, assign_shear_slices(truth_base, [z_slice]))
    arms = {
        "noshear": base,
        "1p": with_slice_shear(
            base, z_slice, +dg1, +dg2, shear_positions=shear_positions, tangent_center=tangent_center
        ),
        "1m": with_slice_shear(
            base, z_slice, -dg1, -dg2, shear_positions=shear_positions, tangent_center=tangent_center
        ),
    }
    if include_g2_arms:
        arms["2p"] = with_slice_shear(
            base, z_slice, 0.0, +g2_amp, shear_positions=shear_positions, tangent_center=tangent_center
        )
        arms["2m"] = with_slice_shear(
            base, z_slice, 0.0, -g2_amp, shear_positions=shear_positions, tangent_center=tangent_center
        )
    arms["mag_p"] = base.with_magnification(dkappa)
    arms["dark"] = with_zero_flux(base)
    return arms


def make_zslice_arms(
    truth_base: TruthCatalog,
    z_slices: Sequence[tuple[float, float]],
    *,
    tangent_center: tuple[float | np.ndarray, float | np.ndarray],
    g_in: float = 0.025,
    components: Sequence[int] = (1, 2),
    background: Literal["minus", "zero", "noshear"] = "minus",
    shear_positions: bool = True,
) -> dict[str, TruthCatalog]:
    """Build paired constant-shear and true-redshift-sliced arms for joint `(m, n(z))` calibration.

    Stamps `shear_slice` (`0..K-1` for extragalactic rows in each `[z_lo, z_hi)` slice, `-1` for
    stars and out-of-range rows) onto every arm. Always includes `"noshear"` and constant-shear
    arms (`"1p"`, `"1m"`, `"2p"`, `"2m"` for the requested `components`).

    Slice arms follow `background`:
    - `"minus"` (DES Y3 / UNIONS pilot): `"{c}p_z{a}"` applies `+g_in` inside slice `a` and
      `-g_in` to all other extragalactic galaxies (differenced against `"{c}m"` for `dg = 2 g_in`).
    - `"zero"`: paired `"{c}p_z{a}"` (`+g_in` in slice `a`, `0` outside) and `"{c}m_z{a}"`
      (`-g_in` in slice `a`, `0` outside) for `dg = 2 g_in`.
    - `"noshear"`: one-sided `"{c}p_z{a}"` (`+g_in` in slice `a`, `0` outside), differenced
      against `"noshear"` for `dg = g_in`.
    """
    slices = tuple((float(lo), float(hi)) for lo, hi in z_slices)
    base = _with_shear_slice(truth_base, assign_shear_slices(truth_base, slices))
    arms: dict[str, TruthCatalog] = {"noshear": base}

    for comp in components:
        dg = (g_in, 0.0) if comp == 1 else (0.0, g_in)
        arms[f"{comp}p"] = base.with_added_shear(
            +dg[0], +dg[1], shear_positions=shear_positions, tangent_center=tangent_center
        )
        arms[f"{comp}m"] = base.with_added_shear(
            -dg[0], -dg[1], shear_positions=shear_positions, tangent_center=tangent_center
        )
        for alpha, z_range in enumerate(slices):
            if background == "minus":
                arms[f"{comp}p_z{alpha}"] = with_slice_shear(
                    base,
                    z_range,
                    +dg[0],
                    +dg[1],
                    background_dg1=-dg[0],
                    background_dg2=-dg[1],
                    shear_positions=shear_positions,
                    tangent_center=tangent_center,
                )
            elif background == "zero":
                arms[f"{comp}p_z{alpha}"] = with_slice_shear(
                    base,
                    z_range,
                    +dg[0],
                    +dg[1],
                    shear_positions=shear_positions,
                    tangent_center=tangent_center,
                )
                arms[f"{comp}m_z{alpha}"] = with_slice_shear(
                    base,
                    z_range,
                    -dg[0],
                    -dg[1],
                    shear_positions=shear_positions,
                    tangent_center=tangent_center,
                )
            elif background == "noshear":
                arms[f"{comp}p_z{alpha}"] = with_slice_shear(
                    base,
                    z_range,
                    +dg[0],
                    +dg[1],
                    shear_positions=shear_positions,
                    tangent_center=tangent_center,
                )
            else:
                raise ValueError(
                    f"Unsupported background={background!r}; expected 'minus', 'zero', or 'noshear'."
                )
    return arms


def _pixel_bounds(tile: TileGeometry, truth: TruthCatalog) -> dict[str, float]:
    x, y = tile.wcs.sky_to_pixel(truth["ra"], truth["dec"])
    min_edge = float(
        min(
            np.min(x),
            (tile.naxis1 - 1) - np.max(x),
            np.min(y),
            (tile.naxis2 - 1) - np.max(y),
        )
    )
    return {
        "x_min": float(np.min(x)),
        "x_max": float(np.max(x)),
        "y_min": float(np.min(y)),
        "y_max": float(np.max(y)),
        "min_edge_distance_px": min_edge,
    }


def build_qa_summary(
    tile: TileGeometry,
    arms: dict[str, TruthCatalog],
    *,
    galaxies: GalaxyParentPool | None = None,
    stars: StarParentPool | None = None,
    coverage: TileCoverage | None = None,
    grid_spacing_arcsec: float = 20.0,
    edge_buffer_px: int = 250,
    dg1: float = 0.025,
    dkappa: float = 0.01,
) -> dict[str, Any]:
    """Compute a JSON-serializable QA summary verifying geometry, population, and paired arms."""
    base = arms["noshear"]
    band = base.metadata.bands[0]
    flux_col = f"flux_{band}"

    obj_type = base["object_type"]
    is_star = obj_type == int(ObjectType.STAR)
    is_gal = obj_type == int(ObjectType.GALAXY)
    n_total = len(base)
    n_gal = int(np.sum(is_gal))
    n_star = int(np.sum(is_star))

    # Nearest-neighbor separation on the hex grid in tangent-plane arcsec.
    x0, y0 = tile.wcs.sky_to_pixel(base["ra"], base["dec"])
    tree = cKDTree(np.column_stack([x0, y0]))
    dists_px, _ = tree.query(np.column_stack([x0, y0]), k=2)
    min_sep_arcsec = float(np.min(dists_px[:, 1]) * tile.pixel_scale)
    med_sep_arcsec = float(np.median(dists_px[:, 1]) * tile.pixel_scale)

    mag_all = 22.5 - 2.5 * np.log10(np.maximum(base[flux_col].astype(np.float64), 1e-30))
    tiers_summary: dict[str, dict[str, Any]] = {}
    inj_tier = base["inj_tier"]
    inj_weight = base["inj_weight"]
    for t in sorted(int(v) for v in np.unique(inj_tier[is_gal])):
        m = is_gal & (inj_tier == t)
        tiers_summary[str(t)] = {
            "count": int(np.sum(m)),
            "galaxy_fraction": float(np.sum(m) / max(n_gal, 1)),
            "inj_weight_min": float(np.min(inj_weight[m])),
            "inj_weight_median": float(np.median(inj_weight[m])),
            "inj_weight_max": float(np.max(inj_weight[m])),
            "mag_r_q10_q50_q90": [float(v) for v in np.percentile(mag_all[m], [10, 50, 90])],
            "z_true_median": float(np.median(base["z_true"][m])),
        }

    # Verify paired arms.
    arm_1p = arms["1p"]
    arm_1m = arms["1m"]
    arm_mag = arms["mag_p"]
    arm_dark = arms["dark"]

    cos_dec = np.cos(np.deg2rad(base["dec"]))
    shift_1p_arcsec = (
        np.hypot((arm_1p["ra"] - base["ra"]) * cos_dec, arm_1p["dec"] - base["dec"]) * 3600.0
    )
    shift_1m_arcsec = (
        np.hypot((arm_1m["ra"] - base["ra"]) * cos_dec, arm_1m["dec"] - base["dec"]) * 3600.0
    )
    star_max_1p_deg = float(
        max(
            np.max(np.abs(arm_1p["ra"][is_star] - base["ra"][is_star])),
            np.max(np.abs(arm_1p["dec"][is_star] - base["dec"][is_star])),
        )
        if n_star
        else 0.0
    )
    star_max_1m_deg = float(
        max(
            np.max(np.abs(arm_1m["ra"][is_star] - base["ra"][is_star])),
            np.max(np.abs(arm_1m["dec"][is_star] - base["dec"][is_star])),
        )
        if n_star
        else 0.0
    )
    mu_mag = arm_mag.magnification()

    summary: dict[str, Any] = {
        "tile_id": tile.tile_id,
        "tile_geometry": {
            "naxis1": tile.naxis1,
            "naxis2": tile.naxis2,
            "pixel_scale_arcsec": tile.pixel_scale,
            "tangent_center_deg": list(tile.tangent_center),
            "ra_bounds_deg": list(tile.ra_bounds),
            "dec_bounds_deg": list(tile.dec_bounds),
            "n_history_exposures": len(tile.exposure_ids),
            "exposure_ids": list(tile.exposure_ids),
        },
        "sampling_config": {
            "band": band,
            "spin2": base.metadata.spin2.value,
            "ellipticity_type": base.metadata.ellipticity_type.value,
            "reddening": base.metadata.reddening.value,
            "grid_spacing_arcsec": grid_spacing_arcsec,
            "edge_buffer_px": edge_buffer_px,
            "dg1": dg1,
            "dkappa": dkappa,
            "seed_manifest": dict(base.metadata.seed_manifest or {}),
        },
        "population_summary": {
            "n_total": n_total,
            "n_galaxies": n_gal,
            "n_stars": n_star,
            "star_fraction": float(n_star / max(n_total, 1)),
            "unweighted_galaxy_fraction": float(np.mean(inj_tier[is_gal] == 0)) if n_gal else 0.0,
            "min_pair_sep_arcsec": min_sep_arcsec,
            "median_nn_sep_arcsec": med_sep_arcsec,
            "galaxy_hlr_q05_q50_q95_arcsec": (
                [float(v) for v in np.percentile(base["hlr"][is_gal], [5, 50, 95])]
                if n_gal
                else []
            ),
            "galaxy_mag_q05_q50_q95": (
                [float(v) for v in np.percentile(mag_all[is_gal], [5, 50, 95])] if n_gal else []
            ),
            "star_mag_q05_q50_q95": (
                [float(v) for v in np.percentile(mag_all[is_star], [5, 50, 95])] if n_star else []
            ),
            "tiers": tiers_summary,
        },
        "pixel_bounds": {
            "noshear": _pixel_bounds(tile, base),
            "1p": _pixel_bounds(tile, arm_1p),
            "1m": _pixel_bounds(tile, arm_1m),
        },
        "arm_verification": {
            "star_max_shift_1p_deg": star_max_1p_deg,
            "star_max_shift_1m_deg": star_max_1m_deg,
            "galaxy_median_shift_1p_arcsec": float(np.median(shift_1p_arcsec[is_gal])) if n_gal else 0.0,
            "galaxy_max_shift_1p_arcsec": float(np.max(shift_1p_arcsec[is_gal])) if n_gal else 0.0,
            "galaxy_max_shift_1m_arcsec": float(np.max(shift_1m_arcsec[is_gal])) if n_gal else 0.0,
            "mag_p_galaxy_mu_median": float(np.median(mu_mag[is_gal])) if n_gal else 1.0,
            "mag_p_star_mu_max_dev": (
                float(np.max(np.abs(mu_mag[is_star] - 1.0))) if n_star else 0.0
            ),
            "mag_p_flux_hlr_unmutated": bool(
                np.array_equal(arm_mag[flux_col], base[flux_col])
                and np.array_equal(arm_mag["hlr"], base["hlr"], equal_nan=True)
            ),
            "dark_max_abs_flux": float(np.max(np.abs(arm_dark[flux_col]))),
        },
    }
    if coverage is not None:
        summary["tile_coverage"] = {
            "is_interior": coverage.is_interior,
            "has_full_exposure_coverage": coverage.has_full_exposure_coverage,
            "n_exposures": coverage.n_exposures,
            "n_staged_exposures": coverage.n_staged_exposures,
            "n_psf_exposures": coverage.n_psf_exposures,
            "zero_weight_frac_all": coverage.zero_weight_frac_all,
            "zero_weight_frac_interior": coverage.zero_weight_frac_interior,
            "median_weight_interior": coverage.median_weight_interior,
        }
    if galaxies is not None:
        summary["galaxy_parent_pool"] = {
            "n_rows": len(galaxies),
            "source_files": list(galaxies.source_files),
        }
    if stars is not None:
        summary["star_parent_pool"] = {
            "n_rows": len(stars),
            "source_file": stars.source_file,
            "pointing_ra_deg": stars.pointing_ra,
            "pointing_dec_deg": stars.pointing_dec,
        }
    return summary


def write_tile_balrog_artifacts(
    out_dir: str | Path,
    tile: TileGeometry,
    arms: dict[str, TruthCatalog],
    *,
    galaxies: GalaxyParentPool | None = None,
    stars: StarParentPool | None = None,
    coverage: TileCoverage | None = None,
    grid_spacing_arcsec: float = 20.0,
    edge_buffer_px: int = 250,
    dg1: float = 0.025,
    dkappa: float = 0.01,
) -> dict[str, Any]:
    """Write `tile_truth_{arm}.parquet` files and `qa_summary.json` into `out_dir`."""
    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)

    files_info: dict[str, dict[str, Any]] = {}
    for arm_name, catalog in arms.items():
        fpath = dest / f"tile_truth_{arm_name}.parquet"
        catalog.write_parquet(fpath)
        files_info[arm_name] = {
            "path": str(fpath),
            "n_rows": len(catalog),
            "size_bytes": fpath.stat().st_size,
        }

    qa = build_qa_summary(
        tile,
        arms,
        galaxies=galaxies,
        stars=stars,
        coverage=coverage,
        grid_spacing_arcsec=grid_spacing_arcsec,
        edge_buffer_px=edge_buffer_px,
        dg1=dg1,
        dkappa=dkappa,
    )
    qa["artifacts"] = files_info
    qa_path = dest / "qa_summary.json"
    qa_path.write_text(json.dumps(qa, indent=2, sort_keys=True) + "\n")
    return qa
