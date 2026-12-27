"""Pixel-level observation oracle: ``observe(c, cond, seed) -> c_hat``.

Composes single-exposure injection (`images.injection.inject`),
coaddition (`images.coaddition.coadd` with explicit ``cond["coadd"]``), a
measurement (explicit ``cond["measure"]``: ``"shapepipe"`` or ``"sep"``), and Hungarian matching
(`measure.match`).

``"shapepipe"`` runs the UNIONS pipeline itself, star selection and PSF fit included
(`measure.run_shapepipe`). It takes ``cond["shapepipe"]``, a dict with ``repo`` (a ShapePipe
checkout), ``config`` (its run config, passed through) and ``outdir``, and needs the 40 chips of
every exposure in ``cond["survey"]`` and ``cond["coadd"] = "swarp"``.

``"sep"`` detects and measures in seconds, without a container (`measure.run_sep`). It is for quick
tests of the machinery only, and is biased on blends.

``cond["renderer"]`` draws the sources: ``"batched"`` (default), or ``"galsim"`` for other profiles than
Sérsic and other PSFs than a `PsfExField` (`images.injection.Renderer`).
``cond["nthreads"]`` cores draw and coadd the images (default 1); set OMP_NUM_THREADS and
OPENBLAS_NUM_THREADS to 1 first, or every worker opens a thread per core.
``cond["images_dir"]`` keeps the drawn images there; by default they are drawn in ``$SLURM_TMPDIR``
or ``$TMPDIR`` and deleted.

Returns length-``n`` NumPy arrays aligned to ``c`` matching
`narcissus.observe.emulated.observe`: ``ra``, ``dec``, ``p_det``, ``weight``,
``mag``, ``hlr``, ``snr``, and ``e`` ``(n, 2)``. ``"shapepipe"``
detects on each metacalibrated image: these arrays are then the unsheared image's, without the
rows whose shape fit failed. ``measured`` holds the catalogues of all five, and ``meas_id`` names
each object's row in it (-1 for none). To calibrate a mean shear, call `sp_validation.response` on
ShapePipe's `final_cat` in ``outdir``.
Not differentiable: takes an integer ``seed``.
"""

from __future__ import annotations

from collections.abc import Mapping
import contextlib
import dataclasses
import os
from pathlib import Path
import tempfile
from typing import Any

import numpy as np
import pyarrow.compute as pc

from narcissus.contracts import (
    BackgroundMode,
    ExposureTable,
    MeasuredCatalog,
    ObjectType,
    Spin2Convention,
    SurveyConditions,
    TruthCatalog,
)
from narcissus.images import coaddition, injection
from narcissus.images.fast_jax import galaxy_psf
from narcissus.measure import sep, shapepipe
from narcissus.measure.match import match
from narcissus.survey.surveys.stars import write_gaia_catalogs

__all__ = ["observe"]


def _to_truth_catalog(
    c: TruthCatalog | Mapping[str, Any],
    band: str,
    seed_manifest: dict[str, int],
    *,
    spin2: Spin2Convention | str | None = None,
) -> tuple[TruthCatalog, np.dtype]:
    if isinstance(c, TruthCatalog):
        if spin2 is not None:
            expected = Spin2Convention.parse(spin2)
            if c.metadata.spin2 is not expected:
                raise ValueError(
                    f"Conflicting spin2 conventions: truth.metadata.spin2={c.metadata.spin2.value!r} "
                    f"vs cond['spin2']={expected.value!r}."
                )
        return c, np.dtype(np.float32)
    return (
        TruthCatalog.from_dict(c, band=band, spin2=spin2, seed_manifest=seed_manifest),
        np.asarray(c["mag"]).dtype,
    )


def _psf_stamp(survey: SurveyConditions, band: str) -> np.ndarray | None:
    psf_field = survey.psf_model if survey.psf_model is not None else survey.psf_true
    if psf_field is None or survey.exposures is None or len(survey.exposures) == 0:
        return None
    t = survey.exposures.table
    names = set(t.column_names)
    stamps: list[np.ndarray] = []
    weights: list[float] = []
    for i in range(len(survey.exposures)):
        if "band" in names and str(t["band"][i].as_py()) != band:
            continue
        ra_lo, ra_hi = float(t["ra_min"][i].as_py()), float(t["ra_max"][i].as_py())
        ra_c = (ra_lo + 0.5 * ((ra_hi - ra_lo) % 360.0)) % 360.0  # ra_min > ra_max: the chip crosses RA = 0
        dec_c = 0.5 * (float(t["dec_min"][i].as_py()) + float(t["dec_max"][i].as_py()))
        psf = psf_field.eval(ra_c, dec_c, exp_id=int(t["exp_id"][i].as_py()), ccd_id=int(t["ccd_id"][i].as_py()), band=band)
        arr = np.asarray(psf.image, dtype=np.float64)
        if psf.interpolant == "lanczos3":  # samples of a PSFEx model
            arr = galaxy_psf(arr)
        if stamps and arr.shape != stamps[0].shape:
            continue
        nv = float(t["noise_var"][i].as_py()) if "noise_var" in names else 1.0
        w = 1.0 / nv if np.isfinite(nv) and nv > 0.0 else 1.0
        stamps.append(arr)
        weights.append(w)
    if not stamps:
        return None
    if len(stamps) == 1:
        return stamps[0] / stamps[0].sum()
    return coaddition.coadd_psf_stamps(stamps, np.asarray(weights, dtype=np.float64))


def _load_bright_stars(val: Any) -> Mapping[str, Any] | bool:
    if isinstance(val, (str, os.PathLike)):
        with np.load(val) as z:
            return {k: z[k] for k in z.files}
    return val


def _shapepipe_gaia_config(
    cfg: Mapping[str, Any],
    outdir: str | Path,
    truth: TruthCatalog,
    band: str,
    bright_stars: Mapping[str, Any] | bool,
    seed: int,
) -> dict[str, Any]:
    """Populate `gaia_star_cat` and `gaia_binary_cat` from simulated stars when not explicitly set."""
    out = dict(cfg)
    if "gaia_star_cat" in out and "gaia_binary_cat" in out:
        return out
    is_star = np.asarray(truth["object_type"]) == int(ObjectType.STAR)
    has_ext = isinstance(bright_stars, Mapping)
    if not (np.any(is_star) or has_ext):
        return out
    ra = np.asarray(truth["ra"], dtype=np.float64)[is_star]
    dec = np.asarray(truth["dec"], dtype=np.float64)[is_star]
    flux = np.asarray(truth[f"flux_{band}"], dtype=np.float64)[is_star]
    with np.errstate(divide="ignore"):
        mag = np.where(flux > 0.0, 22.5 - 2.5 * np.log10(flux), np.inf)
    bp_rp = np.asarray(truth["bp_rp"], dtype=np.float64)[is_star] if "bp_rp" in truth.column_names else None
    bra = bdec = bg = bcol = None
    if has_ext:
        bra = np.asarray(bright_stars["ra"] if "ra" in bright_stars else bright_stars["star_ra"], dtype=np.float64)
        bdec = np.asarray(bright_stars["dec"] if "dec" in bright_stars else bright_stars["star_dec"], dtype=np.float64)
        bg = np.asarray(
            bright_stars["phot_g_mean_mag"] if "phot_g_mean_mag" in bright_stars else bright_stars["star_r"],
            dtype=np.float64,
        )
        bcol = np.asarray(bright_stars["bp_rp"], dtype=np.float64) if "bp_rp" in bright_stars else None
    star_path, bin_path = write_gaia_catalogs(
        Path(outdir) / "gaia",
        ra,
        dec,
        mag,
        bp_rp=bp_rp,
        bright_ra=bra,
        bright_dec=bdec,
        bright_g=bg,
        bright_bp_rp=bcol,
        seed=seed,
    )
    out.setdefault("gaia_star_cat", str(star_path))
    out.setdefault("gaia_binary_cat", str(bin_path))
    if bp_rp is not None:
        out.setdefault("gaia_colour_cat", str(star_path))
    return out


def _measure(
    cset: coaddition.CoaddSet,
    survey: SurveyConditions,
    cond: Mapping[str, Any],
    band: str,
    seed_manifest: dict[str, int],
    *,
    truth: TruthCatalog | None = None,
    bright_stars: Mapping[str, Any] | bool = False,
    seed: int = 0,
) -> MeasuredCatalog:
    method = str(cond["measure"]).lower()
    zp = float(cset.read_header().get("PHOTZP", 30.0))
    spin2 = truth.metadata.spin2 if truth is not None else Spin2Convention.IAU
    if method == "shapepipe":
        sp = cond["shapepipe"]
        images = cset.science_path.parent
        sp_cfg = (
            _shapepipe_gaia_config(sp["config"], sp["outdir"], truth, band, bright_stars, seed)
            if truth is not None
            else sp["config"]
        )
        cats = shapepipe.run_shapepipe(
            images, images / "exposures", [cset.tile_id], sp_cfg, sp["outdir"], shapepipe=sp["repo"]
        )
        return shapepipe.read_final_cat(
            cats[cset.tile_id], band=band, zeropoint=zp, spin2=spin2, seed_manifest=seed_manifest
        )
    if method == "sep":
        cfg = sep.SepConfig(band=band, zeropoint=zp, spin2=spin2, seed_manifest=seed_manifest)
        return sep.run_sep(cset.science_path, cset.weight_path, config=cfg, psf_stamp=_psf_stamp(survey, band))
    raise ValueError(f"cond['measure'] must be 'shapepipe' or 'sep'; got {method!r}.")


# @sc [decision:observe_and_transfer.observation_layer]
def observe(c: TruthCatalog | Mapping[str, Any], cond: Mapping[str, Any], seed: int = 0) -> dict[str, Any]:
    """Run the pixel oracle on truth catalogue ``c`` using explicit ``cond["coadd"]`` and ``cond["measure"]``."""
    survey: SurveyConditions = cond["survey"]
    band = str(cond["band"])
    rng = np.random.default_rng(int(seed))
    seed_manifest = {k: int(rng.integers(1, 2**31 - 1)) for k in ("shot_noise", "background")}
    truth, phot_dtype = _to_truth_catalog(c, band, seed_manifest, spin2=cond.get("spin2"))
    exps = survey.exposures
    seeded_survey = dataclasses.replace(
        survey, exposures=ExposureTable(exps.table, dataclasses.replace(exps.metadata, seed_manifest=seed_manifest))
    )

    cores = int(cond.get("nthreads", 1))
    bright_stars = _load_bright_stars(cond.get("bright_stars", False))
    image_set = injection.inject(
        truth, seeded_survey, bg=cond.get("bg", BackgroundMode.SYNTHETIC), band=band, nproc=cores,
        renderer=cond.get("renderer", "batched"), bright_stars=bright_stars,
    )
    for_shapepipe = str(cond["measure"]).lower() == "shapepipe"
    kept = cond.get("images_dir")
    with contextlib.nullcontext(kept) if kept else tempfile.TemporaryDirectory(
        prefix="narcissus_pixels_", dir=os.environ.get("SLURM_TMPDIR")
    ) as tmp:
        cset = coaddition.coadd(
            image_set,
            seeded_survey,
            backend=str(cond["coadd"]),
            band=band,
            workdir=tmp,
            outdir=tmp,
            container=cond.get("container"),
            swarp_bin=cond.get("swarp_bin"),
            nthreads=cores,
            subtract_back=cond.get("subtract_back"),
            shapepipe_naming=for_shapepipe,
            exp_outdir=f"{tmp}/exposures" if for_shapepipe else None,
        )
        measured = _measure(
            cset, seeded_survey, cond, band, seed_manifest,
            truth=truth, bright_stars=bright_stars, seed=int(seed),
        )

    five_images = "mdet_step" in measured.column_names
    galaxies = (
        dataclasses.replace(
            measured, table=measured.table.filter((pc.field("mdet_step") == "noshear") & (pc.field("flags") == 0))
        )
        if five_images
        else measured
    )
    flux_col = f"flux_{band}"
    matched = match(
        truth, galaxies, band=band, injected=image_set.injected, injection_flag=image_set.injection_flags,
        include_measured_columns=("ra", "dec", flux_col, "hlr_obs", "snr", "e1", "e2"),
    )

    det = np.asarray(matched["detected"], dtype=bool)
    ra_m, dec_m = np.asarray(matched["ra"], dtype=np.float64), np.asarray(matched["dec"], dtype=np.float64)
    flux_m = np.asarray(matched[flux_col], dtype=np.float64)
    mag_m = np.full(len(truth), np.nan, dtype=np.float64)
    pos = det & np.isfinite(flux_m) & (flux_m > 0.0)
    mag_m[pos] = 22.5 - 2.5 * np.log10(flux_m[pos])
    p_det = det.astype(phot_dtype)

    base_w = (
        np.asarray(c["weight"], dtype=phot_dtype)
        if (isinstance(c, TruthCatalog) and "weight" in c.column_names)
        or (isinstance(c, Mapping) and "weight" in c and c["weight"] is not None)
        else np.ones(len(truth), dtype=phot_dtype)
    )
    out: dict[str, Any] = {
        "ra": np.where(det & np.isfinite(ra_m), ra_m, np.asarray(truth["ra"], dtype=np.float64)),
        "dec": np.where(det & np.isfinite(dec_m), dec_m, np.asarray(truth["dec"], dtype=np.float64)),
        "p_det": p_det, "weight": (base_w * p_det).astype(phot_dtype),
        "mag": mag_m.astype(phot_dtype), "hlr": np.asarray(matched["hlr_obs"], dtype=phot_dtype),
        "snr": np.asarray(matched["snr"], dtype=phot_dtype),
        "e": np.column_stack([matched["e1"], matched["e2"]]).astype(phot_dtype),
    }

    if five_images:
        out |= {"measured": measured, "meas_id": np.asarray(matched["meas_id"])}
    sel: Mapping[str, tuple[Any, ...]] = cond.get("selection") or {}
    if sel:
        keep = det.copy()
        for col, spec in sel.items():
            val = out[col]
            keep &= np.isfinite(val)
            if spec[0] is not None:
                keep &= val >= float(spec[0])
            if spec[1] is not None:
                keep &= val <= float(spec[1])
        out["weight"] = (base_w * keep.astype(phot_dtype)).astype(phot_dtype)
    return out
