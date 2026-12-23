"""Pixel-level observation oracle: ``observe(c, cond, seed) -> c_hat``.

Composes single-exposure injection (`images.injection.inject`),
coaddition (`images.coaddition.coadd` with explicit ``cond["coadd"]``), a
measurement adapter (explicit ``cond["measure"]``: ``"shapepipe"``, ``"sextractor"``,
``"sep"``, ``"metadetect"``, or ``"genshear"``), and Hungarian matching (`measure.match`).

``"shapepipe"`` runs the UNIONS pipeline itself, star selection and PSF fit included
(`measure.run_shapepipe`). It takes ``cond["shapepipe"]``, a dict with ``repo`` (a ShapePipe
checkout), ``config`` (its run config, passed through) and ``outdir``, and needs the 40 chips of
every exposure in ``cond["survey"]`` and ``cond["coadd"] = "swarp"``.

``cond["renderer"]`` draws the sources: ``"batched"`` (default), or ``"galsim"`` for other profiles than
Sérsic and other PSFs than a `PsfExField` (`images.injection.Renderer`).
``cond["nthreads"]`` cores draw and coadd the images (default 1); set OMP_NUM_THREADS and
OPENBLAS_NUM_THREADS to 1 first, or every worker opens a thread per core.
``cond["images_dir"]`` keeps the drawn images there; by default they are drawn in ``$SLURM_TMPDIR``
or ``$TMPDIR`` and deleted.

Returns length-``n`` NumPy arrays aligned to ``c`` matching
`narcissus.observe.emulated.observe`: ``ra``, ``dec``, ``p_det``, ``weight``,
``mag``, ``hlr``, ``snr``, and ``e`` ``(n, 2)``. ``"shapepipe"`` and ``"metadetect"``
detect on each metacalibrated image: these arrays are then the unsheared image's, without the
rows whose shape fit failed. ``measured`` holds the catalogues of all five, for
`measure.response.mean_response`, and ``meas_id`` names each object's row in it (-1 for none).
Not differentiable: takes an integer ``seed``.
"""

from __future__ import annotations

from collections.abc import Mapping
import contextlib
import dataclasses
import os
import tempfile
from typing import Any
import warnings

from astropy.wcs import FITSFixedWarning, WCS
import numpy as np
import pyarrow.compute as pc

from narcissus.contracts import (
    BackgroundMode,
    CatalogMetadata,
    EllipticityType,
    ExposureTable,
    MeasuredCatalog,
    Reddening,
    Spin2Convention,
    SurveyConditions,
    TruthCatalog,
)
from narcissus.images import coaddition, injection
from narcissus.measure import genshear, metadetect, sep, sextractor, shapepipe
from narcissus.measure.match import match

__all__ = ["observe"]


def _to_truth_catalog(
    c: TruthCatalog | Mapping[str, Any], band: str, seed_manifest: dict[str, int]
) -> tuple[TruthCatalog, np.dtype]:
    if isinstance(c, TruthCatalog):
        return c, np.dtype(np.float32)
    return TruthCatalog.from_dict(c, band=band, seed_manifest=seed_manifest), np.asarray(c["mag"]).dtype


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
        ra_c = 0.5 * (float(t["ra_min"][i].as_py()) + float(t["ra_max"][i].as_py()))
        dec_c = 0.5 * (float(t["dec_min"][i].as_py()) + float(t["dec_max"][i].as_py()))
        arr = np.asarray(
            psf_field.eval(
                ra_c, dec_c, exp_id=int(t["exp_id"][i].as_py()), ccd_id=int(t["ccd_id"][i].as_py()), band=band
            ).image,
            dtype=np.float64,
        )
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


def _measure(
    cset: coaddition.CoaddSet, survey: SurveyConditions, cond: Mapping[str, Any], band: str, seed_manifest: dict[str, int]
) -> MeasuredCatalog:
    method = str(cond["measure"]).lower()
    header = cset.read_header()
    zp = float(header.get("PHOTZP", 30.0))
    if method == "shapepipe":
        sp = cond["shapepipe"]
        images = cset.science_path.parent
        cats = shapepipe.run_shapepipe(
            images, images / "exposures", [cset.tile_id], sp["config"], sp["outdir"], shapepipe=sp["repo"]
        )
        return shapepipe.read_final_cat(cats[cset.tile_id], band=band, zeropoint=zp, seed_manifest=seed_manifest)
    if method == "sextractor":
        sex_params = dict(cond.get("sex_params") or {})
        bg = cond.get("bg", BackgroundMode.SYNTHETIC)
        if bg is BackgroundMode.SYNTHETIC or str(bg).lower() == "synthetic":
            sex_params.setdefault("BACK_TYPE", "MANUAL")
            sex_params.setdefault("BACK_VALUE", "0.0")
        cfg = sextractor.SExtractorConfig(
            band=band,
            zeropoint=zp,
            container=cond.get("container"),
            sex_params=sex_params,
            seed_manifest=seed_manifest,
        )
        return sextractor.run_sextractor(  # type: ignore[return-value]
            cset.science_path,
            cset.weight_path,
            config=cfg,
            psf_stamp=_psf_stamp(survey, band),
        )
    if method == "sep":
        cfg = sep.SepConfig(band=band, zeropoint=zp, seed_manifest=seed_manifest)
        return sep.run_sep(cset.science_path, cset.weight_path, config=cfg, psf_stamp=_psf_stamp(survey, band))
    sci, wht = cset.read_science().astype(np.float64), cset.read_weight().astype(np.float64)
    psf_stamp = _psf_stamp(survey, band)
    good_w = np.isfinite(wht) & (wht > 0.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FITSFixedWarning)
        wcs = WCS(header)
    if method == "metadetect":
        noise_sigma = float(np.median(1.0 / np.sqrt(wht[good_w])))
        noise_img = np.random.default_rng(seed_manifest["measurement"]).normal(0.0, noise_sigma, size=sci.shape)
        cfg = metadetect.MetadetectConfig(band=band, zeropoint=zp, seed_manifest=seed_manifest)
        return metadetect.run_metadetect_cell(
            sci, noise_img, psf_stamp, pixel_scale=sextractor._pixel_scale_from_header(header) or 0.187,
            noise_sigma=noise_sigma, config=cfg, seed=seed_manifest["measurement"], wcs=wcs,
        )
    if method == "genshear":
        det = genshear.psf_matched_detect(sci, psf_stamp, np.where(good_w, 1.0 / np.where(good_w, wht, 1.0), 1e20))
        n, fscale = len(det["x"]), float(10.0 ** (0.4 * (22.5 - zp)))
        ra, dec = wcs.all_pix2world(det["x"], det["y"], 0)
        nan = np.full(n, np.nan, dtype=np.float32)
        meta = CatalogMetadata(
            spin2=Spin2Convention.IAU, ellipticity_type=EllipticityType.SHEAR, reddening=Reddening.EXTINCTED,
            bands=(band,), detection_bands=(band,), adapter_version="genshear-psf-detect-v1", seed_manifest=seed_manifest,
        )
        return MeasuredCatalog.from_arrays(
            {
                "meas_id": np.arange(1, n + 1, dtype=np.int64), "ra": np.asarray(ra, dtype=np.float64),
                "dec": np.asarray(dec, dtype=np.float64), "e1": nan, "e2": nan, "weight": np.ones(n, dtype=np.float32),
                "hlr_obs": nan, "snr": det["snr"].astype(np.float32), "flags": np.zeros(n, dtype=np.int32),
                f"flux_{band}": (det["flux"] * fscale).astype(np.float32),
                f"flux_err_{band}": (det["flux_err"] * fscale).astype(np.float32),
            },
            metadata=meta,
        )
    raise ValueError(f"cond['measure'] must be 'shapepipe', 'sextractor', 'sep', 'metadetect', or 'genshear'; got {method!r}.")


# @sc [decision:observe_and_transfer.observation_layer]
def observe(c: TruthCatalog | Mapping[str, Any], cond: Mapping[str, Any], seed: int = 0) -> dict[str, Any]:
    """Run the pixel oracle on truth catalogue ``c`` using explicit ``cond["coadd"]`` and ``cond["measure"]``."""
    survey: SurveyConditions = cond["survey"]
    band = str(cond["band"])
    rng = np.random.default_rng(int(seed))
    seed_manifest = {k: int(rng.integers(1, 2**31 - 1)) for k in ("shot_noise", "background", "measurement")}
    truth, phot_dtype = _to_truth_catalog(c, band, seed_manifest)
    exps = survey.exposures
    seeded_survey = dataclasses.replace(
        survey, exposures=ExposureTable(exps.table, dataclasses.replace(exps.metadata, seed_manifest=seed_manifest))
    )

    cores = int(cond.get("nthreads", 1))
    image_set = injection.inject(
        truth, seeded_survey, bg=cond.get("bg", BackgroundMode.SYNTHETIC), band=band, nproc=cores,
        renderer=cond.get("renderer", "batched"),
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
        measured = _measure(cset, seeded_survey, cond, band, seed_manifest)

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
