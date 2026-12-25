"""Run ShapePipe, the UNIONS shape pipeline, on simulated tiles and read its catalogues.

`run_shapepipe` hands a directory of tiles and exposures to ShapePipe's own workflow
(`workflow/bin/sp run`) with the run config you give it. This module knows none of
ShapePipe's settings: the config is ShapePipe's, passed through unchanged.

`read_final_cat` reads a tile's `final_cat` as the five catalogues it holds, one per metacalibrated
image, stacked with the image's name in `mdet_step`. With per-image detection the five images of a
row need not show the same galaxy, so nothing may be differenced along a row; the shear response is
a difference of mean shapes. `sp_validation.response` calibrates a `final_cat` this way.

Not differentiable: external codes.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from enum import StrEnum
from pathlib import Path
import subprocess
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import numpy as np

    from narcissus.contracts import MeasuredCatalog

from narcissus.contracts.truth import Spin2Convention

__all__ = ["MdetStep", "read_final_cat", "run_shapepipe", "split_images"]

# Standard UNIONS intrinsic shape-noise dispersion per component for inverse-variance weights.
# @sc [decision:images_and_psf.measurement_matching_and_response]
DEFAULT_SHAPE_NOISE_SIGMA = 0.26


class MdetStep(StrEnum):
    """The metacalibrated image a row was measured on: unsheared, or sheared by a step along one component."""

    NOSHEAR = "noshear"
    STEP_1P = "1p"
    STEP_1M = "1m"
    STEP_2P = "2p"
    STEP_2M = "2m"


def run_shapepipe(
    tiles_dir: str | Path,
    exposures_dir: str | Path,
    tile_ids: Sequence[str],
    config: Mapping[str, Any],
    outdir: str | Path,
    *,
    shapepipe: str | Path,
) -> dict[str, Path]:
    """Run ShapePipe's workflow on simulated tiles; return each tile's `final_cat`.

    Call it on a compute node, inside a Slurm allocation and outside any container. ShapePipe works
    on the node's local disk with all of the allocation's cores.

    Parameters
    ----------
    tiles_dir, exposures_dir
        Directories in ShapePipe's `image_sims` layout, as `narcissus.images.coadd` writes it with
        `shapepipe_naming=True` and `exp_outdir`: `CFIS_simu_{image,weight}-253-246.fits`, and
        `simu_{image,weight,flag}-<exposure>.fits` with 40 chips each.
    tile_ids
        Tiles to measure, such as `["253.246"]`.
    config
        ShapePipe run config, written to `<outdir>/run.yaml` as it is. Only the paths of this run
        are filled in: `run`, `input_type`, `tile_list`, `inputs.tiles`, `inputs.exposures` and
        `outputs.products_dir`. `machine` selects ShapePipe's profile.
    outdir
        Where ShapePipe publishes its products, on a disk that outlives the job.
    shapepipe
        ShapePipe checkout to run. ShapePipe manages its own Snakemake environment and container in
        `~/.cache/shapepipe`; run `sp container pull` once on a login node before offline jobs.
    """
    import yaml

    out = Path(outdir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    (out / "tiles.txt").write_text("".join(f"{t}\n" for t in tile_ids))
    run = {
        **config,
        "run": out.name,
        "input_type": "image_sims",
        "tile_list": str(out / "tiles.txt"),
        "inputs": {
            **config.get("inputs", {}),
            "tiles": str(Path(tiles_dir).resolve()),
            "exposures": str(Path(exposures_dir).resolve()),
        },
        "outputs": {**config.get("outputs", {}), "products_dir": str(out)},
    }
    (out / "run.yaml").write_text(yaml.safe_dump(run, sort_keys=False))
    done = subprocess.run(
        [str(Path(shapepipe) / "workflow/bin/sp"), "run", "-c", str(out / "run.yaml")],
        check=False,
    )
    # ShapePipe writes COMPLETE.json when every tile has its catalogue.
    if done.returncode or not (out / "COMPLETE.json").exists():
        raise RuntimeError(f"ShapePipe did not finish; see {out / 'logs/sp.log'}")
    return {t: out / f"products/tiles/{t[:2]}/{t}/final_cat-{t}.hdf5" for t in tile_ids}


def split_images(raw: Mapping[str, np.ndarray]) -> dict[str, dict[str, np.ndarray]]:
    """Split `final_cat` columns into one catalogue per metacalibrated image.

    A column `NGMIX_<X>_<IMAGE>` goes to its image's catalogue as `NGMIX_<X>`; the columns of the
    tile's own detection go to all five. With per-image detection (`NGMIX_SLOT`), an image keeps
    only the rows it detected.
    """
    images = {step.value: f"_{step.value.upper()}" for step in MdetStep}
    shared = [name for name in raw if not name.endswith(tuple(images.values()))]
    out = {}
    for step, suffix in images.items():
        cat = {name: raw[name] for name in shared}
        cat |= {name.removesuffix(suffix): raw[name] for name in raw if name.endswith(suffix)}
        if "NGMIX_SLOT" in raw:
            cat = {name: col[cat["NGMIX_DETECTED"] == 1] for name, col in cat.items()}
        out[step] = cat
    return out


def read_final_cat(
    path: str | Path,
    *,
    band: str = "cfis_megacam_r",
    zeropoint: float = 30.0,
    shape_noise_sigma: float = DEFAULT_SHAPE_NOISE_SIGMA,
    spin2: Spin2Convention | str = Spin2Convention.IAU,
    seed_manifest: Mapping[str, int] | None = None,
) -> MeasuredCatalog:
    """Read a tile's `final_cat-<tile>.hdf5` as five stacked catalogues.

    `mdet_step` names the metacalibrated image (`noshear`, `1p`, `1m`, `2p`, `2m`) a row was
    measured on; select `noshear` for the galaxies themselves. Position, shape, size, flux, S/N,
    flag and weight are that image's own. `weight` is `1 / (shape_noise_sigma^2 + e_err^2)`, and
    zero where the fit failed. When `spin2='HEALPix'`, `e2` and `psf_e2` are negated and the
    `2p`/`2m` `mdet_step` labels are swapped so metacalibration shear responses transform
    consistently; pass-through `ngmix_*` extra columns retain ShapePipe's native IAU sign.
    ShapePipe's other one-dimensional columns follow in lower case, those of the tile's detection
    repeated on every image and its `FLAGS` as `sex_flags`.
    """
    import h5py
    import numpy as np

    from narcissus.contracts import (
        CatalogMetadata,
        EllipticityType,
        MeasuredCatalog,
        Reddening,
    )

    conv = Spin2Convention.parse(spin2)
    flip_e2 = conv is Spin2Convention.HEALPIX
    with h5py.File(path) as f:
        raw = {name: np.asarray(f[name]) for name in f}
    flux_scale = 10.0 ** (0.4 * (22.5 - zeropoint))
    stacked = []
    for step, cat in split_images(raw).items():
        per_image = "NGMIX_SLOT" in cat
        n = len(cat["NUMBER"])
        step_out = {"2p": "2m", "2m": "2p"}.get(step, step) if flip_e2 else step
        e_err = np.sqrt(0.5 * (cat["NGMIX_G1_ERR"] ** 2 + cat["NGMIX_G2_ERR"] ** 2))
        good = cat["NGMIX_FLAGS"] == 0
        size = np.where(good, cat["NGMIX_T"], np.nan)
        cols = {
            "ra": cat["NGMIX_RA"] if per_image else cat["XWIN_WORLD"],
            "dec": cat["NGMIX_DEC"] if per_image else cat["YWIN_WORLD"],
            "mdet_step": np.full(n, step_out, dtype=object),
            "e1": cat["NGMIX_G1"],
            "e2": -cat["NGMIX_G2"] if flip_e2 else cat["NGMIX_G2"],
            "e_err": e_err,
            "weight": np.where(good, 1.0 / (shape_noise_sigma**2 + e_err**2), 0.0),
            "T": size,
            # Half-light radius of a round Gaussian with T = 2 sigma^2.
            "hlr_obs": np.sqrt(np.maximum(size, 0.0) * np.log(2.0)),
            "snr": cat["NGMIX_SNR"],
            "psf_e1": cat["NGMIX_G1_PSF_ORIG"],
            "psf_e2": -cat["NGMIX_G2_PSF_ORIG"] if flip_e2 else cat["NGMIX_G2_PSF_ORIG"],
            "psf_T": cat["NGMIX_T_PSF_ORIG"],
            "flags": cat["NGMIX_FLAGS"].astype(np.int32),
            f"flux_{band}": cat["NGMIX_FLUX"] * flux_scale,
            f"flux_err_{band}": cat["NGMIX_FLUX_ERR"] * flux_scale,
        }
        extra = {name.lower(): col for name, col in cat.items() if col.ndim == 1}
        extra["sex_flags"] = extra.pop("flags")  # SExtractor's, on the tile
        stacked.append(extra | cols)
    columns = {name: np.concatenate([c[name] for c in stacked]) for name in stacked[0]}
    columns["meas_id"] = np.arange(len(columns["ra"]))
    return MeasuredCatalog.from_arrays(
        columns,
        metadata=CatalogMetadata(
            spin2=conv,
            ellipticity_type=EllipticityType.SHEAR,
            reddening=Reddening.EXTINCTED,
            bands=(band,),
            detection_bands=(band,),
            adapter_version="shapepipe",
            seed_manifest=seed_manifest,
        ),
    )
