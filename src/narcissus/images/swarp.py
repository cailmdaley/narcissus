"""SWarp as UNIONS runs it for its *r* tiles: the weighted mean of exposures resampled with Lanczos-3."""

from __future__ import annotations

from collections.abc import Sequence
import os
from pathlib import Path
import shutil
import subprocess

from astropy.io import fits

__all__ = ["run_swarp"]

_GEOMETRY = (
    "NAXIS", "NAXIS1", "NAXIS2", "EQUINOX", "RADESYS",
    "CTYPE1", "CUNIT1", "CRVAL1", "CRPIX1", "CD1_1", "CD1_2",
    "CTYPE2", "CUNIT2", "CRVAL2", "CRPIX2", "CD2_1", "CD2_2",
)  # fmt: skip


def run_swarp(
    images: Sequence[str | Path],
    weights: Sequence[str | Path],
    image: str | Path,
    weight: str | Path,
    header: fits.Header,
    *,
    sky: str | Sequence[float] | None = None,
    threads: int = 4,
    swarp: str | Path = "",
    container: str | Path | None = None,
    libraries: str | Path | None = None,
) -> None:
    """Coadd ``images`` with their ``weights`` into ``image`` and ``weight``, on the pixels of ``header``.

    SWarp works in the directory of ``image`` and leaves its ``.head`` file there.

    sky
        What to subtract from each exposure: nothing (``None``), SWarp's own map of its background
        (``"mesh"``), or one level per exposure [ADU].
    swarp
        The binary. By default ``$SWARP``, then ``swarp`` on the ``PATH``, then Candide's.
    container
        An Apptainer image to run its ``swarp`` instead.
    libraries
        Directory added to ``LD_LIBRARY_PATH``, for a binary run outside its own system.
    """
    image, work = Path(image), Path(image).parent
    cards = [(k, header.get(k, 2)) for k in _GEOMETRY if k in header or k == "NAXIS"]
    image.with_suffix(".head").write_text(fits.Header(cards).tostring(sep="\n", endcard=True, padding=False) + "\n")
    if container is not None:
        binds = {str(p) for p in (Path("/project"), Path("/scratch"), Path("/home"), work, Path(images[0]).parent) if p.exists()}
        command = [shutil.which("apptainer") or "singularity", "exec", "--bind", ",".join(sorted(binds)), str(container), "swarp"]
    else:
        found = shutil.which("swarp") or shutil.which("SWarp") or "/softs/astromatic/bin/swarp"
        command = [str(swarp or os.environ.get("SWARP") or found)]
    levels = sky is not None and not isinstance(sky, str)
    options = {
        "IMAGEOUT_NAME": image,
        "WEIGHTOUT_NAME": weight,
        "WEIGHT_TYPE": "MAP_WEIGHT",
        "WEIGHT_IMAGE": ",".join(map(str, weights)),
        "COMBINE_TYPE": "WEIGHTED",
        "RESAMPLING_TYPE": "LANCZOS3",
        "SUBTRACT_BACK": "N" if sky is None else "Y",
        **({"BACK_TYPE": "MANUAL", "BACK_DEFAULT": ",".join(map(str, sky))} if levels else {}),
        "FSCALE_KEYWORD": "FSCALE",
        "GAIN_KEYWORD": "GAIN",
        "COPY_KEYWORDS": "OBJECT,FILTER",
        "RESAMPLE_DIR": work,
        "VMEM_DIR": work,
        "MEM_MAX": 4096,
        "COMBINE_BUFSIZE": 4096,
        "NTHREADS": threads,
        "WRITE_XML": "N",
        "VERBOSE_TYPE": "QUIET",
    }
    command += [",".join(map(str, images)), *(str(v) for k, o in options.items() for v in (f"-{k}", o))]
    env = dict(os.environ)
    if libraries is not None and Path(libraries).is_dir():
        env["LD_LIBRARY_PATH"] = ":".join(filter(None, (str(libraries), env.get("LD_LIBRARY_PATH"))))
    done = subprocess.run(command, cwd=work, env=env, capture_output=True, text=True, check=False)
    if done.returncode:
        raise RuntimeError(f"SWarp failed ({done.returncode}): {' '.join(command)}\n{done.stderr}\n{done.stdout}")
