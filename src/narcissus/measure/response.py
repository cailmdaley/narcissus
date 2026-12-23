"""The shear response of a mean ellipticity.

`mean_response` calibrates a mean shape with metacalibration, from five catalogues that need not hold
the same objects: each is one of the sheared images, detected and selected on its own.

`response_split` splits the response into its shear and selection parts.

A shear changes the mean ellipticity of a sample in two ways: it changes the measured shape of
each object, and it changes which objects pass the cuts. `response_split` measures both from the
same objects simulated with shear `-dg/2`, zero and `+dg/2`. Simulations with the same noise and
intrinsic shapes in each arm make the split precise with few objects.

Not differentiable: selections are discrete.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from .blending import _jackknife_cov

__all__ = ["MeanResponse", "ResponseSplit", "mean_response", "response_split"]


class ResponseSplit(NamedTuple):
    """Output of `response_split`. The order in `cov` and `samples` is the order of the fields.

    Attributes
    ----------
    total
        Response of the mean ellipticity of the selected sample.
    shear
        Mean response of the shapes of the objects selected without shear.
    selection
        Response of the mean unsheared ellipticity to the change of selection and weight.
    residual
        `total - shear - selection`: zero to first order in `dg` when every selected object has
        a shape in all three arms.
    cov
        Delete-one-patch jackknife covariance of the four numbers, `(4, 4)`.
    samples
        The four numbers with each patch removed, `(P, 4)`. The difference of the samples of two
        measurements with the same patches gives the error of their difference.
    """

    total: float
    shear: float
    selection: float
    residual: float
    cov: np.ndarray
    samples: np.ndarray


def response_split(
    e: np.ndarray, weight: np.ndarray, dg: float, *, patch: np.ndarray
) -> ResponseSplit:
    """Split the response of a weighted mean ellipticity into shear and selection parts.

    With `<.>` a weighted mean over objects, `w` the weights and `-, 0, +` the arms:

    - total: `(<e+>_{w+} - <e->_{w-}) / dg`
    - shear: `<e+ - e->_{w0} / dg`
    - selection: `(<e0>_{w+} - <e0>_{w-}) / dg` (Sheldon & Huff 2017, arXiv:1702.02601)

    Parameters
    ----------
    e
        Ellipticity component along the applied shear, `(3, N)` for shears `(-dg/2, 0, +dg/2)`.
        NaN where an object was not measured.
    weight
        Weight of each object in each arm, `(3, N)`: zero where it is not selected, so a plain
        cut is a boolean array.
    dg
        Shear difference between the outer arms.
    patch
        Jackknife patch of each object, `(N,)` integers. Objects that share noise or
        intrinsic shape (such as 90-degree rotated twins) belong in one patch.

    Returns
    -------
    `ResponseSplit`. The shear part averages over objects measured in all three arms and the
    selection part over those measured without shear; what other objects contribute is in
    `residual`.
    """
    e = np.asarray(e, dtype=np.float64)
    measured = np.isfinite(e)
    em, e0, ep = np.where(measured, e, 0.0)
    wm, w0, wp = np.where(measured, weight, 0.0)

    patches, index = np.unique(patch, return_inverse=True)

    def means(value: np.ndarray, weights: np.ndarray) -> np.ndarray:
        """Weighted mean of all objects, then of all but each patch, `(P + 1,)`."""
        num = np.bincount(index, weights * value, minlength=len(patches))
        den = np.bincount(index, weights, minlength=len(patches))
        return np.append(num.sum(), num.sum() - num) / np.append(den.sum(), den.sum() - den)

    total = (means(ep, wp) - means(em, wm)) / dg
    shear = means(ep - em, w0 * measured[0] * measured[2]) / dg
    selection = (means(e0, wp * measured[1]) - means(e0, wm * measured[1])) / dg
    values = np.stack([total, shear, selection, total - shear - selection], axis=1)
    return ResponseSplit(*values[0], cov=_jackknife_cov(values[1:]), samples=values[1:])


class MeanResponse(NamedTuple):
    """Output of `mean_response`.

    Attributes
    ----------
    e
        Weighted mean shape on the unsheared image, `(2,)`.
    response
        Response matrix, `(2, 2)`: `response[i, j] = d<e_i> / dg_j`.
    shear
        Calibrated mean shear `response^-1 e`, `(2,)`.
    cov
        Delete-one-patch jackknife covariance of `shear`, `(2, 2)`, response included.
    samples
        `shear` with each patch removed, `(P, 2)`. The difference of the samples of two simulations
        with the same patches gives the error of their difference.
    """

    e: np.ndarray
    response: np.ndarray
    shear: np.ndarray
    cov: np.ndarray
    samples: np.ndarray


def mean_response(
    e: np.ndarray, weight: np.ndarray, mdet_step: np.ndarray, *, patch: np.ndarray, dg: float = 0.02
) -> MeanResponse:
    """Calibrate a mean shape with the difference of mean shapes between sheared images.

    With `<.>_s` the weighted mean over the rows measured on image `s`,
    `R_ij = (<e_i>_jp - <e_i>_jm) / dg`. Each image's mean is over its own rows, so the response
    covers detection, selection and weights, and no object is followed from one image to another.

    Parameters
    ----------
    e
        Shapes, `(2, N)`. NaN where a row has none.
    weight
        Weight of each row, `(N,)`, zero where it is not selected. Compute cuts and weights from the
        row's own image only.
    mdet_step
        Image of each row, `(N,)`: `noshear`, `1p`, `1m`, `2p` or `2m`.
    patch
        Jackknife patch of each row, `(N,)`. Unselected rows count too, so a cut that empties a patch
        leaves `samples` aligned with another simulation's.
    dg
        Shear difference between the `p` and `m` images.
    """
    e, weight = np.asarray(e, dtype=np.float64), np.asarray(weight, dtype=np.float64)
    patches, index = np.unique(patch, return_inverse=True)
    used = (weight > 0.0) & np.isfinite(e).all(axis=0)
    e, weight, index, image = e[:, used], weight[used], index[used], np.asarray(mdet_step)[used]

    def mean(step: str) -> np.ndarray:
        """Mean shape on one image with all patches, then without each, `(P + 1, 2)`."""
        rows = image == step
        den, *num = (
            np.bincount(index[rows], weight[rows] * x, minlength=len(patches)) for x in (1.0, *e[:, rows])
        )
        kept = [np.append(x.sum(), x.sum() - x) for x in (den, *num)]
        return np.stack(kept[1:], axis=1) / kept[0][:, None]

    e0 = mean("noshear")
    response = np.stack([(mean(f"{j}p") - mean(f"{j}m")) / dg for j in (1, 2)], axis=2)
    shear = np.linalg.solve(response, e0[:, :, None])[:, :, 0]
    return MeanResponse(e0[0], response[0], shear[0], _jackknife_cov(shear[1:]), shear[1:])
