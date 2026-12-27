"""Further draws of one simulated sky: turned galaxies, flipped noise, or some galaxies sheared.

Averaging a galaxy's measured shape over two draws in which it is turned by 90 degrees removes its
own ellipticity, and over two draws with opposite sky noise removes the noise to first order. What
survives is what does not turn with the galaxy: shear, PSF leakage, and selection.

Blended galaxies are turned as one rigid group, so that the light a neighbour adds turns as well
(`friends_of_friends`, `quarter_turn`). Noise keeps its sign around the stars that fix the PSF model
(`noise_sign`): were it flipped there too, the PSF model's error would flip with it, and the product
of galaxy noise and PSF error would survive the average.

To shear only some galaxies of a sky, `shear_in_groups` moves each about the centre of its own close
group and leaves the unsheared members of the group where they are.
"""

from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from narcissus.galaxies.shapes import compose_ellipticity


def friends_of_friends(x, y, link: float, anchor=None, z=None, dz: float = 0.01) -> np.ndarray:
    """Group number of each point, joining any two points closer than ``link``.

    With ``anchor`` (a boolean per point), only pairs with at least one anchor are joined: in a deep
    catalogue the galaxies bright enough to be measured then gather their neighbours, and the many
    faint ones do not chain them into large groups.

    With redshifts ``z``, only pairs closer than ``dz`` are joined. Galaxies at unrelated redshifts lie at
    random with respect to one another, before a shear and after it, so moving one of them relative to
    the other changes no average and adds noise."""
    pairs = cKDTree(np.column_stack([x, y])).query_pairs(link, output_type="ndarray")
    if anchor is not None:
        pairs = pairs[np.asarray(anchor)[pairs].any(axis=1)]
    if z is not None:
        pairs = pairs[np.abs(np.diff(np.asarray(z, float)[pairs], axis=1)[:, 0]) < dz]
    n = len(x)
    graph = coo_matrix((np.ones(len(pairs), bool), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    return connected_components(graph, directed=False)[1]


def quarter_turn(x, y, flux, group) -> tuple[np.ndarray, np.ndarray]:
    """Positions after turning each group by +90 degrees about its flux-weighted centre.

    The galaxies' own ellipticities turn with them: negate both components of each shape. A galaxy
    alone in its group stays in place; in a blend the brightest galaxy hardly moves."""
    x, y, w = (np.asarray(a, float) for a in (x, y, flux))
    total = np.bincount(group, w)
    cx, cy = np.bincount(group, w * x)[group] / total[group], np.bincount(group, w * y)[group] / total[group]
    return cx - (y - cy), cy + (x - cx)


def shear_in_groups(x, y, e1, e2, weight, group, g1, g2) -> tuple[np.ndarray, ...]:
    """Positions and ellipticities after a reduced shear ``(g1, g2)`` about each group's centre.

    ``x`` points West and ``y`` North, ellipticities are ``(a - b) / (a + b)`` in that frame, and the
    centre is the mean of the unsheared positions weighted by ``weight``. The shear may differ from
    galaxy to galaxy: where it is zero, position and shape are returned as they came. Areas are kept."""
    x, y, w = (np.asarray(a, float) for a in (x, y, weight))
    total = np.bincount(group, w)
    dx, dy = (v - (np.bincount(group, w * v) / total)[group] for v in (x, y))
    g = np.broadcast_to(np.asarray(g1) + 1j * np.asarray(g2), x.shape)
    d = dx + 1j * dy
    norm = 1 / np.sqrt(1 - np.abs(g) ** 2)
    moved = (norm - 1) * d + norm * g * d.conj()
    return x + moved.real, y + moved.imag, *compose_ellipticity(np.asarray(e1), np.asarray(e2), g.real, g.imag)


def noise_sign(shape: tuple[int, int], x, y, radius: float) -> np.ndarray:
    """-1 everywhere on an ``(ny, nx)`` image except +1 within ``radius`` pixels of 0-based ``(x, y)``."""
    sign = np.full(shape, -1.0, np.float32)
    r = int(np.ceil(radius))
    oy, ox = np.mgrid[-r : r + 1, -r : r + 1]
    inside = ox**2 + oy**2 <= radius**2
    ox, oy = ox[inside], oy[inside]
    for px, py in zip(np.rint(x).astype(int), np.rint(y).astype(int)):
        ix, iy = px + ox, py + oy
        ok = (ix >= 0) & (ix < shape[1]) & (iy >= 0) & (iy < shape[0])
        sign[iy[ok], ix[ok]] = 1.0
    return sign
