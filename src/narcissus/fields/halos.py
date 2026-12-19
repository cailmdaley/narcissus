"""Friends-of-Friends and spherical-overdensity halo finder for periodic boxes and particle lightcones.

Finds dark-matter haloes directly from the evolved particle positions of `fields.nbody`
(`pm_particles`, `emulator_displacement`, `pm_shells`, `emulator_shells`).

- `find_halos`: periodic-box Friends-of-Friends (FoF) grouping with linking length
  `b * L / N^(1/3)` (default `b = 0.2`), shrinking-sphere halo centres, bulk peculiar
  velocities, exact spherical overdensity masses (`M_200m`, `M_200c`) and radii
  (`R_200m`, `R_200c`), and distinct host-halo selection. Uses `jztree` on a CUDA GPU
  when installed (`backend="auto"`), or an exact cell-list / `cKDTree` solver on CPU.
- `tile_halos_lightcone`: periodically tiles per-shell box halo catalogues around the
  observer at the origin, matching the lightcone geometry of `fields.nbody`.
- `pm_lightcone_halos` and `emulator_lightcone_halos`: evolve the box along the same
  steps/nodes as `nbody.pm_shells` and `nbody.emulator_shells` and return the lightcone
  halo catalogue aligned with those shells.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal, Sequence

import jax
import jax.numpy as jnp
from jaxtyping import ArrayLike
import numpy as np
from scipy.spatial import cKDTree

from ..cosmology.theory import C_KMS, Cosmology
from . import nbody

__all__ = [
    "HaloCatalog",
    "LightconeHaloCatalog",
    "find_halos",
    "tile_halos_lightcone",
    "pm_lightcone_halos",
    "emulator_lightcone_halos",
]

_RHO_CRIT_H2 = 2.77536627e11  # Msun / Mpc^3 / h^2

try:
    import numba as _numba
except ImportError:
    _numba = None


@dataclass(frozen=True)
class HaloCatalog:
    """Dark-matter haloes found in a periodic comoving simulation box.

    Attributes
    ----------
    pos
        `(H, 3)` halo centres in `[0, box_size)` in comoving Mpc.
    vel
        `(H, 3)` bulk peculiar velocities in the units of the input `vel`, or `None`.
    mass_fof
        `(H,)` Friends-of-Friends mass `n_part * particle_mass` in solar masses.
    n_part
        `(H,)` number of FoF member particles.
    m200m, r200m
        `(H,)` spherical overdensity mass (`M_sun`) and comoving radius (`Mpc`) at
        200 times the mean matter density.
    m200c, r200c
        `(H,)` spherical overdensity mass (`M_sun`) and comoving radius (`Mpc`) at
        200 times the critical density at redshift `z`.
    z
        Snapshot redshift.
    box_size
        Comoving box side in Mpc.
    particle_mass
        Mass per simulation particle in solar masses.
    """

    pos: np.ndarray
    vel: np.ndarray | None
    mass_fof: np.ndarray
    n_part: np.ndarray
    m200m: np.ndarray
    r200m: np.ndarray
    m200c: np.ndarray
    r200c: np.ndarray
    z: float
    box_size: float
    particle_mass: float

    @property
    def size(self) -> int:
        return int(self.mass_fof.shape[0])


@dataclass(frozen=True)
class LightconeHaloCatalog:
    """Dark-matter haloes tiled onto the observer's past lightcone.

    Attributes
    ----------
    ra, dec
        Sky coordinates in degrees (`ra` in `[0, 360)`, `dec` in `[-90, 90]`).
    z
        True cosmological redshift at the halo's comoving distance `chi`.
    chi
        Comoving distance from the observer in Mpc.
    m200m, r200m, m200c, r200c, mass_fof, n_part
        Halo masses (`M_sun`), comoving radii (`Mpc`), and FoF particle counts.
    v_rad
        Line-of-sight peculiar velocity `v_r / c` (positive away from observer), or `None`.
    shell
        0-indexed lightcone shell each halo belongs to.
    """

    ra: np.ndarray
    dec: np.ndarray
    z: np.ndarray
    chi: np.ndarray
    m200m: np.ndarray
    r200m: np.ndarray
    m200c: np.ndarray
    r200c: np.ndarray
    mass_fof: np.ndarray
    n_part: np.ndarray
    v_rad: np.ndarray | None
    shell: np.ndarray

    @property
    def size(self) -> int:
        return int(self.ra.shape[0])


# ---------------------------------------------------------------------------
# Numba-accelerated kernels (optional, pure NumPy/SciPy fallbacks below)
# ---------------------------------------------------------------------------

if _numba is not None:

    def _njit(**kw):
        def wrap(fn):
            while hasattr(fn, "__wrapped__"):
                fn = fn.__wrapped__
            return _numba.njit(**kw)(fn)
        return wrap

    @_njit()
    def _build_cell_list_nb(pos, box_size, nc):
        n = pos.shape[0]
        n_cells = nc * nc * nc
        inv_cw = nc / box_size
        counts = np.zeros(n_cells, dtype=np.int32)
        cidx = np.empty(n, dtype=np.int32)
        for i in range(n):
            ix = int(pos[i, 0] * inv_cw)
            iy = int(pos[i, 1] * inv_cw)
            iz = int(pos[i, 2] * inv_cw)
            if ix >= nc:
                ix = nc - 1
            elif ix < 0:
                ix = 0
            if iy >= nc:
                iy = nc - 1
            elif iy < 0:
                iy = 0
            if iz >= nc:
                iz = nc - 1
            elif iz < 0:
                iz = 0
            c = (ix * nc + iy) * nc + iz
            cidx[i] = c
            counts[c] += 1
        offsets = np.empty(n_cells + 1, dtype=np.int32)
        acc = 0
        for c in range(n_cells):
            offsets[c] = acc
            acc += counts[c]
        offsets[n_cells] = acc
        cursor = offsets[:-1].copy()
        order = np.empty(n, dtype=np.int32)
        for i in range(n):
            c = cidx[i]
            order[cursor[c]] = i
            cursor[c] += 1
        return offsets, order

    @_njit()
    def _uf_find_nb(parent, x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    @_njit()
    def _fof_cell_list_nb(pos, box_size, r_link, nc):
        n = pos.shape[0]
        offsets, order = _build_cell_list_nb(pos, box_size, nc)
        parent = np.arange(n, dtype=np.int32)
        r2_max = r_link * r_link
        half_box = 0.5 * box_size

        # 13 forward neighbor cell offsets (plus self cell handled separately)
        nbrs = np.array(
            [
                [0, 0, 1],
                [0, 1, -1],
                [0, 1, 0],
                [0, 1, 1],
                [1, -1, -1],
                [1, -1, 0],
                [1, -1, 1],
                [1, 0, -1],
                [1, 0, 0],
                [1, 0, 1],
                [1, 1, -1],
                [1, 1, 0],
                [1, 1, 1],
            ],
            dtype=np.int32,
        )

        for ix in range(nc):
            for iy in range(nc):
                for iz in range(nc):
                    c0 = (ix * nc + iy) * nc + iz
                    s0 = offsets[c0]
                    e0 = offsets[c0 + 1]
                    if s0 == e0:
                        continue
                    # Pairs within the same cell
                    for a in range(s0, e0):
                        ia = order[a]
                        xa = pos[ia, 0]
                        ya = pos[ia, 1]
                        za = pos[ia, 2]
                        for b in range(a + 1, e0):
                            ib = order[b]
                            dx = pos[ib, 0] - xa
                            if dx > half_box:
                                dx -= box_size
                            elif dx < -half_box:
                                dx += box_size
                            dy = pos[ib, 1] - ya
                            if dy > half_box:
                                dy -= box_size
                            elif dy < -half_box:
                                dy += box_size
                            dz = pos[ib, 2] - za
                            if dz > half_box:
                                dz -= box_size
                            elif dz < -half_box:
                                dz += box_size
                            if dx * dx + dy * dy + dz * dz <= r2_max:
                                ra = _uf_find_nb(parent, ia)
                                rb = _uf_find_nb(parent, ib)
                                if ra != rb:
                                    if ra < rb:
                                        parent[rb] = ra
                                    else:
                                        parent[ra] = rb
                    # Pairs with 13 forward neighbor cells
                    for k in range(13):
                        jx = ix + nbrs[k, 0]
                        if jx < 0:
                            jx += nc
                        elif jx >= nc:
                            jx -= nc
                        jy = iy + nbrs[k, 1]
                        if jy < 0:
                            jy += nc
                        elif jy >= nc:
                            jy -= nc
                        jz = iz + nbrs[k, 2]
                        if jz < 0:
                            jz += nc
                        elif jz >= nc:
                            jz -= nc
                        c1 = (jx * nc + jy) * nc + jz
                        s1 = offsets[c1]
                        e1 = offsets[c1 + 1]
                        if s1 == e1:
                            continue
                        for a in range(s0, e0):
                            ia = order[a]
                            xa = pos[ia, 0]
                            ya = pos[ia, 1]
                            za = pos[ia, 2]
                            for b in range(s1, e1):
                                ib = order[b]
                                dx = pos[ib, 0] - xa
                                if dx > half_box:
                                    dx -= box_size
                                elif dx < -half_box:
                                    dx += box_size
                                if dx * dx > r2_max:
                                    continue
                                dy = pos[ib, 1] - ya
                                if dy > half_box:
                                    dy -= box_size
                                elif dy < -half_box:
                                    dy += box_size
                                if dx * dx + dy * dy > r2_max:
                                    continue
                                dz = pos[ib, 2] - za
                                if dz > half_box:
                                    dz -= box_size
                                elif dz < -half_box:
                                    dz += box_size
                                if dx * dx + dy * dy + dz * dz <= r2_max:
                                    ra = _uf_find_nb(parent, ia)
                                    rb = _uf_find_nb(parent, ib)
                                    if ra != rb:
                                        if ra < rb:
                                            parent[rb] = ra
                                        else:
                                            parent[ra] = rb
        # Flatten parent array to canonical roots
        for i in range(n):
            parent[i] = _uf_find_nb(parent, i)
        return parent

    @_njit(parallel=True)
    def _group_centers_nb(pos, vel, has_vel, order, starts, counts, box_size):
        nh = counts.shape[0]
        half_box = 0.5 * box_size
        centers = np.empty((nh, 3), dtype=np.float64)
        v_bulk = np.empty((nh, 3), dtype=np.float64) if has_vel else np.empty((0, 3), dtype=np.float64)

        for h in _numba.prange(nh):
            s = starts[h]
            c = counts[h]
            i0 = order[s]
            x0 = float(pos[i0, 0])
            y0 = float(pos[i0, 1])
            z0 = float(pos[i0, 2])
            dx = np.empty(c, dtype=np.float64)
            dy = np.empty(c, dtype=np.float64)
            dz = np.empty(c, dtype=np.float64)
            sx = 0.0
            sy = 0.0
            sz = 0.0
            vx = 0.0
            vy = 0.0
            vz = 0.0
            for j in range(c):
                idx = order[s + j]
                tx = float(pos[idx, 0]) - x0
                if tx > half_box:
                    tx -= box_size
                elif tx < -half_box:
                    tx += box_size
                ty = float(pos[idx, 1]) - y0
                if ty > half_box:
                    ty -= box_size
                elif ty < -half_box:
                    ty += box_size
                tz = float(pos[idx, 2]) - z0
                if tz > half_box:
                    tz -= box_size
                elif tz < -half_box:
                    tz += box_size
                dx[j] = tx
                dy[j] = ty
                dz[j] = tz
                sx += tx
                sy += ty
                sz += tz
                if has_vel:
                    vx += float(vel[idx, 0])
                    vy += float(vel[idx, 1])
                    vz += float(vel[idx, 2])
            cx = sx / c
            cy = sy / c
            cz = sz / c
            # Shrinking sphere refinement (up to 3 iterations) to lock onto the density peak
            if c >= 24:
                min_keep = max(8, c // 5)
                rmax2 = 0.0
                for j in range(c):
                    dd = (dx[j] - cx) ** 2 + (dy[j] - cy) ** 2 + (dz[j] - cz) ** 2
                    if dd > rmax2:
                        rmax2 = dd
                rcut2 = rmax2
                for _ in range(3):
                    rcut2 *= 0.36  # (0.6)^2
                    nx_s = 0.0
                    ny_s = 0.0
                    nz_s = 0.0
                    nk = 0
                    for j in range(c):
                        dd = (dx[j] - cx) ** 2 + (dy[j] - cy) ** 2 + (dz[j] - cz) ** 2
                        if dd <= rcut2:
                            nx_s += dx[j]
                            ny_s += dy[j]
                            nz_s += dz[j]
                            nk += 1
                    if nk < min_keep:
                        break
                    cx = nx_s / nk
                    cy = ny_s / nk
                    cz = nz_s / nk
            centers[h, 0] = (x0 + cx) % box_size
            centers[h, 1] = (y0 + cy) % box_size
            centers[h, 2] = (z0 + cz) % box_size
            if has_vel:
                v_bulk[h, 0] = vx / c
                v_bulk[h, 1] = vy / c
                v_bulk[h, 2] = vz / c
        return centers, v_bulk

    @_njit()
    def _so_from_sorted_r2_nb(r2, m_part, target_rho):
        k = r2.shape[0]
        if k < 2:
            return 0.0, 0.0, False
        four_pi_3 = 4.0 * math.pi / 3.0
        # Scan downward from outermost particle to find the largest radius where
        # mean enclosed density >= target_rho.
        j_hit = -1
        for j in range(k - 1, 0, -1):
            rj2 = r2[j]
            if rj2 <= 0.0:
                continue
            vol = four_pi_3 * rj2 * math.sqrt(rj2)
            if (j + 1) * m_part >= target_rho * vol:
                j_hit = j
                break
        if j_hit < 0:
            return 0.0, 0.0, False
        if j_hit == k - 1:
            r_out = math.sqrt(r2[k - 1])
            return four_pi_3 * target_rho * r_out**3, r_out, True  # hit search boundary
        r_lo = math.sqrt(r2[j_hit])
        r_hi = math.sqrt(r2[j_hit + 1])
        rho_lo = (j_hit + 1) * m_part / (four_pi_3 * r_lo**3)
        rho_hi = (j_hit + 2) * m_part / (four_pi_3 * r_hi**3)
        if r_lo <= 0.0 or rho_lo <= rho_hi or rho_hi <= 0.0:
            r_so = r_lo
        else:
            t = math.log(target_rho / rho_lo) / math.log(rho_hi / rho_lo)
            if t < 0.0:
                t = 0.0
            elif t > 1.0:
                t = 1.0
            r_so = math.exp(math.log(r_lo) + t * (math.log(r_hi) - math.log(r_lo)))
        return four_pi_3 * target_rho * r_so**3, r_so, False

    @_njit(parallel=True)
    def _spherical_overdensity_nb(
        pos, offsets, order, nc, centers, r_init, box_size, m_part, target_200m, target_200c
    ):
        nh = centers.shape[0]
        half_box = 0.5 * box_size
        cw = box_size / nc
        inv_cw = nc / box_size
        m200m = np.zeros(nh, dtype=np.float64)
        r200m = np.zeros(nh, dtype=np.float64)
        m200c = np.zeros(nh, dtype=np.float64)
        r200c = np.zeros(nh, dtype=np.float64)

        for h in _numba.prange(nh):
            cx = centers[h, 0]
            cy = centers[h, 1]
            cz = centers[h, 2]
            r_search = r_init[h]
            for attempt in range(3):
                if r_search > 0.45 * box_size:
                    r_search = 0.45 * box_size
                r2_max = r_search * r_search
                span = int(math.ceil(r_search / cw))
                if span > nc // 2:
                    span = nc // 2
                icx = int(cx * inv_cw)
                icy = int(cy * inv_cw)
                icz = int(cz * inv_cw)
                if icx >= nc:
                    icx = nc - 1
                if icy >= nc:
                    icy = nc - 1
                if icz >= nc:
                    icz = nc - 1

                # First pass: count particles within r_search
                cnt = 0
                for dx_c in range(-span, span + 1):
                    jx = (icx + dx_c) % nc
                    for dy_c in range(-span, span + 1):
                        jy = (icy + dy_c) % nc
                        for dz_c in range(-span, span + 1):
                            jz = (icz + dz_c) % nc
                            cell = (jx * nc + jy) * nc + jz
                            s0 = offsets[cell]
                            e0 = offsets[cell + 1]
                            for p in range(s0, e0):
                                idx = order[p]
                                dx = float(pos[idx, 0]) - cx
                                if dx > half_box:
                                    dx -= box_size
                                elif dx < -half_box:
                                    dx += box_size
                                if dx * dx > r2_max:
                                    continue
                                dy = float(pos[idx, 1]) - cy
                                if dy > half_box:
                                    dy -= box_size
                                elif dy < -half_box:
                                    dy += box_size
                                d2 = dx * dx + dy * dy
                                if d2 > r2_max:
                                    continue
                                dz = float(pos[idx, 2]) - cz
                                if dz > half_box:
                                    dz -= box_size
                                elif dz < -half_box:
                                    dz += box_size
                                d2 += dz * dz
                                if d2 <= r2_max:
                                    cnt += 1

                r2_buf = np.empty(cnt, dtype=np.float64)
                pos_k = 0
                for dx_c in range(-span, span + 1):
                    jx = (icx + dx_c) % nc
                    for dy_c in range(-span, span + 1):
                        jy = (icy + dy_c) % nc
                        for dz_c in range(-span, span + 1):
                            jz = (icz + dz_c) % nc
                            cell = (jx * nc + jy) * nc + jz
                            s0 = offsets[cell]
                            e0 = offsets[cell + 1]
                            for p in range(s0, e0):
                                idx = order[p]
                                dx = float(pos[idx, 0]) - cx
                                if dx > half_box:
                                    dx -= box_size
                                elif dx < -half_box:
                                    dx += box_size
                                if dx * dx > r2_max:
                                    continue
                                dy = float(pos[idx, 1]) - cy
                                if dy > half_box:
                                    dy -= box_size
                                elif dy < -half_box:
                                    dy += box_size
                                d2 = dx * dx + dy * dy
                                if d2 > r2_max:
                                    continue
                                dz = float(pos[idx, 2]) - cz
                                if dz > half_box:
                                    dz -= box_size
                                elif dz < -half_box:
                                    dz += box_size
                                d2 += dz * dz
                                if d2 <= r2_max:
                                    r2_buf[pos_k] = d2
                                    pos_k += 1

                r2_buf.sort()
                mm, rm, hit_m = _so_from_sorted_r2_nb(r2_buf, m_part, target_200m)
                mc, rc, hit_c = _so_from_sorted_r2_nb(r2_buf, m_part, target_200c)
                m200m[h] = mm
                r200m[h] = rm
                m200c[h] = mc
                r200c[h] = rc
                if not (hit_m or hit_c) or r_search >= 0.44 * box_size:
                    break
                r_search *= 1.8

        return m200m, r200m, m200c, r200c


# ---------------------------------------------------------------------------
# Pure NumPy / SciPy fallbacks (zero optional dependencies)
# ---------------------------------------------------------------------------


def _fof_scipy(pos: np.ndarray, box_size: float, r_link: float) -> np.ndarray:
    """Exact periodic FoF via SciPy `cKDTree.query_pairs` + path-halving union-find."""
    n = pos.shape[0]
    tree = cKDTree(pos, boxsize=box_size)
    pairs = tree.query_pairs(r_link, output_type="ndarray")
    parent = np.arange(n, dtype=np.int32)
    for a, b in pairs:
        ra = int(a)
        while parent[ra] != ra:
            parent[ra] = parent[parent[ra]]
            ra = int(parent[ra])
        rb = int(b)
        while parent[rb] != rb:
            parent[rb] = parent[parent[rb]]
            rb = int(parent[rb])
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb
    for i in range(n):
        r = int(parent[i])
        while parent[r] != r:
            r = int(parent[r])
        parent[i] = r
    return parent


def _group_centers_numpy(
    pos: np.ndarray,
    vel: np.ndarray | None,
    order: np.ndarray,
    starts: np.ndarray,
    counts: np.ndarray,
    box_size: float,
) -> tuple[np.ndarray, np.ndarray | None]:
    nh = counts.shape[0]
    half_box = 0.5 * box_size
    centers = np.empty((nh, 3), dtype=np.float64)
    v_bulk = np.empty((nh, 3), dtype=np.float64) if vel is not None else None
    for h in range(nh):
        idx = order[starts[h] : starts[h] + counts[h]]
        pts = pos[idx].astype(np.float64)
        p0 = pts[0]
        d = pts - p0
        d = np.where(d > half_box, d - box_size, np.where(d < -half_box, d + box_size, d))
        c = d.mean(axis=0)
        if idx.size >= 24:
            min_keep = max(8, idx.size // 5)
            rcut2 = float(np.max(np.sum((d - c) ** 2, axis=1)))
            for _ in range(3):
                rcut2 *= 0.36
                keep = np.sum((d - c) ** 2, axis=1) <= rcut2
                if int(keep.sum()) < min_keep:
                    break
                c = d[keep].mean(axis=0)
        centers[h] = (p0 + c) % box_size
        if v_bulk is not None:
            v_bulk[h] = vel[idx].mean(axis=0)
    return centers, v_bulk


def _so_from_sorted_r2_py(r2: np.ndarray, m_part: float, target_rho: float) -> tuple[float, float, bool]:
    k = r2.size
    if k < 2:
        return 0.0, 0.0, False
    four_pi_3 = 4.0 * math.pi / 3.0
    r = np.sqrt(r2[1:])
    pos_r = r > 0.0
    rho = np.where(pos_r, (np.arange(2, k + 1) * m_part) / (four_pi_3 * np.where(pos_r, r**3, 1.0)), np.inf)
    above = np.flatnonzero(rho >= target_rho)
    if above.size == 0:
        return 0.0, 0.0, False
    j = int(above[-1]) + 1  # index into r2
    if j == k - 1:
        r_out = float(np.sqrt(r2[-1]))
        return four_pi_3 * target_rho * r_out**3, r_out, True
    r_lo = float(np.sqrt(r2[j]))
    r_hi = float(np.sqrt(r2[j + 1]))
    rho_lo = float(rho[j - 1])
    rho_hi = float(rho[j])
    if r_lo <= 0.0 or rho_lo <= rho_hi or rho_hi <= 0.0:
        r_so = r_lo
    else:
        t = np.clip(math.log(target_rho / rho_lo) / math.log(rho_hi / rho_lo), 0.0, 1.0)
        r_so = math.exp(math.log(r_lo) + t * (math.log(r_hi) - math.log(r_lo)))
    return four_pi_3 * target_rho * r_so**3, r_so, False


def _spherical_overdensity_scipy(
    pos: np.ndarray,
    centers: np.ndarray,
    r_init: np.ndarray,
    box_size: float,
    m_part: float,
    target_200m: float,
    target_200c: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    tree = cKDTree(pos, boxsize=box_size)
    half_box = 0.5 * box_size
    nh = centers.shape[0]
    m200m = np.zeros(nh, dtype=np.float64)
    r200m = np.zeros(nh, dtype=np.float64)
    m200c = np.zeros(nh, dtype=np.float64)
    r200c = np.zeros(nh, dtype=np.float64)
    for h in range(nh):
        r_search = float(r_init[h])
        c = centers[h]
        for _ in range(3):
            r_search = min(r_search, 0.45 * box_size)
            idx = tree.query_ball_point(c, r_search)
            if len(idx) >= 2:
                d = pos[idx].astype(np.float64) - c
                d = np.where(d > half_box, d - box_size, np.where(d < -half_box, d + box_size, d))
                r2 = np.sort(np.sum(d * d, axis=1))
                mm, rm, hit_m = _so_from_sorted_r2_py(r2, m_part, target_200m)
                mc, rc, hit_c = _so_from_sorted_r2_py(r2, m_part, target_200c)
            else:
                mm = rm = mc = rc = 0.0
                hit_m = hit_c = False
            m200m[h], r200m[h], m200c[h], r200c[h] = mm, rm, mc, rc
            if not (hit_m or hit_c) or r_search >= 0.44 * box_size:
                break
            r_search *= 1.8
    return m200m, r200m, m200c, r200c


# ---------------------------------------------------------------------------
# Backend selection and GPU FoF via jztree
# ---------------------------------------------------------------------------


def _has_jztree_gpu() -> bool:
    try:
        gpus = jax.devices("gpu")
    except Exception:
        return False
    if not gpus:
        return False
    try:
        import jztree  # noqa: F401
    except Exception:
        return False
    return True


def _fof_jztree(pos_w: np.ndarray | jax.Array, box_size: float, r_link: float) -> np.ndarray:
    """Periodic FoF group labels via `jztree` on CUDA GPU."""
    import jztree

    pos_j = jnp.asarray(pos_w, dtype=jnp.float32)
    _, labels = jztree.fof.fof_labels(pos_j, rlink=float(r_link), boxsize=float(box_size), output_order="input")
    return np.asarray(jax.block_until_ready(labels), dtype=np.int32)


def _prune_subhalos(centers: np.ndarray, radii: np.ndarray, box_size: float) -> np.ndarray:
    """Return boolean mask keeping distinct host haloes (sorted descending by mass already)."""
    nh = centers.shape[0]
    keep = np.ones(nh, dtype=bool)
    if nh <= 1:
        return keep
    tree = cKDTree(centers, boxsize=box_size)
    max_r = float(np.max(radii))
    if max_r <= 0.0:
        return keep
    for i in range(nh):
        if not keep[i]:
            continue
        ri = float(radii[i])
        if ri <= 0.0:
            continue
        nbrs = tree.query_ball_point(centers[i], ri)
        for j in nbrs:
            if j > i:
                keep[j] = False
    return keep


# ---------------------------------------------------------------------------
# Public halo finder
# ---------------------------------------------------------------------------


def find_halos(
    pos: ArrayLike,
    cosmo: Cosmology,
    *,
    box_size: float,
    z: float = 0.0,
    vel: ArrayLike | None = None,
    linking_length: float = 0.2,
    min_particles: int = 20,
    so: bool = True,
    remove_subhalos: bool = True,
    backend: Literal["auto", "jztree", "cpu"] = "auto",
) -> HaloCatalog:
    """Find dark-matter haloes in a periodic particle box via FoF and spherical overdensity.

    Groups particles within linking length `linking_length * box_size / N^(1/3)` under
    periodic boundary conditions, refines each group centre with a three-step shrinking
    sphere, computes bulk velocities (when `vel` is given), and measures exact spherical
    overdensity masses `M_200m` and `M_200c` from all particles around each centre.

    Parameters
    ----------
    pos
        `(N, 3)` comoving particle positions in Mpc (wrapped periodically into `[0, box_size)`).
    cosmo
        Cosmology (`omega_m`, `h`, `w0` used for mean and critical densities).
    box_size
        Comoving box side in Mpc.
    z
        Snapshot redshift (used for `M_200c`).
    vel
        Optional `(N, 3)` peculiar velocities in any units (averaged per FoF group).
    linking_length
        Dimensionless FoF linking length `b` in units of mean interparticle spacing (default `0.2`).
    min_particles
        Minimum FoF particle count to retain a group (default `20`).
    so
        Compute spherical overdensity `M_200m`, `R_200m`, `M_200c`, `R_200c` from all
        particles (default `True`). When `False`, sets SO masses to `mass_fof`.
    remove_subhalos
        Remove smaller haloes whose centre lies within `R_200m` of a more massive halo
        (default `True`; ignored when `so=False`).
    backend
        `"auto"` (uses `jztree` on GPU if available, otherwise CPU), `"jztree"`, or `"cpu"`.

    Returns
    -------
    HaloCatalog
        Distinct haloes sorted by descending `m200m` (or `mass_fof` when `so=False`).
    """
    box_size = float(box_size)
    pos_np = np.mod(np.asarray(pos, dtype=np.float32), np.float32(box_size))
    # Guard float32 wrap edge where `-eps % box == box`
    pos_np = np.where(pos_np >= box_size, np.float32(0.0), pos_np)
    n_tot = pos_np.shape[0]
    vel_np = None if vel is None else np.asarray(vel, dtype=np.float32)

    h = float(cosmo.h)
    om = float(cosmo.omega_m)
    w0 = float(cosmo.w0)
    rho_crit_0 = _RHO_CRIT_H2 * h * h
    rho_m_com = om * rho_crit_0
    e2_z = om * (1.0 + float(z)) ** 3 + (1.0 - om) * (1.0 + float(z)) ** (3.0 * (1.0 + w0))
    rho_c_com = rho_crit_0 * e2_z / (1.0 + float(z)) ** 3
    m_part = rho_m_com * (box_size**3) / float(n_tot)

    r_link = float(linking_length) * box_size / (n_tot ** (1.0 / 3.0))

    use_jztree = (backend == "jztree") or (backend == "auto" and _has_jztree_gpu())
    if use_jztree:
        labels = _fof_jztree(pos_np, box_size, r_link)
    else:
        nc_fof = int(box_size / r_link)
        if _numba is not None and nc_fof >= 3:
            labels = _fof_cell_list_nb(pos_np, box_size, r_link, min(nc_fof, 256))
        else:
            labels = _fof_scipy(pos_np, box_size, r_link)

    # Filter to groups with at least min_particles members
    uniq, inv, grp_counts = np.unique(labels, return_inverse=True, return_counts=True)
    keep_g = grp_counts >= int(min_particles)
    if not np.any(keep_g):
        empty = np.empty(0, dtype=np.float64)
        return HaloCatalog(
            pos=np.empty((0, 3), dtype=np.float64),
            vel=None if vel_np is None else np.empty((0, 3), dtype=np.float64),
            mass_fof=empty,
            n_part=np.empty(0, dtype=np.int32),
            m200m=empty,
            r200m=empty,
            m200c=empty,
            r200c=empty,
            z=float(z),
            box_size=box_size,
            particle_mass=m_part,
        )

    keep_part = keep_g[inv]
    part_idx = np.flatnonzero(keep_part).astype(np.int32)
    part_gid = inv[part_idx]
    sort_ord = np.argsort(part_gid, kind="mergesort")
    order = part_idx[sort_ord]
    counts = grp_counts[keep_g].astype(np.int32)
    starts = np.empty(counts.shape[0], dtype=np.int32)
    starts[0] = 0
    if counts.shape[0] > 1:
        np.cumsum(counts[:-1], out=starts[1:])

    if _numba is not None:
        v_in = vel_np if vel_np is not None else np.empty((0, 3), dtype=np.float32)
        centers, v_bulk_arr = _group_centers_nb(pos_np, v_in, vel_np is not None, order, starts, counts, box_size)
        v_bulk = v_bulk_arr if vel_np is not None else None
    else:
        centers, v_bulk = _group_centers_numpy(pos_np, vel_np, order, starts, counts, box_size)

    mass_fof = counts.astype(np.float64) * m_part
    target_200m = 200.0 * rho_m_com
    target_200c = 200.0 * rho_c_com

    if so:
        r200m_est = (3.0 * mass_fof / (4.0 * math.pi * target_200m)) ** (1.0 / 3.0)
        r_init = np.maximum(1.65 * r200m_est, 3.0 * r_link)
        if _numba is not None:
            # Target ~4-6 Mpc cells (or >= 4*r_link) so each halo queries ~27 cells
            cw_target = max(4.0 * r_link, float(np.median(r200m_est)) * 2.5, box_size / 256.0)
            nc_so = max(4, min(256, int(box_size / cw_target)))
            offsets, cell_order = _build_cell_list_nb(pos_np, box_size, nc_so)
            m200m, r200m, m200c, r200c = _spherical_overdensity_nb(
                pos_np, offsets, cell_order, nc_so, centers, r_init, box_size, m_part, target_200m, target_200c
            )
        else:
            m200m, r200m, m200c, r200c = _spherical_overdensity_scipy(
                pos_np, centers, r_init, box_size, m_part, target_200m, target_200c
            )
        valid = m200m > 0.0
        centers = centers[valid]
        if v_bulk is not None:
            v_bulk = v_bulk[valid]
        mass_fof = mass_fof[valid]
        counts = counts[valid]
        m200m = m200m[valid]
        r200m = r200m[valid]
        m200c = m200c[valid]
        r200c = r200c[valid]
        rank = np.argsort(-m200m, kind="mergesort")
    else:
        m200m = mass_fof.copy()
        r200m = (3.0 * m200m / (4.0 * math.pi * target_200m)) ** (1.0 / 3.0)
        m200c = np.zeros_like(m200m)
        r200c = np.zeros_like(r200m)
        rank = np.argsort(-mass_fof, kind="mergesort")

    centers = centers[rank]
    if v_bulk is not None:
        v_bulk = v_bulk[rank]
    mass_fof = mass_fof[rank]
    counts = counts[rank]
    m200m = m200m[rank]
    r200m = r200m[rank]
    m200c = m200c[rank]
    r200c = r200c[rank]

    if so and remove_subhalos and centers.shape[0] > 1:
        keep = _prune_subhalos(centers, r200m, box_size)
        centers = centers[keep]
        if v_bulk is not None:
            v_bulk = v_bulk[keep]
        mass_fof = mass_fof[keep]
        counts = counts[keep]
        m200m = m200m[keep]
        r200m = r200m[keep]
        m200c = m200c[keep]
        r200c = r200c[keep]

    return HaloCatalog(
        pos=centers,
        vel=v_bulk,
        mass_fof=mass_fof,
        n_part=counts,
        m200m=m200m,
        r200m=r200m,
        m200c=m200c,
        r200c=r200c,
        z=float(z),
        box_size=box_size,
        particle_mass=m_part,
    )


# ---------------------------------------------------------------------------
# Lightcone tiling and particle-lightcone halo finders
# ---------------------------------------------------------------------------


def tile_halos_lightcone(
    box_halos: Sequence[HaloCatalog],
    chi_edges: ArrayLike | Sequence[float],
    cosmo: Cosmology,
    *,
    box_size: float | None = None,
    sky_cap_deg: float | None = None,
) -> LightconeHaloCatalog:
    """Periodically tile per-shell box halo catalogues onto the observer's past lightcone.

    Places the observer at the origin `(0, 0, 0)`, matching the exact periodic replica
    geometry of `nbody.pm_shells` and `nbody.emulator_shells`. Each shell `s` tiles
    `box_halos[s]` and selects replica haloes with `chi_edges[s] <= chi < chi_edges[s + 1]`.

    Parameters
    ----------
    box_halos
        Sequence of `S` periodic-box `HaloCatalog`s, one per shell.
    chi_edges
        `(S + 1,)` increasing comoving shell edges in Mpc.
    cosmo
        Cosmology for `z(chi)`.
    box_size
        Comoving box side in Mpc (defaults to `box_halos[0].box_size`).
    sky_cap_deg
        Optional north polar cap radius in degrees (`theta < sky_cap_deg`).
    """
    edges = np.asarray(chi_edges, dtype=np.float64)
    n_shells = len(edges) - 1
    if len(box_halos) != n_shells:
        raise ValueError(f"Expected {n_shells} box halo catalogs, got {len(box_halos)}")
    L = float(box_halos[0].box_size if box_size is None else box_size)
    bg = nbody.background(cosmo)
    chi_grid = np.asarray(bg.chi, dtype=np.float64)[::-1]
    z_grid = np.expm1(-np.asarray(bg.ln_a, dtype=np.float64))[::-1]
    cos_cap = math.cos(math.radians(sky_cap_deg)) if sky_cap_deg is not None else -2.0
    has_vel = any(cat.vel is not None for cat in box_halos)

    cols: dict[str, list[np.ndarray]] = {
        k: []
        for k in ("ra", "dec", "z", "chi", "m200m", "r200m", "m200c", "r200c", "mass_fof", "n_part", "shell")
    }
    v_parts: list[np.ndarray] = []

    for s in range(n_shells):
        cat = box_halos[s]
        if cat.size == 0:
            continue
        chi_lo, chi_hi = float(edges[s]), float(edges[s + 1])
        reach = int(math.ceil(chi_hi / L)) + 1
        rep = np.arange(-reach, reach + 1)
        lo1 = rep * L
        hi1 = lo1 + L
        near1 = np.maximum(np.maximum(lo1, -hi1), 0.0)
        far1 = np.maximum(np.abs(lo1), np.abs(hi1))
        near = np.sqrt(near1[:, None, None] ** 2 + near1[None, :, None] ** 2 + near1[None, None, :] ** 2)
        far = np.sqrt(far1[:, None, None] ** 2 + far1[None, :, None] ** 2 + far1[None, None, :] ** 2)
        keep_rep = (near <= chi_hi) & (far >= chi_lo)
        if sky_cap_deg is not None:
            # Maximum possible cos(theta) = z / chi inside each replica cube
            z_max = hi1[None, None, :]
            xy_min2 = near1[:, None, None] ** 2 + near1[None, :, None] ** 2
            # If z_max >= 0, max cos(theta) is at (xy_min, z_max); if z_max < 0, cap (cos_cap > 0) excludes it
            cos_max = np.where(
                z_max >= 0.0,
                z_max / np.maximum(np.sqrt(xy_min2 + z_max * z_max), 1e-12),
                -1.0,
            )
            keep_rep &= cos_max >= cos_cap

        coords = np.argwhere(keep_rep)
        for ix, iy, iz in coords:
            off = np.array([rep[ix] * L, rep[iy] * L, rep[iz] * L], dtype=np.float64)
            r = cat.pos + off[None, :]
            chi = np.linalg.norm(r, axis=1)
            sel = (chi >= chi_lo) & (chi < chi_hi)
            if sky_cap_deg is not None:
                sel &= (r[:, 2] / np.maximum(chi, 1e-12)) > cos_cap
            if not np.any(sel):
                continue
            r_s = r[sel]
            chi_s = chi[sel]
            ra_s = np.degrees(np.mod(np.arctan2(r_s[:, 1], r_s[:, 0]), 2.0 * math.pi))
            dec_s = np.degrees(np.arcsin(np.clip(r_s[:, 2] / np.maximum(chi_s, 1e-12), -1.0, 1.0)))
            z_s = np.interp(chi_s, chi_grid, z_grid)

            cols["ra"].append(ra_s)
            cols["dec"].append(dec_s)
            cols["z"].append(z_s)
            cols["chi"].append(chi_s)
            cols["m200m"].append(cat.m200m[sel])
            cols["r200m"].append(cat.r200m[sel])
            cols["m200c"].append(cat.m200c[sel])
            cols["r200c"].append(cat.r200c[sel])
            cols["mass_fof"].append(cat.mass_fof[sel])
            cols["n_part"].append(cat.n_part[sel])
            cols["shell"].append(np.full(chi_s.size, s, dtype=np.int32))
            if has_vel:
                if cat.vel is not None:
                    vr = np.sum(r_s * cat.vel[sel], axis=1) / (np.maximum(chi_s, 1e-12) * C_KMS)
                else:
                    vr = np.zeros(chi_s.size, dtype=np.float64)
                v_parts.append(vr)

    if not cols["ra"]:
        empty = np.empty(0, dtype=np.float64)
        return LightconeHaloCatalog(
            ra=empty, dec=empty, z=empty, chi=empty, m200m=empty, r200m=empty,
            m200c=empty, r200c=empty, mass_fof=empty, n_part=np.empty(0, dtype=np.int32),
            v_rad=empty if has_vel else None, shell=np.empty(0, dtype=np.int32),
        )

    return LightconeHaloCatalog(
        ra=np.concatenate(cols["ra"]),
        dec=np.concatenate(cols["dec"]),
        z=np.concatenate(cols["z"]),
        chi=np.concatenate(cols["chi"]),
        m200m=np.concatenate(cols["m200m"]),
        r200m=np.concatenate(cols["r200m"]),
        m200c=np.concatenate(cols["m200c"]),
        r200c=np.concatenate(cols["r200c"]),
        mass_fof=np.concatenate(cols["mass_fof"]),
        n_part=np.concatenate(cols["n_part"]),
        v_rad=np.concatenate(v_parts) if has_vel else None,
        shell=np.concatenate(cols["shell"]),
    )


def pm_lightcone_halos(
    cosmo: Cosmology,
    delta: ArrayLike,
    *,
    box_size: float,
    chi_edges: ArrayLike | Sequence[float],
    a_init: float = 0.1,
    n_steps_init: int = 4,
    shells_per_step: int = 1,
    mesh_factor: int = 2,
    linking_length: float = 0.2,
    min_particles: int = 20,
    so: bool = True,
    remove_subhalos: bool = True,
    sky_cap_deg: float | None = None,
    backend: Literal["auto", "jztree", "cpu"] = "auto",
    neutrinos: bool = True,
    num_massive_neutrinos: int = 1,
    mass_fractions: Sequence[float] | None = None,
) -> LightconeHaloCatalog:
    """Evolve a PM box through the exact lightcone steps of `nbody.pm_shells` and find haloes per shell.

    Each shell's haloes are found from the box particles drifted to that shell's midpoint
    scale factor, with bulk peculiar velocities `v = (100 h / a) p` (km/s), and tiled
    around the observer to match the matter shells of `nbody.pm_shells` 1-to-1.
    """
    n = delta.shape[0]
    edges = np.asarray(chi_edges, dtype=np.float64)
    n_shells = len(edges) - 1
    bg = nbody.background(cosmo)
    nu = nbody._resolve_nu(cosmo, neutrinos, num_massive_neutrinos, mass_fractions, bg.ln_a.dtype)
    if nu is not None:
        bg = bg._replace(nu=nu)

    psi1, psi2 = nbody.lpt(delta, box_size)
    q = nbody._lattice(n, box_size, delta.dtype).reshape(-1, 3)
    psi1_f = psi1.reshape(-1, 3)
    psi2_f = psi2.reshape(-1, 3)

    groups = [(max(0, hi - shells_per_step), hi) for hi in range(n_shells, 0, -shells_per_step)]
    a_far = bg.a_of_chi(jnp.asarray(edges[-1]))
    a_lightcone = jnp.stack(
        [a_far] + [jnp.asarray(1.0) if edges[lo] == 0.0 else bg.a_of_chi(jnp.asarray(edges[lo])) for lo, _ in groups]
    )
    a_steps = jnp.concatenate([jnp.linspace(a_init if n_steps_init else a_far, a_far, n_steps_init + 1)[:-1], a_lightcone])
    psi1_v = nbody._scale_psi1_for_nu(psi1, box_size, a_steps[0], nu).reshape(-1, 3) if nu is not None else psi1_f
    x, p = nbody._lpt_state(bg, q, psi1_f, psi2_f, a_steps[0], psi1_v)

    n_mesh = mesh_factor * n

    def _force(x_, a_):
        scale = None if bg.nu is None else nbody._nu_scale_mesh(n_mesh, box_size, x_.dtype, a_, bg.nu)
        return nbody._pm_force(x_, n_mesh, box_size, scale)

    @jax.jit
    def _init_evolve(x_, p_):
        f_ = _force(x_, a_steps[0])
        for i in range(n_steps_init):
            k0, dr, k1 = (v.astype(x_.dtype) for v in nbody._step_factors(bg, a_steps[i], a_steps[i + 1]))
            p_ = p_ + k0 * f_
            x_ = x_ + dr * p_
            f_ = _force(x_, a_steps[i + 1])
            p_ = p_ + k1 * f_
        return x_, p_, f_

    @jax.jit
    def _half_kick(p_, f_, a0_, a1_):
        k0, dr, k1 = (v.astype(p_.dtype) for v in nbody._step_factors(bg, a0_, a1_))
        return p_ + k0 * f_, dr, k1

    @jax.jit
    def _finish_step(x_, p_half_, dr_, k1_, a1_):
        x_next = x_ + dr_ * p_half_
        f_next = _force(x_next, a1_)
        p_next = p_half_ + k1_ * f_next
        return x_next, p_next, f_next

    x, p, f = _init_evolve(x, p)
    box_halos: list[HaloCatalog | None] = [None] * n_shells
    h0_kms_mpc = 100.0 * float(cosmo.h)

    for g_idx, (lo, hi) in enumerate(groups):
        i = n_steps_init + g_idx
        a0, a1 = a_steps[i], a_steps[i + 1]
        p_half, dr, k1 = _half_kick(p, f, a0, a1)
        d1_start = float(bg.at(bg.d1, a0))
        gp_mid = float(bg.gp(jnp.sqrt(a0 * a1)))

        for s in range(lo, hi):
            chi_mid = 0.5 * (edges[s] + edges[s + 1])
            a_mid = float(bg.a_of_chi(jnp.asarray(chi_mid)))
            z_mid = 1.0 / a_mid - 1.0
            d1_mid = float(bg.at(bg.d1, jnp.asarray(a_mid)))
            dt_mid = np.float32((d1_mid - d1_start) / gp_mid)
            x_mid = x + dt_mid * p_half
            vel_mid = np.asarray(p_half, dtype=np.float32) * np.float32(h0_kms_mpc / a_mid)
            box_halos[s] = find_halos(
                x_mid, cosmo, box_size=box_size, z=z_mid, vel=vel_mid,
                linking_length=linking_length, min_particles=min_particles,
                so=so, remove_subhalos=remove_subhalos, backend=backend,
            )
        x, p, f = _finish_step(x, p_half, dr, k1, a1)

    return tile_halos_lightcone(box_halos, edges, cosmo, box_size=box_size, sky_cap_deg=sky_cap_deg)


def emulator_lightcone_halos(
    cosmo: Cosmology,
    delta: ArrayLike,
    *,
    box_size: float,
    chi_edges: ArrayLike | Sequence[float],
    shells_per_node: int = 1,
    tile: int = 64,
    linking_length: float = 0.2,
    min_particles: int = 20,
    so: bool = True,
    remove_subhalos: bool = True,
    sky_cap_deg: float | None = None,
    backend: Literal["auto", "jztree", "cpu"] = "auto",
) -> LightconeHaloCatalog:
    """Evaluate `nbody.emulator_displacement` at the nodes of `nbody.emulator_shells` and find haloes per shell."""
    n = delta.shape[0]
    edges = np.asarray(chi_edges, dtype=np.float64)
    n_shells = len(edges) - 1
    bg = nbody.background(cosmo)
    psi1, _ = nbody.lpt(delta, box_size)
    q = nbody._lattice(n, box_size, delta.dtype).reshape(-1, 3)

    def a_of_edge(chi):
        return jnp.asarray(1.0) if chi == 0.0 else bg.a_of_chi(jnp.asarray(chi))

    @jax.jit
    def node_pos(a_):
        psi = nbody.emulator_displacement(psi1, cosmo.omega_m, bg.at(bg.d1, a_), box_size=box_size, h=cosmo.h, tile=tile)
        return q + psi.reshape(-1, 3)

    box_halos: list[HaloCatalog | None] = [None] * n_shells
    a_hi = a_of_edge(edges[-1])
    x_hi = node_pos(a_hi)
    for hi in range(n_shells, 0, -shells_per_node):
        lo = max(0, hi - shells_per_node)
        a_lo = a_of_edge(edges[lo])
        x_lo = node_pos(a_lo)
        d_hi = float(bg.at(bg.d1, a_hi))
        d_lo = float(bg.at(bg.d1, a_lo))
        for s in range(lo, hi):
            chi_mid = 0.5 * (edges[s] + edges[s + 1])
            a_mid = float(bg.a_of_chi(jnp.asarray(chi_mid)))
            z_mid = 1.0 / a_mid - 1.0
            d_mid = float(bg.at(bg.d1, jnp.asarray(a_mid)))
            t = np.float32(np.clip((d_mid - d_hi) / (d_lo - d_hi), 0.0, 1.0))
            x_mid = x_hi + t * (x_lo - x_hi)
            box_halos[s] = find_halos(
                x_mid, cosmo, box_size=box_size, z=z_mid,
                linking_length=linking_length, min_particles=min_particles,
                so=so, remove_subhalos=remove_subhalos, backend=backend,
            )
        a_hi, x_hi = a_lo, x_lo

    return tile_halos_lightcone(box_halos, edges, cosmo, box_size=box_size, sky_cap_deg=sky_cap_deg)
