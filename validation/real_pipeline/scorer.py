"""Single exact sheared-arm metacalibration scorer for all real-pipeline tracks.

Every candidate is a function ``candidate(branch_obs)`` mapping the observables
of ONE metacal branch of ONE arm to either:

- ``w``: shape ``(n,)`` float array with ``w >= 0`` (weight-only estimator;
  unselected rows have ``w == 0``), or
- ``(w, e_hat)``: weight ``w`` of shape ``(n,)`` (``w >= 0``) and transformed
  ellipticity ``e_hat`` of shape ``(2, n)`` (e.g. ``e_score``).

The scorer applies ``candidate`` independently to all five metacal branches
(``ns, p1, m1, p2, m2``) of all four image-shear arms (``1p2z, 1m2z, 1z2p,
1z2m``), using each branch's and each arm's own columns, so selection and
weight responses are complete by construction.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import inspect
import json
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

from .cache import load_tile_metadata, load_truth
from .schema import (
    ARMS,
    BALROG_INJECTION_DATASETS,
    BRANCH_OBSERVABLE_KEYS,
    BRANCH_SUFFIX,
    BRANCHES,
    CACHE_DIR,
    G_IN,
    H_MCAL,
    OBSERVABLES,
    REDUNDANT_T_PSF_RECONV,
    STATIC_OBSERVABLES,
    TEST_LEDGER_PATH,
    TRUTH_COLUMNS,
    Z_BIN_NAMES,
    Z_EDGES,
)
from .split import TEST_BLOCKS, load_split, tiles_for_split

_OBSERVABLES_SET = frozenset(OBSERVABLES)
_STATIC_SET = frozenset(STATIC_OBSERVABLES)
_BRANCH_KEYS_SET = frozenset(BRANCH_OBSERVABLE_KEYS)
_TRUTH_SET = frozenset(TRUTH_COLUMNS)

# Map branch-generic scalar names to raw per-branch NGMIX prefixes.
_BRANCH_COL_PREFIX: dict[str, str] = {
    "g1": "NGMIX_G1",
    "g2": "NGMIX_G2",
    "g1_err": "NGMIX_G1_ERR",
    "g2_err": "NGMIX_G2_ERR",
    "ngmix_flags": "NGMIX_FLAGS",
    "T": "NGMIX_T",
    "T_err": "NGMIX_T_ERR",
    "T_psf_reconv": "NGMIX_T_PSF_RECONV",
    "flux": "NGMIX_FLUX",
    "flux_err": "NGMIX_FLUX_ERR",
}

# Core columns needed by standard selection + metacal response on every arm.
_CORE_OBS_COLS: tuple[str, ...] = (
    "FLAGS",
    "PRIMARY",
    "MASK_4_Stars",
    "N_EPOCH",
    "MAG_AUTO",
    "NGMIX_MCAL_TYPES_FAIL",
    "NGMIX_N_EPOCH",
    "NGMIX_G1_PSF_ORIG_NOSHEAR",
    "NGMIX_G2_PSF_ORIG_NOSHEAR",
    "NGMIX_T_PSF_RECONV_NOSHEAR",
    *(
        f"{prefix}_{suffix}"
        for suffix in BRANCH_SUFFIX.values()
        for prefix in (
            "NGMIX_G1",
            "NGMIX_G2",
            "NGMIX_FLAGS",
            "NGMIX_T",
            "NGMIX_FLUX",
            "NGMIX_FLUX_ERR",
        )
    ),
)

_METRIC_KEYS: tuple[str, ...] = (
    "m",
    "m1",
    "m2",
    "c1",
    "c2",
    "R_shear",
    "R_sel",
    "R_total",
    "R_joint",
    "n_gal",
    "n_eff",
    "sigma_e",
    "sigma_gamma",
    "shear_info",
    "weighted_blend_fraction",
)


class TruthAccessError(KeyError):
    """Raised when a candidate attempts to read a simulation truth column."""


class _ArmObsStore:
    """Lazy, strictly observable-only column store for one cached arm file."""

    def __init__(
        self,
        obs_path: Path,
        initial_cols: set[str],
        discovered_cols: set[str],
    ) -> None:
        self._path = obs_path
        self._pf = pq.ParquetFile(obs_path)
        self._file_cols = set(self._pf.schema_arrow.names)
        unexpected = self._file_cols - _OBSERVABLES_SET
        if unexpected:
            raise RuntimeError(
                f"Non-observable columns found in {obs_path}: {sorted(unexpected)}"
            )
        self._discovered = discovered_cols
        self._data: dict[str, np.ndarray] = {}
        self._load_cols(initial_cols)
        self.n_rows = len(next(iter(self._data.values())))

    def _resolve_disk_col(self, col: str) -> str:
        if col in self._file_cols:
            return col
        if (
            col in REDUNDANT_T_PSF_RECONV
            and "NGMIX_T_PSF_RECONV_NOSHEAR" in self._file_cols
        ):
            return "NGMIX_T_PSF_RECONV_NOSHEAR"
        raise KeyError(f"Observable column {col!r} not present in {self._path}")

    def _load_cols(self, cols: set[str]) -> None:
        to_read: list[str] = []
        aliases: list[tuple[str, str]] = []
        for col in sorted(cols):
            if col in self._data:
                continue
            if col not in _OBSERVABLES_SET:
                raise ValueError(f"Refusing to load non-observable column {col!r}")
            disk_col = self._resolve_disk_col(col)
            if disk_col not in self._data and disk_col not in to_read:
                to_read.append(disk_col)
            if disk_col != col:
                aliases.append((col, disk_col))
        if to_read:
            tbl = self._pf.read(columns=to_read, use_threads=False)
            for c in to_read:
                self._data[c] = tbl[c].to_numpy(zero_copy_only=False)
        for col, disk_col in aliases:
            self._data[col] = self._data[disk_col]

    def get_col(self, col: str) -> np.ndarray:
        if col not in self._data:
            self._discovered.add(col)
            self._load_cols({col})
        return self._data[col]


class BranchObs(Mapping[str, np.ndarray]):
    """Read-only observable view of ONE metacal branch of ONE arm.

    Exposes branch-independent observables plus branch-generic keys (``g1``,
    ``g2``, ``snr``, ``size``, ``T``, ``flux``, ...). Never exposes truth
    columns or other metacal branches' columns.
    """

    def __init__(
        self,
        store: _ArmObsStore,
        branch: str,
        *,
        strict_truth_audit: bool = False,
    ) -> None:
        if branch not in BRANCH_SUFFIX:
            raise ValueError(f"Unknown metacal branch {branch!r}")
        self._store = store
        self._branch = branch
        self._suffix = BRANCH_SUFFIX[branch]
        self._strict_truth_audit = strict_truth_audit
        self._computed: dict[str, np.ndarray] = {}
        self.accessed_keys: set[str] = set()

    @property
    def n_rows(self) -> int:
        return self._store.n_rows

    def _check_key(self, key: Any) -> None:
        if isinstance(key, str) and key in _TRUTH_SET:
            raise TruthAccessError(
                f"Candidate attempted to access simulation truth column {key!r}"
            )

    def __getitem__(self, key: str) -> np.ndarray:
        self._check_key(key)
        if key not in _BRANCH_KEYS_SET:
            raise KeyError(f"Column {key!r} is not an allowed single-branch observable")
        self.accessed_keys.add(key)
        if key in _STATIC_SET:
            return self._store.get_col(key)
        if key in _BRANCH_COL_PREFIX:
            return self._store.get_col(f"{_BRANCH_COL_PREFIX[key]}_{self._suffix}")
        if key == "snr":
            if "snr" not in self._computed:
                flux = self._store.get_col(f"NGMIX_FLUX_{self._suffix}").astype(
                    np.float64, copy=False
                )
                ferr = self._store.get_col(f"NGMIX_FLUX_ERR_{self._suffix}").astype(
                    np.float64, copy=False
                )
                with np.errstate(divide="ignore", invalid="ignore"):
                    self._computed["snr"] = flux / ferr
            return self._computed["snr"]
        if key == "size":
            if "size" not in self._computed:
                t_gal = self._store.get_col(f"NGMIX_T_{self._suffix}").astype(
                    np.float64, copy=False
                )
                t_psf = self._store.get_col(
                    f"NGMIX_T_PSF_RECONV_{self._suffix}"
                ).astype(np.float64, copy=False)
                with np.errstate(divide="ignore", invalid="ignore"):
                    self._computed["size"] = t_gal / t_psf
            return self._computed["size"]
        raise KeyError(key)

    def get(self, key: str, default: Any = None) -> Any:
        self._check_key(key)
        if key in _BRANCH_KEYS_SET:
            return self[key]
        return default

    def __contains__(self, key: object) -> bool:
        if self._strict_truth_audit:
            self._check_key(key)
        return isinstance(key, str) and key in _BRANCH_KEYS_SET

    def __iter__(self) -> Iterator[str]:
        return iter(BRANCH_OBSERVABLE_KEYS)

    def __len__(self) -> int:
        return len(BRANCH_OBSERVABLE_KEYS)


def preselect_mask(
    obs: Mapping[str, np.ndarray], *, sky_mask: str = "mask4"
) -> np.ndarray:
    """Exact UNIONS v2.1.0-rc.2 / ``mask_v2.0_im_sim.yaml`` preselection."""
    flags = np.asarray(obs["FLAGS"], dtype=np.int64) & ~16
    mag = np.asarray(obs["MAG_AUTO"], dtype=np.float64)
    keep = (
        (flags <= 2)
        & np.asarray(obs["PRIMARY"], dtype=bool)
        & (np.asarray(obs["N_EPOCH"]) >= 2)
        & (mag >= 15.0)
        & (mag <= 30.0)
        & (np.asarray(obs["NGMIX_MCAL_TYPES_FAIL"]) == 0)
        & (np.asarray(obs["NGMIX_N_EPOCH"]) >= 1)
        & (np.asarray(obs["NGMIX_G1_PSF_ORIG_NOSHEAR"]) != -10)
        & (np.asarray(obs["NGMIX_G2_PSF_ORIG_NOSHEAR"]) != -10)
    )
    if sky_mask == "mask4":
        keep &= ~np.asarray(obs["MASK_4_Stars"], dtype=bool)
    elif sky_mask == "full_v2":
        keep &= ~(
            np.asarray(obs["MASK_4_Stars"], dtype=bool)
            | np.asarray(obs["MASK_8_Manual"], dtype=bool)
            | np.asarray(obs["MASK_64_r"], dtype=bool)
            | np.asarray(obs["MASK_1024_Maximask"], dtype=bool)
        )
    elif sky_mask != "none":
        raise ValueError(f"Unknown sky_mask {sky_mask!r}")
    return keep


def metacal_select(
    branch_obs: Mapping[str, np.ndarray],
    *,
    snr_min: float = 10.0,
    snr_max: float = 500.0,
    size_min: float = 0.4,
    size_max: float = 9.0,
    size_corr_ell: bool = False,
) -> np.ndarray:
    """Exact ``sp_validation.response.select`` cut on one metacal branch."""
    snr = np.asarray(branch_obs["snr"], dtype=np.float64)
    size = np.asarray(branch_obs["size"], dtype=np.float64)
    size_cut = size
    if size_corr_ell:
        e2 = (
            np.asarray(branch_obs["g1"], dtype=np.float64) ** 2
            + np.asarray(branch_obs["g2"], dtype=np.float64) ** 2
        )
        size_cut = size * (1.0 - e2) / (1.0 + e2)
    with np.errstate(invalid="ignore"):
        return (
            (np.asarray(branch_obs["ngmix_flags"]) == 0)
            & (snr > snr_min)
            & (snr < snr_max)
            & (size_cut > size_min)
            & (size_cut < size_max)
            & np.isfinite(snr)
            & np.isfinite(size)
        )


def _eval_candidate(
    candidate: Callable[[Mapping[str, np.ndarray]], Any],
    branch_obs: BranchObs,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Call candidate on one branch and validate its output."""
    n = branch_obs.n_rows
    out = candidate(branch_obs)
    if isinstance(out, tuple):
        if len(out) != 2:
            raise ValueError(
                f"Candidate tuple output must be (w, e_hat), got length {len(out)}"
            )
        w_raw, e_raw = out
        w = np.asarray(w_raw, dtype=np.float64)
        e_hat = np.asarray(e_raw, dtype=np.float64)
        if e_hat.shape != (2, n):
            raise ValueError(
                f"Candidate transformed ellipticity must have shape (2, {n}), got {e_hat.shape}"
            )
    else:
        w = np.asarray(out, dtype=np.float64)
        e_hat = None

    if w.shape != (n,):
        raise ValueError(f"Candidate weight must have shape ({n},), got {w.shape}")
    if not np.all(np.isfinite(w)):
        raise ValueError("Candidate returned non-finite weights")
    if np.any(w < 0.0):
        raise ValueError(f"Candidate returned negative weights (min={w.min():.6g})")
    if e_hat is not None:
        pos = w > 0.0
        if np.any(pos) and not np.all(np.isfinite(e_hat[:, pos])):
            raise ValueError(
                "Candidate returned non-finite e_hat on positive-weight rows"
            )
    return w, e_hat


def assert_candidate_observable_only(
    candidate: Callable[[Mapping[str, np.ndarray]], Any],
    *,
    dataset: str = "dark_rc2",
    tile: str | None = None,
    arm: str = "1p2z",
    cache_dir: Path = CACHE_DIR,
) -> set[str]:
    """Audit a candidate on one cached arm, failing if it reads any truth column."""
    if tile is None:
        tile = min((Path(cache_dir) / "obs" / dataset).iterdir()).name
    obs_path = Path(cache_dir) / "obs" / dataset / tile / f"{arm}.parquet"
    discovered: set[str] = set()
    store = _ArmObsStore(obs_path, set(_CORE_OBS_COLS), discovered)
    accessed: set[str] = set()
    for b in BRANCHES:
        bobs = BranchObs(store, b, strict_truth_audit=True)
        _eval_candidate(candidate, bobs)
        accessed |= bobs.accessed_keys
    bad = accessed - _BRANCH_KEYS_SET
    if bad:
        raise AssertionError(f"Candidate accessed disallowed keys: {sorted(bad)}")
    return accessed


def assign_z_bins(z_true: np.ndarray) -> np.ndarray:
    """Assign true-z bin indices 1..4 for Z_EDGES (0 = out of range)."""
    z = np.asarray(z_true, dtype=np.float64)
    edges = np.asarray(Z_EDGES, dtype=np.float64)
    n_bin = len(edges) - 1
    idx = np.searchsorted(edges, z, side="right")
    valid = np.isfinite(z) & (z >= edges[0]) & (z < edges[-1])
    return np.where(valid, np.clip(idx, 1, n_bin), 0).astype(np.int32)


def _candidate_fingerprint(
    candidate: Callable, name: str | None = None
) -> tuple[str, str]:
    cname = (
        name
        or getattr(candidate, "name", None)
        or getattr(candidate, "__name__", type(candidate).__name__)
    )
    h = hashlib.sha256()
    h.update(cname.encode())
    try:
        h.update(inspect.getsource(candidate).encode())
    except (OSError, TypeError):
        h.update(repr(candidate).encode())
    params = getattr(candidate, "__dict__", None)
    if params:
        for k in sorted(params):
            v = params[k]
            if isinstance(v, np.ndarray):
                h.update(k.encode())
                h.update(v.tobytes())
            else:
                h.update(f"{k}={v!r}".encode())
    return cname, h.hexdigest()[:16]


def _default_caller() -> str:
    for frame in inspect.stack()[2:]:
        fname = Path(frame.filename).name
        if fname != Path(__file__).name:
            return f"{fname}:{frame.function}:{frame.lineno}"
    return "unknown"


class _UnitAccum:
    """Additive per-unit sufficient statistics across 4 arms for one sample slice.

    All arrays are shaped with axis 0 = arm index (0..3 for ARMS):
    - ``n_gal`` (4,): count of rows with w_ns > 0
    - ``w_sum`` (4, 5): sum w_b per branch
    - ``w2_sum`` (4,): sum w_ns^2
    - ``w_blend`` (4,): sum w_ns on blended rows
    - ``e_ns_sum`` (4, 5, 2): sum w_b * e_hat_ns (or raw g_ns)
    - ``e_own_sum`` (4, 5, 2): sum w_b * e_hat_b (or raw g_b)
    - ``rg_sum`` (4, 2, 2): sum w_ns * (g_{j+} - g_{j-}) / (2h) (weight-only)
    - ``w2_e_sum`` (4, 2): sum w_ns^2 * e_hat_ns
    - ``w2_e2_sum`` (4,): sum w_ns^2 * (e_hat_ns_1^2 + e_hat_ns_2^2) / 2
    """

    __slots__ = (
        "e_ns_sum",
        "e_own_sum",
        "n_gal",
        "rg_sum",
        "w2_e2_sum",
        "w2_e_sum",
        "w2_sum",
        "w_blend",
        "w_sum",
    )

    def __init__(self) -> None:
        self.n_gal = np.zeros(4, dtype=np.float64)
        self.w_sum = np.zeros((4, 5), dtype=np.float64)
        self.w2_sum = np.zeros(4, dtype=np.float64)
        self.w_blend = np.zeros(4, dtype=np.float64)
        self.e_ns_sum = np.zeros((4, 5, 2), dtype=np.float64)
        self.e_own_sum = np.zeros((4, 5, 2), dtype=np.float64)
        self.rg_sum = np.zeros((4, 2, 2), dtype=np.float64)
        self.w2_e_sum = np.zeros((4, 2), dtype=np.float64)
        self.w2_e2_sum = np.zeros(4, dtype=np.float64)

    def add_arm(
        self,
        arm_idx: int,
        mask: np.ndarray,
        w_br: list[np.ndarray],
        e_br: list[np.ndarray],
        pos_br: list[np.ndarray],
        rg_per_obj: np.ndarray | None,
        is_blend: np.ndarray,
    ) -> None:
        p0 = mask & pos_br[0]
        if np.any(p0):
            w0 = w_br[0][p0]
            e0_0 = e_br[0][0, p0]
            e0_1 = e_br[0][1, p0]
            self.n_gal[arm_idx] += float(len(w0))
            w0_sq = w0 * w0
            self.w2_sum[arm_idx] += float(w0_sq.sum())
            self.w_blend[arm_idx] += float(w0[is_blend[p0]].sum())
            self.w2_e_sum[arm_idx, 0] += float(np.dot(w0_sq, e0_0))
            self.w2_e_sum[arm_idx, 1] += float(np.dot(w0_sq, e0_1))
            self.w2_e2_sum[arm_idx] += float(
                0.5 * np.dot(w0_sq, e0_0 * e0_0 + e0_1 * e0_1)
            )
            w0_sum = float(w0.sum())
            e0_w0 = float(np.dot(w0, e0_0))
            e1_w0 = float(np.dot(w0, e0_1))
            self.w_sum[arm_idx, 0] += w0_sum
            self.e_ns_sum[arm_idx, 0, 0] += e0_w0
            self.e_ns_sum[arm_idx, 0, 1] += e1_w0
            self.e_own_sum[arm_idx, 0, 0] += e0_w0
            self.e_own_sum[arm_idx, 0, 1] += e1_w0
            if rg_per_obj is not None:
                self.rg_sum[arm_idx, 0, 0] += float(np.dot(w0, rg_per_obj[0, 0, p0]))
                self.rg_sum[arm_idx, 1, 0] += float(np.dot(w0, rg_per_obj[1, 0, p0]))
                self.rg_sum[arm_idx, 0, 1] += float(np.dot(w0, rg_per_obj[0, 1, p0]))
                self.rg_sum[arm_idx, 1, 1] += float(np.dot(w0, rg_per_obj[1, 1, p0]))

        for b in range(1, 5):
            pb = mask & pos_br[b]
            if not np.any(pb):
                continue
            wb = w_br[b][pb]
            self.w_sum[arm_idx, b] += float(wb.sum())
            self.e_ns_sum[arm_idx, b, 0] += float(np.dot(wb, e_br[0][0, pb]))
            self.e_ns_sum[arm_idx, b, 1] += float(np.dot(wb, e_br[0][1, pb]))
            self.e_own_sum[arm_idx, b, 0] += float(np.dot(wb, e_br[b][0, pb]))
            self.e_own_sum[arm_idx, b, 1] += float(np.dot(wb, e_br[b][1, pb]))


def _metrics_from_sums(
    n_gal: np.ndarray,
    w_sum: np.ndarray,
    w2_sum: np.ndarray,
    w_blend: np.ndarray,
    e_ns_sum: np.ndarray,
    e_own_sum: np.ndarray,
    rg_sum: np.ndarray,
    w2_e_sum: np.ndarray,
    w2_e2_sum: np.ndarray,
    *,
    transformed: bool,
    g_in: float = G_IN,
    h_mcal: float = H_MCAL,
) -> dict[str, float]:
    """Compute exact mean-form metacal metrics from summed 4-arm statistics."""
    if np.any(w_sum <= 0.0) or np.any(w2_sum <= 0.0):
        return {k: float("nan") for k in _METRIC_KEYS}

    g_hat = np.empty((4, 2), dtype=np.float64)
    r_sh_tr = np.empty(4, dtype=np.float64)
    r_sel_tr = np.empty(4, dtype=np.float64)
    r_tot_tr = np.empty(4, dtype=np.float64)
    r_jnt_tr = np.empty(4, dtype=np.float64)
    n_eff_arm = np.empty(4, dtype=np.float64)
    sig_e_arm = np.empty(4, dtype=np.float64)
    sig_g_arm = np.empty(4, dtype=np.float64)
    info_arm = np.empty(4, dtype=np.float64)

    for a in range(4):
        m_ns = e_ns_sum[a] / w_sum[a, :, None]  # (5, 2)
        m_own = e_own_sum[a] / w_sum[a, :, None]  # (5, 2)
        r_sel = np.empty((2, 2), dtype=np.float64)
        r_sel[:, 0] = (m_ns[1] - m_ns[2]) / (2.0 * h_mcal)
        r_sel[:, 1] = (m_ns[3] - m_ns[4]) / (2.0 * h_mcal)
        r_jnt = np.empty((2, 2), dtype=np.float64)
        r_jnt[:, 0] = (m_own[1] - m_own[2]) / (2.0 * h_mcal)
        r_jnt[:, 1] = (m_own[3] - m_own[4]) / (2.0 * h_mcal)

        if transformed:
            r_tot = r_jnt
            r_sh = r_jnt - r_sel
            # Isotropic scalar trace matches score_dark_rc2_escore.py and avoids
            # doubling the O(g_in^2) cubic saturation anisotropy of R_11 vs R_22
            # for nonlinear radial estimators psi(e) = e W(|e|) at g_in = 0.025.
            r_iso = 0.5 * (r_tot[0, 0] + r_tot[1, 1])
            g_hat[a] = m_ns[0] / r_iso
        else:
            r_sh = rg_sum[a] / w_sum[a, 0]
            r_tot = r_sh + r_sel
            g_hat[a] = np.linalg.solve(r_tot, m_ns[0])
        r_sh_tr[a] = 0.5 * (r_sh[0, 0] + r_sh[1, 1])
        r_sel_tr[a] = 0.5 * (r_sel[0, 0] + r_sel[1, 1])
        r_tot_tr[a] = 0.5 * (r_tot[0, 0] + r_tot[1, 1])
        r_jnt_tr[a] = 0.5 * (r_jnt[0, 0] + r_jnt[1, 1])

        w0 = w_sum[a, 0]
        w2 = w2_sum[a]
        neff = (w0 * w0) / w2
        mean_e = m_ns[0]
        # Centered weighted variance per component: sum w^2 (e - mean_e)^2 / (2 sum w^2)
        var_e = (
            w2_e2_sum[a]
            - (w2_e_sum[a, 0] * mean_e[0] + w2_e_sum[a, 1] * mean_e[1])
            + 0.5 * w2 * (mean_e[0] * mean_e[0] + mean_e[1] * mean_e[1])
        ) / w2
        var_e = max(float(var_e), 1e-30)
        sig_e = float(np.sqrt(var_e))
        sig_g = sig_e / max(abs(r_tot_tr[a]), 1e-30)
        n_eff_arm[a] = neff
        sig_e_arm[a] = sig_e
        sig_g_arm[a] = sig_g
        info_arm[a] = neff / (sig_g * sig_g)

    m1 = (g_hat[0, 0] - g_hat[1, 0]) / (2.0 * g_in) - 1.0
    c1 = 0.5 * (g_hat[0, 0] + g_hat[1, 0])
    m2 = (g_hat[2, 1] - g_hat[3, 1]) / (2.0 * g_in) - 1.0
    c2 = 0.5 * (g_hat[2, 1] + g_hat[3, 1])
    m = 0.5 * (m1 + m2)

    return {
        "m": float(m),
        "m1": float(m1),
        "m2": float(m2),
        "c1": float(c1),
        "c2": float(c2),
        "R_shear": float(np.mean(r_sh_tr)),
        "R_sel": float(np.mean(r_sel_tr)),
        "R_total": float(np.mean(r_tot_tr)),
        "R_joint": float(np.mean(r_jnt_tr)),
        "n_gal": float(np.mean(n_gal)),
        "n_eff": float(np.mean(n_eff_arm)),
        "sigma_e": float(np.mean(sig_e_arm)),
        "sigma_gamma": float(np.mean(sig_g_arm)),
        "shear_info": float(np.mean(info_arm)),
        "weighted_blend_fraction": float(w_blend.sum() / w_sum[:, 0].sum()),
    }


def _summarize_units(
    unit_accums: list[_UnitAccum],
    unit_labels: list[str],
    *,
    transformed: bool,
) -> dict[str, Any]:
    """Compute point estimates and delete-one-unit jackknife errors."""
    k_units = len(unit_accums)
    n_gal = np.array([u.n_gal for u in unit_accums])
    w_sum = np.array([u.w_sum for u in unit_accums])
    w2_sum = np.array([u.w2_sum for u in unit_accums])
    w_blend = np.array([u.w_blend for u in unit_accums])
    e_ns_sum = np.array([u.e_ns_sum for u in unit_accums])
    e_own_sum = np.array([u.e_own_sum for u in unit_accums])
    rg_sum = np.array([u.rg_sum for u in unit_accums])
    w2_e_sum = np.array([u.w2_e_sum for u in unit_accums])
    w2_e2_sum = np.array([u.w2_e2_sum for u in unit_accums])

    tot_n = n_gal.sum(0)
    tot_w = w_sum.sum(0)
    tot_w2 = w2_sum.sum(0)
    tot_wb = w_blend.sum(0)
    tot_ens = e_ns_sum.sum(0)
    tot_eown = e_own_sum.sum(0)
    tot_rg = rg_sum.sum(0)
    tot_w2e = w2_e_sum.sum(0)
    tot_w2e2 = w2_e2_sum.sum(0)

    full = _metrics_from_sums(
        tot_n,
        tot_w,
        tot_w2,
        tot_wb,
        tot_ens,
        tot_eown,
        tot_rg,
        tot_w2e,
        tot_w2e2,
        transformed=transformed,
    )

    jk_deleted: dict[str, list[float]] = {k: [] for k in _METRIC_KEYS}
    out: dict[str, Any] = dict(full)

    if k_units >= 2:
        for i in range(k_units):
            d = _metrics_from_sums(
                tot_n - n_gal[i],
                tot_w - w_sum[i],
                tot_w2 - w2_sum[i],
                tot_wb - w_blend[i],
                tot_ens - e_ns_sum[i],
                tot_eown - e_own_sum[i],
                tot_rg - rg_sum[i],
                tot_w2e - w2_e_sum[i],
                tot_w2e2 - w2_e2_sum[i],
                transformed=transformed,
            )
            for mk in _METRIC_KEYS:
                jk_deleted[mk].append(d[mk])
        for mk in _METRIC_KEYS:
            arr = np.asarray(jk_deleted[mk], dtype=np.float64)
            if np.all(np.isfinite(arr)):
                err = float(
                    np.sqrt((k_units - 1.0) / k_units * np.sum((arr - arr.mean()) ** 2))
                )
            else:
                err = float("nan")
            out[f"{mk}_err"] = err
    else:
        for mk in _METRIC_KEYS:
            out[f"{mk}_err"] = float("nan")

    out["_jk_labels"] = list(unit_labels)
    out["_jk_deleted"] = jk_deleted
    return out


def _resolve_tile_list(
    dataset: str,
    split: str | None,
    tiles: list[str] | None,
    cache_dir: Path,
) -> list[tuple[str, str, int, float]]:
    """Return list of ``(sub_dataset, tile, block, seeing_fwhm)`` tuples."""
    if dataset == "balrog_combined40":
        sub_datasets = ("b0_balrog", "b3_balrog")
    elif dataset == "syn_combined40":
        sub_datasets = ("b0_syn_clean", "b3_syn")
    else:
        sub_datasets = (dataset,)

    rows: list[tuple[str, str, int, float]] = []
    allowed_tiles: set[str] | None = set(tiles) if tiles is not None else None
    if dataset == "dark_rc2" and allowed_tiles is None:
        allowed_tiles = set(tiles_for_split(split or "test"))

    for ds in sub_datasets:
        meta = load_tile_metadata(ds, cache_dir=cache_dir)
        for m in sorted(meta, key=lambda r: r["tile"]):
            if allowed_tiles is not None and m["tile"] not in allowed_tiles:
                continue
            rows.append((ds, m["tile"], int(m["block"]), float(m["seeing_fwhm"])))
    if not rows:
        raise ValueError(
            f"No cached tiles matched dataset={dataset!r}, split={split!r}, tiles={tiles!r}"
        )
    return rows


def score_candidate(
    candidate: Callable[[Mapping[str, np.ndarray]], Any],
    *,
    dataset: str = "dark_rc2",
    split: str | None = "test",
    tiles: list[str] | None = None,
    name: str | None = None,
    jk_unit: str | None = None,
    cache_dir: Path = CACHE_DIR,
    ledger_path: Path | None = TEST_LEDGER_PATH,
    caller: str | None = None,
) -> dict[str, Any]:
    """Score a candidate weight/estimator function on real ShapePipe sheared arms.

    Parameters
    ----------
    candidate : callable
        Maps a single-branch observable view ``BranchObs`` to per-object weights
        ``w >= 0`` of shape ``(n,)``, or ``(w, e_hat)`` with ``e_hat`` of shape
        ``(2, n)``.
    dataset : str
        ``"dark_rc2"``, ``"balrog_combined40"``, ``"syn_combined40"``, or any
        individual Balrog/syn dataset (``"b0_balrog"``, ``"b3_balrog"``,
        ``"b3_balrog_rc2psf"``, ``"b0_syn_clean"``, ``"b3_syn"``).
    split : str or None
        For ``dark_rc2``: ``"train"``, ``"val"``, ``"test"``, or ``"all"``.
        Ignored for Balrog datasets unless ``tiles`` is given.
    tiles : list of str, optional
        Explicit subset of tiles to score.
    name : str, optional
        Human-readable name recorded in output and test ledger.
    jk_unit : {"block", "tile"}, optional
        Jackknife resampling unit. Defaults to ``"block"`` on ``dark_rc2`` and
        ``"tile"`` on Balrog/syn datasets.
    cache_dir : Path
        Root of the referee cache.
    ledger_path : Path or None
        JSONL test ledger file; appended whenever any dark-rc2 test block is touched.
    caller : str, optional
        Caller label for the test ledger.
    """
    cache_dir = Path(cache_dir)
    tile_entries = _resolve_tile_list(dataset, split, tiles, cache_dir)
    if jk_unit is None:
        jk_unit = "block" if dataset == "dark_rc2" else "tile"
    if jk_unit not in ("block", "tile"):
        raise ValueError(f"jk_unit must be 'block' or 'tile', got {jk_unit!r}")

    cname, chash = _candidate_fingerprint(candidate, name)

    # Determine jackknife unit label for each tile.
    def _unit_key(sub_ds: str, tile: str, block: int) -> str:
        return f"block_{block:02d}" if jk_unit == "block" else f"{sub_ds}:{tile}"

    unit_labels = sorted({_unit_key(ds, t, b) for ds, t, b, _ in tile_entries})
    unit_idx_map = {u: i for i, u in enumerate(unit_labels)}

    # Also track seeing-split units (tiles with FWHM < 0.75 vs >= 0.75).
    lt_entries = [e for e in tile_entries if e[3] < 0.75]
    ge_entries = [e for e in tile_entries if e[3] >= 0.75]
    lt_labels = sorted({_unit_key(ds, t, b) for ds, t, b, _ in lt_entries})
    ge_labels = sorted({_unit_key(ds, t, b) for ds, t, b, _ in ge_entries})
    lt_idx_map = {u: i for i, u in enumerate(lt_labels)}
    ge_idx_map = {u: i for i, u in enumerate(ge_labels)}

    slices = ("all",) + Z_BIN_NAMES + ("iso", "blend")
    accums: dict[str, list[_UnitAccum]] = {
        s: [_UnitAccum() for _ in unit_labels] for s in slices
    }
    acc_seeing_lt = [_UnitAccum() for _ in lt_labels]
    acc_seeing_ge = [_UnitAccum() for _ in ge_labels]

    # Columns discovered lazily on first arm; reused on all remaining arms.
    discovered_cols: set[str] = set(_CORE_OBS_COLS)
    req_attr = getattr(candidate, "required_columns", None)
    if req_attr is not None:
        for c in req_attr:
            if c in _STATIC_SET:
                discovered_cols.add(c)
            elif c in _BRANCH_COL_PREFIX:
                for suf in BRANCH_SUFFIX.values():
                    discovered_cols.add(f"{_BRANCH_COL_PREFIX[c]}_{suf}")
            elif c in _OBSERVABLES_SET:
                discovered_cols.add(c)

    transformed_flag: bool | None = None

    for sub_ds, tile, block, fwhm in tile_entries:
        is_balrog = sub_ds in BALROG_INJECTION_DATASETS
        uk = _unit_key(sub_ds, tile, block)
        ui = unit_idx_map[uk]

        for arm_idx, arm in enumerate(ARMS):
            obs_path = cache_dir / "obs" / sub_ds / tile / f"{arm}.parquet"
            store = _ArmObsStore(obs_path, discovered_cols, discovered_cols)
            n = store.n_rows

            w_br: list[np.ndarray] = []
            e_br: list[np.ndarray] = []
            raw_g_br: list[np.ndarray] = []
            for b in BRANCHES:
                bobs = BranchObs(store, b)
                wb, eh = _eval_candidate(candidate, bobs)
                is_t = eh is not None
                if transformed_flag is None:
                    transformed_flag = is_t
                elif transformed_flag != is_t:
                    raise ValueError(
                        "Candidate switched between weight-only and (w, e_hat) outputs across branches"
                    )
                g_b = np.vstack(
                    [
                        bobs["g1"].astype(np.float64, copy=False),
                        bobs["g2"].astype(np.float64, copy=False),
                    ]
                )
                raw_g_br.append(g_b)
                w_br.append(wb)
                e_br.append(eh if eh is not None else g_b)

            pos_br = [wb > 0.0 for wb in w_br]
            # Per-object R_g for weight-only candidates (exact response.py definition).
            rg_per_obj: np.ndarray | None = None
            if not transformed_flag:
                rg_per_obj = np.zeros((2, 2, n), dtype=np.float64)
                p0_all = pos_br[0]
                if np.any(p0_all):
                    inv_2h = 1.0 / (2.0 * H_MCAL)
                    rg_per_obj[0, 0, p0_all] = (
                        raw_g_br[1][0, p0_all] - raw_g_br[2][0, p0_all]
                    ) * inv_2h
                    rg_per_obj[1, 0, p0_all] = (
                        raw_g_br[1][1, p0_all] - raw_g_br[2][1, p0_all]
                    ) * inv_2h
                    rg_per_obj[0, 1, p0_all] = (
                        raw_g_br[3][0, p0_all] - raw_g_br[4][0, p0_all]
                    ) * inv_2h
                    rg_per_obj[1, 1, p0_all] = (
                        raw_g_br[3][1, p0_all] - raw_g_br[4][1, p0_all]
                    ) * inv_2h

            # Truth is read ONLY here, strictly for z-binning & reporting splits.
            if is_balrog:
                truth = load_truth(
                    sub_ds,
                    tile,
                    arm,
                    columns=("Z_TRUE", "R_REAL_ARCSEC"),
                    cache_dir=cache_dir,
                )
                z_bin = assign_z_bins(truth["Z_TRUE"])
                r_real = truth["R_REAL_ARCSEC"]
                is_iso = np.isfinite(r_real) & (r_real >= 1.5)
                is_blend = np.isfinite(r_real) & (r_real < 1.5)
            else:
                truth = load_truth(
                    sub_ds,
                    tile,
                    arm,
                    columns=("Z_TRUE", "N_TRUTH"),
                    cache_dir=cache_dir,
                )
                z_bin = assign_z_bins(truth["Z_TRUE"])
                n_tr = truth["N_TRUTH"]
                is_iso = n_tr == 1
                is_blend = n_tr > 1

            all_mask = np.ones(n, dtype=bool)
            accums["all"][ui].add_arm(
                arm_idx, all_mask, w_br, e_br, pos_br, rg_per_obj, is_blend
            )
            for bi, bname in enumerate(Z_BIN_NAMES, start=1):
                accums[bname][ui].add_arm(
                    arm_idx, z_bin == bi, w_br, e_br, pos_br, rg_per_obj, is_blend
                )
            accums["iso"][ui].add_arm(
                arm_idx, is_iso, w_br, e_br, pos_br, rg_per_obj, is_blend
            )
            accums["blend"][ui].add_arm(
                arm_idx, is_blend, w_br, e_br, pos_br, rg_per_obj, is_blend
            )

            if fwhm < 0.75:
                acc_seeing_lt[lt_idx_map[uk]].add_arm(
                    arm_idx, all_mask, w_br, e_br, pos_br, rg_per_obj, is_blend
                )
            else:
                acc_seeing_ge[ge_idx_map[uk]].add_arm(
                    arm_idx, all_mask, w_br, e_br, pos_br, rg_per_obj, is_blend
                )

    transformed = bool(transformed_flag)
    overall = _summarize_units(accums["all"], unit_labels, transformed=transformed)
    bins = {
        bname: _summarize_units(accums[bname], unit_labels, transformed=transformed)
        for bname in Z_BIN_NAMES
    }
    diagnostics: dict[str, Any] = {
        "isolated": _summarize_units(
            accums["iso"], unit_labels, transformed=transformed
        ),
        "blended": _summarize_units(
            accums["blend"], unit_labels, transformed=transformed
        ),
        "blend_definition": (
            "R_REAL_ARCSEC < 1.5 (iso >= 1.5)"
            if dataset in ("balrog_combined40", *BALROG_INJECTION_DATASETS)
            else "N_TRUTH > 1 (iso == 1)"
        ),
        "weighted_blend_fraction": {
            "all": overall["weighted_blend_fraction"],
            **{bname: bins[bname]["weighted_blend_fraction"] for bname in Z_BIN_NAMES},
        },
        "seeing_lt_075": (
            _summarize_units(acc_seeing_lt, lt_labels, transformed=transformed)
            if lt_entries
            else None
        ),
        "seeing_ge_075": (
            _summarize_units(acc_seeing_ge, ge_labels, transformed=transformed)
            if ge_entries
            else None
        ),
        "n_tiles_seeing_lt_075": len(lt_entries),
        "n_tiles_seeing_ge_075": len(ge_entries),
    }

    result: dict[str, Any] = {
        "candidate_name": cname,
        "candidate_hash": chash,
        "dataset": dataset,
        "split": split if tiles is None else "custom",
        "n_tiles": len(tile_entries),
        "jk_unit": jk_unit,
        "n_jk_units": len(unit_labels),
        "transformed_ellipticity": transformed,
        "units": "dimensionless",
        "overall": overall,
        "bins": bins,
        "diagnostics": diagnostics,
    }

    # Append to test ledger whenever any dark_rc2 test block is touched.
    if ledger_path is not None:
        test_blocks_set = set(TEST_BLOCKS)
        touched_test = [
            t
            for ds, t, blk, _ in tile_entries
            if ds == "dark_rc2" and blk in test_blocks_set
        ]
        if touched_test:
            _append_test_ledger(
                Path(ledger_path),
                caller=caller or _default_caller(),
                result=result,
                n_test_tiles=len(touched_test),
            )

    return result


def _append_test_ledger(
    ledger_path: Path,
    *,
    caller: str,
    result: dict[str, Any],
    n_test_tiles: int,
) -> None:
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    ov = result["overall"]
    entry = {
        "timestamp_utc": dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "caller": caller,
        "candidate_name": result["candidate_name"],
        "candidate_hash": result["candidate_hash"],
        "dataset": result["dataset"],
        "split": result["split"],
        "n_tiles": result["n_tiles"],
        "n_test_tiles": n_test_tiles,
        "jk_unit": result["jk_unit"],
        "m": ov["m"],
        "m_err": ov["m_err"],
        "c1": ov["c1"],
        "c2": ov["c2"],
        "R_total": ov["R_total"],
        "n_gal": ov["n_gal"],
        "n_eff": ov["n_eff"],
        "shear_info": ov["shear_info"],
    }
    with ledger_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry) + "\n")


def _paired_section(sec_a: dict[str, Any], sec_b: dict[str, Any]) -> dict[str, Any]:
    labels_a = sec_a.get("_jk_labels")
    labels_b = sec_b.get("_jk_labels")
    if labels_a != labels_b:
        raise ValueError(
            f"Cannot compute paired difference: jackknife units differ ({labels_a} vs {labels_b})"
        )
    k = len(labels_a or [])
    out: dict[str, Any] = {}
    for mk in _METRIC_KEYS:
        diff = float(sec_a[mk] - sec_b[mk])
        err = float("nan")
        if k >= 2:
            arr_a = np.asarray(sec_a["_jk_deleted"][mk], dtype=np.float64)
            arr_b = np.asarray(sec_b["_jk_deleted"][mk], dtype=np.float64)
            d_arr = arr_a - arr_b
            if np.all(np.isfinite(d_arr)):
                err = float(
                    np.sqrt((k - 1.0) / k * np.sum((d_arr - d_arr.mean()) ** 2))
                )
        out[f"delta_{mk}"] = diff
        out[f"delta_{mk}_err"] = err

    # Paired shear information gain ratio: I_a / I_b.
    ratio = float(sec_a["shear_info"] / max(sec_b["shear_info"], 1e-30))
    ratio_err = float("nan")
    if k >= 2:
        ia = np.asarray(sec_a["_jk_deleted"]["shear_info"], dtype=np.float64)
        ib = np.asarray(sec_b["_jk_deleted"]["shear_info"], dtype=np.float64)
        r_arr = ia / np.maximum(ib, 1e-30)
        if np.all(np.isfinite(r_arr)):
            ratio_err = float(
                np.sqrt((k - 1.0) / k * np.sum((r_arr - r_arr.mean()) ** 2))
            )
    out["info_gain_ratio"] = ratio
    out["info_gain_ratio_err"] = ratio_err
    return out


def compare_candidates(res_a: dict[str, Any], res_b: dict[str, Any]) -> dict[str, Any]:
    """Compute paired jackknife differences ``res_a - res_b`` on identical units."""
    out: dict[str, Any] = {
        "a": res_a["candidate_name"],
        "b": res_b["candidate_name"],
        "dataset": res_a["dataset"],
        "split": res_a["split"],
        "jk_unit": res_a["jk_unit"],
        "overall": _paired_section(res_a["overall"], res_b["overall"]),
        "bins": {
            bname: _paired_section(res_a["bins"][bname], res_b["bins"][bname])
            for bname in Z_BIN_NAMES
        },
        "diagnostics": {
            "isolated": _paired_section(
                res_a["diagnostics"]["isolated"], res_b["diagnostics"]["isolated"]
            ),
            "blended": _paired_section(
                res_a["diagnostics"]["blended"], res_b["diagnostics"]["blended"]
            ),
        },
    }
    for key in ("seeing_lt_075", "seeing_ge_075"):
        if (
            res_a["diagnostics"][key] is not None
            and res_b["diagnostics"][key] is not None
        ):
            out["diagnostics"][key] = _paired_section(
                res_a["diagnostics"][key], res_b["diagnostics"][key]
            )
    return out


def strip_jk(obj: Any) -> Any:
    """Recursively remove internal ``_jk_*`` arrays for compact JSON serialization."""
    if isinstance(obj, dict):
        return {
            k: strip_jk(v)
            for k, v in obj.items()
            if not (isinstance(k, str) and k.startswith("_jk_"))
        }
    if isinstance(obj, list):
        return [strip_jk(v) for v in obj]
    return obj


def is_test_tile(tile: str) -> bool:
    """Return True if ``tile`` belongs to dark-rc2 test blocks."""
    split_data = load_split()
    return split_data["tile_to_block"].get(tile) in TEST_BLOCKS
