"""Stage public DES Y6 Balrog, survey-property and MagLim inputs for the transfer-function emulator.

Column subsets are streamed from the NCSA OSN mirror with HTTP byte-range reads
(the HDF5 datasets are contiguous and uncompressed) and written as ``.npy``
memory maps under ``$SCRATCH/narcissus-campaign/transfer/staged/``. Run on a
login node, one subcommand at a time:

  injections   every Balrog injection (truth, extinction, tier, detection label)
  measured     metadetect ``noshear`` measurements of the detected injections
  arms         metadetect ``1p/1m/2p/2m`` shapes and i-band fluxes of the detected injections
  maglim       Balrog injections selected into the MagLim++ lens sample
  magnified    paired +2% magnification run (injections, detection label, MagLim++ selection)
  maps         survey-property maps (depth, seeing, sky noise, airmass, extinction, stars)
  lens         real MagLim++ lens catalogue and the joint LSS-shear mask
  gold         Y6 Gold positions and i-band magnitudes (real-sky neighbours)
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import time
import urllib.request

import fsspec
import h5py
import numpy as np

OSN = "https://ncsa1.osn.mghpcc.org/phy240006-bucket01/despublic/y6a2_files"
BALROG = f"{OSN}/y6_balrog/Data_catalogs"
OUT = Path(os.environ.get("SCRATCH", "/scratch/cdaley")) / "narcissus-campaign" / "transfer" / "staged"
BANDS = "griz"
TIERS = [b"Y3_weight", b"LSS_weight", b"LSS_weight_highQz", b"WL_weight", b"WL_weight_highQz"]
CHUNK = 4_000_000


def _open(url):
    fs = fsspec.filesystem("http", block_size=32 * 1024 * 1024)
    return fs.open(url, "rb")


def _memmaps(out_dir: Path, n: int, spec: dict[str, tuple]) -> dict[str, np.ndarray]:
    out_dir.mkdir(parents=True, exist_ok=True)
    return {
        k: np.lib.format.open_memmap(out_dir / f"{k}.npy", mode="w+", dtype=dt, shape=(n, *shape))
        for k, (dt, shape) in spec.items()
    }


def _stream(url: str, out_dir: Path, spec: dict[str, tuple], read, group: str | None = None, length: str = "ra") -> None:
    t0 = time.time()
    with _open(url) as f, h5py.File(f, "r") as h5:
        g = h5[group] if group else h5
        n = g[length].shape[0]
        mm = _memmaps(out_dir, n, spec)
        for s in range(0, n, CHUNK):
            e = min(s + CHUNK, n)
            for k, v in read(g, s, e).items():
                mm[k][s:e] = v
            print(f"  {out_dir.name}: {e:,}/{n:,} ({time.time() - t0:.0f} s)", flush=True)
        for v in mm.values():
            v.flush()


def stage_injections(prefix: str = "fiducial") -> None:
    spec = {
        "ra": (np.float64, ()), "dec": (np.float64, ()), "id": (np.int32, ()),
        "detected": (np.bool_, ()), "bad_zp": (np.bool_, ()), "tier": (np.int8, ()),
        "flux": (np.float32, (4,)), "ext": (np.float32, (4,)), "T": (np.float32, ()),
        "g": (np.float32, (2,)), "fracdev": (np.float32, ()), "rotation": (np.float32, ()),
    }

    def read(g, s, e):
        flux_red = g["bdf_flux"][s:e]
        flux = g["bdf_flux_deredden"][s:e]
        with np.errstate(divide="ignore", invalid="ignore"):
            ext = -2.5 * np.log10(flux_red / flux)
        ws = g["weight_scheme"][s:e]
        tier = np.full(e - s, -1, np.int8)
        for i, name in enumerate(TIERS):
            tier[ws == name] = i
        return {
            "ra": g["ra"][s:e], "dec": g["dec"][s:e], "id": g["id"][s:e],
            "detected": g["detected_0.5arcsec_match_radius"][s:e], "bad_zp": g["flags_bad_zp"][s:e],
            "tier": tier, "flux": flux, "ext": np.nan_to_num(ext, nan=0.0),
            "T": g["bdf_T"][s:e], "g": g["bdf_g"][s:e], "fracdev": g["bdf_fracdev"][s:e],
            "rotation": g["rotation"][s:e],
        }

    _stream(f"{BALROG}/{prefix}_injected_noshear.hdf5", OUT / f"{prefix}_injections", spec, read)


def stage_measured(prefix: str = "fiducial") -> None:
    spec = {
        "ra": (np.float64, ()), "dec": (np.float64, ()), "meas_ra": (np.float64, ()), "meas_dec": (np.float64, ()),
        "flux": (np.float32, (4,)), "flux_err": (np.float32, (4,)), "s2n": (np.float32, ()),
        "T_ratio": (np.float32, ()), "T": (np.float32, ()), "T_err": (np.float32, ()), "psf_T": (np.float32, ()),
        "g": (np.float32, (2,)), "g_cov": (np.float32, (3,)), "psf_g": (np.float32, (2,)),
        "mfrac": (np.float32, ()), "bmask": (np.int32, ()), "blend": (np.int8, ()),
    }

    def read(g, s, e):
        return {
            "ra": g["ra"][s:e], "dec": g["dec"][s:e], "meas_ra": g["meas_ra"][s:e], "meas_dec": g["meas_dec"][s:e],
            "flux": np.stack([g[f"meas_pgauss_band_flux_{b}"][s:e] for b in BANDS], -1),
            "flux_err": np.stack([g[f"meas_pgauss_band_flux_err_{b}"][s:e] for b in BANDS], -1),
            "s2n": g["meas_gauss_s2n"][s:e], "T_ratio": g["meas_gauss_T_ratio"][s:e],
            "T": g["meas_gauss_T"][s:e], "T_err": g["meas_gauss_T_err"][s:e], "psf_T": g["meas_gauss_psf_T"][s:e],
            "g": np.stack([g["meas_gauss_g_1"][s:e], g["meas_gauss_g_2"][s:e]], -1),
            "g_cov": np.stack([g[f"meas_gauss_g_cov_{c}"][s:e] for c in ("1_1", "1_2", "2_2")], -1),
            "psf_g": np.stack([g["meas_psfrec_g_1"][s:e], g["meas_psfrec_g_2"][s:e]], -1),
            "mfrac": g["meas_mfrac"][s:e], "bmask": g["meas_bmask"][s:e], "blend": g["meas_BALROG_FLAG_BLEND"][s:e],
        }

    _stream(f"{BALROG}/{prefix}_matched_measured_noshear.hdf5", OUT / f"{prefix}_measured", spec, read)


def stage_arms(prefix: str = "fiducial") -> None:
    spec = {
        "ra": (np.float64, ()), "dec": (np.float64, ()), "g": (np.float32, (2,)),
        "s2n": (np.float32, ()), "T_ratio": (np.float32, ()), "flux_i": (np.float32, ()),
    }

    def read(g, s, e):
        return {
            "ra": g["ra"][s:e], "dec": g["dec"][s:e],
            "g": np.stack([g["meas_gauss_g_1"][s:e], g["meas_gauss_g_2"][s:e]], -1),
            "s2n": g["meas_gauss_s2n"][s:e], "T_ratio": g["meas_gauss_T_ratio"][s:e],
            "flux_i": g["meas_pgauss_band_flux_i"][s:e],
        }

    for arm in ("1p", "1m", "2p", "2m"):
        _stream(f"{BALROG}/{prefix}_matched_measured_{arm}.hdf5", OUT / f"{prefix}_arm_{arm}", spec, read)


def stage_maglim(prefix: str = "fiducial") -> None:
    spec = {
        "ra": (np.float64, ()), "dec": (np.float64, ()), "tomo_bin": (np.int8, ()), "dnf_z": (np.float32, ()),
        "mag": (np.float32, (4,)), "injection_weight": (np.float32, ()),
    }

    def read(g, s, e):
        return {
            "ra": g["ra"][s:e], "dec": g["dec"][s:e], "tomo_bin": g["tomo_bin"][s:e], "dnf_z": g["DNF_Z"][s:e],
            "mag": np.stack([g[f"meas_bdf_mag_deredden_{b.upper()}"][s:e] for b in BANDS], -1),
            "injection_weight": g["injection_weight"][s:e],
        }

    _stream(f"{BALROG}/{prefix}_matched_measured_maglim.hdf5", OUT / f"{prefix}_maglim", spec, read)


def stage_magnified() -> None:
    stage_injections("magnification")
    stage_maglim("magnification")


SP_MAPS = (
    [f"y6_{q}_decasu_WMEAN_{b}" for q in ("MAGLIM", "FWHM", "SKYSIGMA", "AIRMASS") for b in BANDS]
    + ["EBV_CSFD", "GAIA_DR3_STELLAR_DENS_20"]
)


def stage_maps(nside: int = 1024) -> None:
    out = OUT / "sp_maps"
    out.mkdir(parents=True, exist_ok=True)
    for name in SP_MAPS:
        fn = f"{name}_{nside}_RING.fits.gz"
        dest = out / fn
        if not dest.exists():
            urllib.request.urlretrieve(f"{OSN}/y6_sp_maps/main_sp_maps/{fn}", dest)
        print(f"  {fn}: {dest.stat().st_size / 1e6:.1f} MB", flush=True)


def stage_lens() -> None:
    out = OUT / "maglim_data"
    out.mkdir(parents=True, exist_ok=True)
    with _open(f"{OSN}/y6_psf/final_version/maglim_2024-11-07.hdf5") as f, h5py.File(f, "r") as h5:
        cols = {"ra": "RA", "dec": "DEC", "weight": "weight", "z_mean": "Z_MEAN", "mag_i": "BDF_MAG_I_CORRECTED"}
        data = {k: [] for k in cols}
        data["tomo_bin"] = []
        for b in range(6):
            grp = h5[f"tomo_bin_{b}"]
            for k, c in cols.items():
                data[k].append(grp[c][:])
            data["tomo_bin"].append(np.full(grp["RA"].shape[0], b, np.int8))
            print(f"  maglim tomo_bin_{b}: {grp['RA'].shape[0]:,}", flush=True)
        np.savez(out / "maglim.npz", **{k: np.concatenate(v) for k, v in data.items()})
    mask = "maglim_joint_lss-shear_mask_nside16384_NEST_v4.1.hsp.gz"
    if not (out / mask).exists():
        urllib.request.urlretrieve(f"{OSN}/y6_joint_mask/{mask}", out / mask)


def stage_gold() -> None:
    spec = {"ra": (np.float64, ()), "dec": (np.float64, ()), "mag_i": (np.float32, ()), "ext": (np.int8, ())}

    def read(g, s, e):
        return {"ra": g["RA"][s:e], "dec": g["DEC"][s:e], "mag_i": g["BDF_MAG_I_CORRECTED"][s:e],
                "ext": g["EXT_MASH"][s:e]}

    _stream(f"{OSN}/y6_psf/final_version/gold_2024-11-07.hdf5", OUT / "gold", spec, read, group="gold", length="RA")


if __name__ == "__main__":
    steps = {
        "injections": stage_injections, "measured": stage_measured, "arms": stage_arms, "maglim": stage_maglim,
        "magnified": stage_magnified, "maps": stage_maps, "lens": stage_lens, "gold": stage_gold,
    }
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=steps)
    steps[p.parse_args().step]()
