"""Compare `PhysicalPsfField` with real MegaCam stars, given each exposure's airmass and seeing.

Takes five UNIONS exposures with CADC headers and Maunakea DIMM and MASS seeing, simulates the PSF of
each at five positions, and compares its size and ellipticity with the exposure's PSF stars in
`stars_flat.npz`. Runs on Nibi, where the data are, and writes
`validation/results/psf_site_metadata.json`:

    python validation/validate_psf_site_metadata.py
"""

from __future__ import annotations

import json
from pathlib import Path

import galsim
import numpy as np

from narcissus.images.psf import (
    AtmosphereConfig,
    OpticsConfig,
    PhysicalPsfConfig,
    PhysicalPsfField,
)
from narcissus.survey.surveys.site_metadata import (
    load_cadc_headers,
    load_maunakea_seeing,
)

STARS_FLAT = Path("/project/6001537/cmurray/psf_leakage_nongauss/out/stars_flat.npz")
META_DIR = Path("/project/6001537/cmurray/shared_narcissus_data/megacam_fp_psf/meta")
OUT_JSON = Path(__file__).resolve().parent / "results" / "psf_site_metadata.json"


def _hsm_moments(img: np.ndarray, pixel_scale: float) -> tuple[float, float, float] | None:
    im = galsim.Image(np.ascontiguousarray(img, dtype=np.float64), scale=float(pixel_scale))
    r = galsim.hsm.FindAdaptiveMom(im, strict=False)
    if r.moments_status != 0:
        return None
    t_arcsec2 = 2.0 * (r.moments_sigma * float(pixel_scale)) ** 2
    return float(r.observed_shape.g1), float(r.observed_shape.g2), float(t_arcsec2)


def main() -> None:
    hdrs = load_cadc_headers(META_DIR / "cadc_headers.csv")
    mk = load_maunakea_seeing(META_DIR / "mkwc.npz")

    z = np.load(STARS_FLAT)
    exp_all = z["exp"].astype(np.int64)
    names = z["names"]
    Tp_all = z["Tp"]
    dT_all = z["dT"]
    p1_all = z["p1"]
    p2_all = z["p2"]
    q1_all = z["q1"]
    q2_all = z["q2"]

    # Map exposure ID -> index in stars_flat.
    name_to_idx: dict[int, int] = {}
    for i, nm in enumerate(names):
        s = str(nm)
        digits = "".join(ch for ch in s if ch.isdigit())
        if digits:
            name_to_idx[int(digits)] = i

    # Vectorized lookup of DIMM and MASS seeing for all CADC exposures.
    hdr_exps = np.asarray(hdrs["exp_id"], dtype=np.int64)
    hdr_mjd = np.asarray(hdrs["MJD-OBS"], dtype=np.float64)
    hdr_am = np.asarray(hdrs["AIRMASS"], dtype=np.float64)
    hdr_et = np.asarray(hdrs["EXPTIME"], dtype=np.float64)
    dimm_all, mass_all = mk.seeing_at(hdr_mjd)

    ra_all = z["ra"]
    dec_all = z["dec"]
    comparisons = []
    valid_idx = np.flatnonzero(
        np.isfinite(dimm_all)
        & np.isfinite(mass_all)
        & np.isfinite(hdr_am)
        & (hdr_am >= 1.0)
        & (dimm_all > 0.35)
        & (dimm_all < 1.2)
        & (mass_all > 0.1)
        & (mass_all < dimm_all)
    )
    for vi in valid_idx:
        if len(comparisons) >= 5:
            break
        exp_id = int(hdr_exps[vi])
        if exp_id not in name_to_idx:
            continue
        airmass = float(hdr_am[vi])
        exptime = float(hdr_et[vi]) if np.isfinite(hdr_et[vi]) else 60.0
        dimm = float(dimm_all[vi])
        mass = float(mass_all[vi])

        eidx = name_to_idx[exp_id]
        sel = (exp_all == eidx) & np.isfinite(Tp_all) & np.isfinite(dT_all) & (np.abs(dT_all) < 0.3)
        if sel.sum() < 200:
            continue
        ra0 = float(np.median(ra_all[sel]))
        dec0 = float(np.median(dec_all[sel]))
        real_T = Tp_all[sel] / (1.0 - dT_all[sel])
        real_e1 = p1_all[sel] + q1_all[sel]
        real_e2 = p2_all[sel] + q2_all[sel]

        cfg = PhysicalPsfConfig(
            ra0_deg=float(ra0),
            dec0_deg=float(dec0),
            atmosphere=AtmosphereConfig(
                airmass=float(airmass),
                dimm_seeing_arcsec=float(dimm),
                mass_seeing_arcsec=float(mass),
                exptime_s=float(min(max(exptime, 10.0), 120.0)),
            ),
            optics=OpticsConfig(night_state=(0.0, 0.0, 0.0)),
            n_photons=100_000,
            stamp_size=33,
            seed=int(exp_id % 10000),
        )
        field = PhysicalPsfField(cfg)
        sim_T, sim_e_abs = [], []
        offsets = [(0.0, 0.0), (0.2, 0.0), (-0.2, 0.0), (0.0, 0.2), (0.0, -0.2)]
        for k, (dra, ddec) in enumerate(offsets):
            st = field.eval(
                float(ra0) + dra,
                float(dec0) + ddec,
                exp_id=int(exp_id),
                ccd_id=k,
                band="cfis_megacam_r",
                color=1.0,
            )
            mom = _hsm_moments(st.image, st.pixel_scale)
            if mom is not None:
                sim_T.append(mom[2])
                sim_e_abs.append(float(np.hypot(mom[0], mom[1])))

        comparisons.append(
            {
                "exp_id": int(exp_id),
                "airmass": float(airmass),
                "dimm_arcsec": float(dimm),
                "mass_arcsec": float(mass),
                "n_real_stars": int(sel.sum()),
                "real_median_T_arcsec2": float(np.median(real_T)),
                "sim_median_T_arcsec2": float(np.median(sim_T)),
                "T_ratio_sim_over_real": float(np.median(sim_T) / np.median(real_T)),
                "real_median_abs_e": float(np.median(np.hypot(real_e1, real_e2))),
                "sim_median_abs_e": float(np.median(sim_e_abs)),
            }
        )

    out = {
        "n_exposures": len(comparisons),
        "median_T_ratio_sim_over_real": float(np.median([c["T_ratio_sim_over_real"] for c in comparisons])),
        "exposures": comparisons,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
