"""Functions that download the exposure metadata `narcissus.survey.surveys.site_metadata` reads.

CADC serves the primary headers of CFHT exposures, the table of a programme's exposures (TAP), and the
headers of a MegaCam exposure's chips. The Maunakea Weather Center serves the seeing its monitors measured.
Each function writes one file. Run them where the network is reachable, such as a login node.
"""

from __future__ import annotations

from collections.abc import Sequence
import csv
import datetime as dt
from pathlib import Path
import ssl
import time
import urllib.parse
import urllib.request

import numpy as np

CADC_PRIMARY_HEADER_KEYS: tuple[str, ...] = (
    "EXPNUM",
    "MJD-OBS",
    "EXPTIME",
    "AIRMASS",
    "TELALT",
    "DOMEAZ",
    "ROTANGLE",
    "TELFOCUS",
    "CALFOCUS",
    "DEFOCUS",
    "WINDSCR",
    "DOMELOUV",
    "VENTMODE",
    "DOMESHUT",
    "TESPMIRE",
    "TESPMIRW",
    "TESPMIRS",
    "TEAPMCLW",
    "TEAMIRCO",
    "TEATRNGE",
    "TEATRNGW",
    "TESTSPHE",
    "TESTTRSH",
    "TESTTRNM",
    "TESTTREM",
    "TESTTRWM",
    "TESTTRSL",
    "TESTTRSE",
    "TEALOWWS",
    "TEATOPWS",
    "TEA2INCH",
    "TEA6FOOT",
    "TEAWTHRT",
    "TEMPERAT",
    "WINDSPED",
    "WINDDIR",
    "RELHUMID",
    "PRESSURE",
    "ISUSTDVX",
    "ISUSTDVY",
    "TCSSEHA",
    "TCSSEDEC",
    "TCSGEHA",
    "TCSGEDEC",
    "DETTEM",
    "DDSEEMED",
    "WDSEEMED",
    "WMSEEMED",
    "SPOZPMED",
)

CFIS_PROGRAMMES = (
    "(o.proposal_project = 'CFIS' OR o.proposal_title LIKE '%CFIS%' "
    "OR o.proposal_title LIKE '%UNIONS%')"
)
"""ADQL condition selecting the CFIS/UNIONS programmes: project `CFIS` (2017-2022) and any
programme whose title names CFIS or UNIONS (the later `P33`/`P34` runs, including UNIONS+)."""
_CADC_RAVEN_TEMPLATE = (
    "https://ws.cadc-ccda.hia-iha.nrc-cnrc.gc.ca/raven/files/cadc:CFHT/{exp_id}o.fits.fz"
)
_CADC_TAP_URL = "https://ws.cadc-ccda.hia-iha.nrc-cnrc.gc.ca/argus/sync"
_CADC_PUBLIC_HEADERS_TEMPLATE = (
    "https://www.cadc-ccda.hia-iha.nrc-cnrc.gc.ca/data/pub/CFHT/{exp_id}p.fits.fz?fhead=true"
)
_MKWC_URL_TEMPLATE = "http://mkwc.ifa.hawaii.edu/current/seeing/{inst}/{day:%Y%m%d}.{inst}.dat"
_MJD_EPOCH = dt.datetime(1858, 11, 17)
_HST_OFFSET_DAYS = 10.0 / 24.0


def parse_fits_primary_header(
    raw_header: str,
    *,
    keys: Sequence[str] = CADC_PRIMARY_HEADER_KEYS,
) -> dict[str, str]:
    """Parse selected keyword values from an ASCII 80-byte-card FITS primary header.

    Parameters
    ----------
    raw_header : str
        Raw ASCII bytes decoded from the start of a FITS file (typically the first
        34,560 bytes fetched via an HTTP Range request).
    keys : Sequence[str], optional
        Header keywords to extract. Defaults to `CADC_PRIMARY_HEADER_KEYS`.

    Returns
    -------
    dict[str, str]
        Mapping of found keyword names to stripped string values.
    """
    wanted = set(keys)
    record: dict[str, str] = {}
    for offset in range(0, len(raw_header), 80):
        card = raw_header[offset : offset + 80]
        if card.startswith("END") and card[3:].strip() == "":
            break
        key = card[:8].strip()
        if key in wanted and card[8:10] == "= ":
            value = card[10:].split("/", 1)[0].strip().strip("'").strip()
            record[key] = value
    return record


def fetch_cadc_headers(
    exp_ids: Sequence[str | int],
    output_csv: str | Path,
    *,
    cert_path: str | Path,
    keys: Sequence[str] = CADC_PRIMARY_HEADER_KEYS,
    url_template: str = _CADC_RAVEN_TEMPLATE,
    range_bytes: int = 34560,
    retries: int = 3,
    sleep_s: float = 0.3,
    timeout_s: float = 60.0,
    max_consecutive_failures: int = 20,
) -> Path:
    """Fetch FITS primary-header keywords from CADC via resumable HTTP Range requests.

    Only the first `range_bytes` bytes of each exposure file are downloaded. Existing
    exposure IDs already present in `output_csv` are skipped so interrupted runs resume
    cleanly.

    Parameters
    ----------
    exp_ids : Sequence[str | int]
        Exposure identifiers (e.g. CFHT `EXPNUM` values).
    output_csv : str or Path
        Destination CSV file path.
    cert_path : str or Path
        Path to a valid CADC X.509 client proxy certificate (e.g. `~/.ssl/cadcproxy.pem`).
    keys : Sequence[str], optional
        FITS header keywords to extract.
    url_template : str, optional
        URL format string accepting `{exp_id}`.
    range_bytes : int, optional
        Number of leading bytes to request per file.
    retries : int, optional
        Number of attempts per exposure before recording an error status.
    sleep_s : float, optional
        Delay in seconds between requests for rate limiting.
    timeout_s : float, optional
        Per-request socket timeout in seconds.
    max_consecutive_failures : int, optional
        Abort early if this many consecutive exposures fail.

    Returns
    -------
    Path
        Path to the written CSV file.
    """
    out_path = Path(output_csv)
    cert = Path(cert_path).expanduser()
    if not cert.is_file():
        raise FileNotFoundError(f"CADC client certificate not found: {cert}")

    done: set[str] = set()
    if out_path.exists():
        with out_path.open("r", newline="") as fh:
            done = {row["id"] for row in csv.DictReader(fh) if "id" in row}

    ctx = ssl.create_default_context()
    ctx.load_cert_chain(str(cert))
    opener = urllib.request.build_opener(urllib.request.HTTPSHandler(context=ctx))

    key_list = list(keys)
    todo = [str(eid) for eid in exp_ids if str(eid) not in done]
    write_header = not out_path.exists() or not done
    out_path.parent.mkdir(parents=True, exist_ok=True)

    consecutive_failures = 0
    with out_path.open("a", newline="") as fh:
        writer = csv.writer(fh)
        if write_header:
            writer.writerow(["id", "status", *key_list])
        for i, eid in enumerate(todo):
            url = url_template.format(exp_id=eid)
            raw: str | None = None
            status = "ok"
            for attempt in range(retries):
                try:
                    req = urllib.request.Request(
                        url, headers={"Range": f"bytes=0-{range_bytes - 1}"}
                    )
                    raw = opener.open(req, timeout=timeout_s).read().decode("ascii", "replace")
                    break
                except Exception as exc:
                    raw = None
                    code = getattr(exc, "code", "")
                    status = f"err:{type(exc).__name__}:{code}"
                    time.sleep(5.0 * (attempt + 1))

            rec: dict[str, str] = {}
            if raw is not None:
                rec = parse_fits_primary_header(raw, keys=key_list)
                if "EXPNUM" in key_list and "EXPNUM" not in rec:
                    status = "noheader"

            consecutive_failures = consecutive_failures + 1 if status != "ok" else 0
            writer.writerow([eid, status, *(rec.get(k, "") for k in key_list)])
            if i % 50 == 0:
                fh.flush()
            if consecutive_failures >= max_consecutive_failures:
                break
            if sleep_s > 0:
                time.sleep(sleep_s)

    return out_path


def fetch_cadc_tap_metadata(
    exp_ids: Sequence[str | int],
    output_csv: str | Path,
    *,
    collection: str = "CFHT",
    product_like: str = "%p",
    batch_size: int = 400,
    sleep_s: float = 1.0,
    timeout_s: float = 300.0,
    tap_url: str = _CADC_TAP_URL,
) -> Path:
    """Fetch per-exposure metadata from CADC's public CAOM2 TAP service.

    Parameters
    ----------
    exp_ids : Sequence[str | int]
        Observation IDs to query in batches.
    output_csv : str or Path
        Destination CSV file path.
    collection : str, optional
        CAOM2 collection name (default `"CFHT"`).
    product_like : str, optional
        SQL `LIKE` pattern for `p.productID` (default `"%p"` for Elixir-processed exposures).
    batch_size : int, optional
        Number of observation IDs per ADQL query.
    sleep_s : float, optional
        Delay in seconds between batches.
    timeout_s : float, optional
        HTTP request timeout in seconds.
    tap_url : str, optional
        Synchronous TAP endpoint URL.

    Returns
    -------
    Path
        Path to the written CSV file.
    """
    out_path = Path(output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    id_strs = [str(eid) for eid in exp_ids]

    first = True
    with out_path.open("w", newline="") as fh:
        for start in range(0, len(id_strs), batch_size):
            batch = id_strs[start : start + batch_size]
            ids_sql = ",".join(f"'{eid}'" for eid in batch)
            query = (
                "SELECT o.observationID, p.time_bounds_lower, p.time_exposure, "
                "o.environment_elevation, o.environment_ambientTemp, "
                "o.environment_humidity, p.energy_bandpassName, "
                "o.targetPosition_coordinates_cval1, o.targetPosition_coordinates_cval2, "
                "o.proposal_id "
                "FROM caom2.Observation o JOIN caom2.Plane p ON o.obsID=p.obsID "
                f"WHERE o.collection='{collection}' AND p.productID LIKE '{product_like}' "
                f"AND o.observationID IN ({ids_sql})"
            )
            payload = urllib.parse.urlencode(
                {"LANG": "ADQL", "FORMAT": "csv", "QUERY": query}
            ).encode("utf-8")
            text = urllib.request.urlopen(tap_url, payload, timeout=timeout_s).read().decode(
                "utf-8"
            )
            lines = text.splitlines()
            if not lines:
                continue
            fh.write("\n".join(lines if first else lines[1:]) + "\n")
            first = False
            if sleep_s > 0:
                time.sleep(sleep_s)

    return out_path


def fetch_cadc_exposure_ids(
    output_csv: str | Path,
    *,
    bandpass: str,
    programmes: str = CFIS_PROGRAMMES,
    collection: str = "CFHT",
    product_like: str = "%p",
    timeout_s: float = 900.0,
    tap_url: str = _CADC_TAP_URL,
) -> Path:
    """List every exposure of a set of programmes in one filter, from CADC's CAOM2 TAP service.

    One synchronous ADQL query; feed the IDs to `fetch_cadc_tap_metadata`.

    Parameters
    ----------
    output_csv : str or Path
        Destination CSV file path (columns `observationID`, `proposal_id`).
    bandpass : str
        CAOM2 `energy_bandpassName`, e.g. `"r.MP9602"` or `"u.MP9302"` for CFIS.
    programmes : str, optional
        ADQL condition on `caom2.Observation o` selecting the programmes; default `CFIS_PROGRAMMES`.
    collection : str, optional
        CAOM2 collection name.
    product_like : str, optional
        SQL `LIKE` pattern for `p.productID` (default `"%p"`, Elixir-processed exposures).
    timeout_s : float, optional
        HTTP request timeout in seconds.
    tap_url : str, optional
        Synchronous TAP endpoint URL.

    Returns
    -------
    Path
        Path to the written CSV file.
    """
    query = (
        "SELECT o.observationID, o.proposal_id "
        "FROM caom2.Observation o JOIN caom2.Plane p ON o.obsID=p.obsID "
        f"WHERE o.collection='{collection}' AND p.productID LIKE '{product_like}' "
        f"AND p.energy_bandpassName='{bandpass}' AND {programmes}"
    )
    payload = urllib.parse.urlencode({"LANG": "ADQL", "FORMAT": "csv", "QUERY": query}).encode("utf-8")
    out_path = Path(output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(urllib.request.urlopen(tap_url, payload, timeout=timeout_s).read())
    return out_path


def fetch_megacam_ccd_headers(
    exp_id: str | int,
    output_path: str | Path,
    *,
    url_template: str = _CADC_PUBLIC_HEADERS_TEMPLATE,
    timeout_s: float = 120.0,
) -> Path:
    """Download all 41 FITS headers (primary and per CCD) of one Elixir-processed MegaCam exposure.

    Uses CADC's public header service (`?fhead=true`, about 1.6 MB, no certificate); the
    text has one 80-character card per line and each header ends with `END`.
    """
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    url = url_template.format(exp_id=exp_id)
    out_path.write_bytes(urllib.request.urlopen(url, timeout=timeout_s).read())
    return out_path


def ut_nights_from_mjd(mjd: np.ndarray | Sequence[float]) -> list[dt.date]:
    """Map UTC MJD timestamps to sorted Maunakea UT morning night dates.

    MKAM seeing files are named by the UT date of local morning (`HST = UT - 10 h`),
    so shifting by `-10 h + 12 h` maps every timestamp in a Hawaiian night to a single
    calendar date.
    """
    arr = np.asarray(mjd, dtype=np.float64)
    valid = arr[np.isfinite(arr)]
    nights = {
        (_MJD_EPOCH + dt.timedelta(days=float(m) - _HST_OFFSET_DAYS + 0.5)).date()
        for m in valid
    }
    return sorted(nights)


def _hst_ymdhms_to_mjd_utc(
    year: int, month: int, day: int, hour: int, minute: int, second: int
) -> float:
    """Convert an HST `(Y, M, D, h, m, s)` timestamp to UTC MJD."""
    delta = dt.datetime(year, month, day, hour, minute, second) - _MJD_EPOCH
    return delta.total_seconds() / 86400.0 + _HST_OFFSET_DAYS


def fetch_maunakea_seeing(
    mjd: np.ndarray | Sequence[float],
    output_npz: str | Path,
    *,
    sleep_s: float = 0.5,
    timeout_s: float = 60.0,
    url_template: str = _MKWC_URL_TEMPLATE,
) -> Path:
    """Download Maunakea MKAM DIMM and MASS zenith seeing (500 nm) for observing nights.

    Parameters
    ----------
    mjd : array_like
        Exposure UTC MJD timestamps defining the nights to fetch.
    output_npz : str or Path
        Destination `.npz` path containing `nights`, `t_dimm`, `s_dimm`, `t_mass`, `s_mass`.
    sleep_s : float, optional
        Delay in seconds between requests.
    timeout_s : float, optional
        HTTP timeout in seconds.
    url_template : str, optional
        URL format string accepting `{inst}` (`"dimm"` or `"mass"`) and `{day}`.

    Returns
    -------
    Path
        Path to the saved `.npz` file.
    """
    out_path = Path(output_npz)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    nights = ut_nights_from_mjd(mjd)
    series: dict[str, list[float]] = {k: [] for k in ("t_dimm", "s_dimm", "t_mass", "s_mass")}

    for day in nights:
        for inst in ("dimm", "mass"):
            url = url_template.format(inst=inst, day=day)
            try:
                text = urllib.request.urlopen(url, timeout=timeout_s).read().decode("utf-8")
            except Exception:
                continue
            for line in text.splitlines():
                parts = line.split()
                if len(parts) < 7:
                    continue
                try:
                    t_mjd = _hst_ymdhms_to_mjd_utc(*(int(p) for p in parts[:6]))
                    seeing = float(parts[6])
                except ValueError:
                    continue
                series[f"t_{inst}"].append(t_mjd)
                series[f"s_{inst}"].append(seeing)
            if sleep_s > 0:
                time.sleep(sleep_s)

    np.savez(
        out_path,
        nights=np.array([str(d) for d in nights]),
        **{k: np.asarray(v, dtype=np.float64) for k, v in series.items()},
    )
    return out_path
