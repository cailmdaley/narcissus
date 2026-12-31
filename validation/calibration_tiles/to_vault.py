"""Send each measured pair of calibration tiles to the CADC vault, for Candide to fetch: everything but the images.

    to_vault.py SET DEST [--runs r-and-z r-alone] [--watch 600] [--parallel 8]      (on a Trillium login node or the data mover tri-dm4, which reach the internet)

A pair goes once every one of RUNS (in SET/runs) has finished it (all of its COMPLETE.json; a pair without Subaru z has no
r-and-z): one tar, DEST/<pair>.tar under vos:cfis, with SET/truth/<pair>.npz, SET/gaia/<pair>, SET/blocks/<pair>.json,
SET/images/<pair>/truepsf, and each run's out/<pair>_* without its logs. SET/pairs.csv, SET/commits.txt and each run's
config.yaml and run.json go along as DEST/set.tar each time. SET/vault.json records what went, with sizes and MD5 sums.
On Candide: uvx --from vos vcp 'vos:cfis/DEST/*.tar' DIR, then untar each in DIR."""
import argparse
import csv
import hashlib
import json
import os
import signal
import subprocess
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

SHEARS = ("1p2z", "1m2z", "1z2p", "1z2m")


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def finished(s, runs, row):
    tile = row["tiles"].split()[0]
    runs = [s / "runs" / r for r in runs]
    runs = [r for r in runs if "z" in row["bands"].split() or "r-and-z" not in r.name]
    return all((r / "out" / f"{row['pair']}_{tile}_{shear}" / "COMPLETE.json").exists() for r in runs for shear in SHEARS)


def send(path, dest):
    # A vault transfer runs at about 20 MB/s or at 0.1-0.6 MB/s for its whole length, and a new one is usually fast:
    # give each try the time it needs at 4 MB/s, then start it again.
    for _ in range(20):
        proc = subprocess.Popen(["uvx", "--from", "vos", "vcp", str(path), f"vos:cfis/{dest}/{path.name}"], start_new_session=True)
        try:
            if proc.wait(timeout=120 + path.stat().st_size / 4e6) == 0:
                break
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
            print(f"{path.name}: slow, sending again", flush=True)
    else:
        raise RuntimeError(f"{path.name}: no fast transfer in 20 tries")
    for _ in range(60):  # the vault reports the size some minutes after the copy
        out = subprocess.run(["uvx", "--from", "vos", "vls", "-l", f"vos:cfis/{dest}/{path.name}"], check=True, capture_output=True, text=True).stdout
        if str(path.stat().st_size) in out:
            return
        time.sleep(10)
    raise RuntimeError(f"{path.name}: size on the vault differs: {out}")


def send_pair(s, runs, dest, row, tmp):
    p = row["pair"]
    tar = tmp / f"{p}.tar"
    with tarfile.open(tar, "w") as t:
        for name in (f"truth/{p}.npz", f"gaia/{p}", f"blocks/{p}.json", f"images/{p}/truepsf"):
            t.add(s / name, arcname=name)
        for out in sorted(o for r in runs for o in s.glob(f"runs/{r}/out/{p}_*")):
            t.add(out, arcname=str(out.relative_to(s)), filter=lambda m: None if "/logs" in m.name else m)
    send(tar, dest)
    done = dict(size=tar.stat().st_size, md5=md5(tar), at=time.strftime("%Y-%m-%dT%H:%M:%S"))
    tar.unlink()
    return p, done


def one_pass(s, runs, dest, sent, parallel):
    tmp = s / "vault-tmp"
    tmp.mkdir(exist_ok=True)
    rows = [r for r in csv.DictReader(open(s / "pairs.csv")) if r["pair"] not in sent and finished(s, runs, r)]
    with ThreadPoolExecutor(parallel) as pool:  # some vault transfers run at 0.5 MB/s and others at 20, so send several at once
        for future in as_completed([pool.submit(send_pair, s, runs, dest, row, tmp) for row in rows]):
            p, done = future.result()
            sent[p] = done
            (s / "vault.json").write_text(json.dumps(sent, indent=1))
            print(f"{p}: sent, {done['size'] / 1e9:.2f} GB", flush=True)
    if rows:
        tar = tmp / "set.tar"
        with tarfile.open(tar, "w") as t:
            for name in ["pairs.csv", "commits.txt", *[f"runs/{r}/{f}" for r in runs for f in ("run.json", "config.yaml")]]:
                t.add(s / name, arcname=name)
        send(tar, dest)
        tar.unlink()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("set", type=Path), p.add_argument("dest")
    p.add_argument("--runs", nargs="+", default=["r-and-z", "r-alone"])
    p.add_argument("--watch", type=int, default=0, help="seconds between passes; 0 for one pass")
    p.add_argument("--parallel", type=int, default=1, help="pairs sent at once")
    a = p.parse_args()
    sent = json.loads((a.set / "vault.json").read_text()) if (a.set / "vault.json").exists() else {}
    subprocess.run(["uvx", "--from", "vos", "vmkdir", "-p", f"vos:cfis/{a.dest}"], check=True)
    while True:
        one_pass(a.set, a.runs, a.dest, sent, a.parallel)
        if not a.watch:
            break
        time.sleep(a.watch)
