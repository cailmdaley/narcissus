"""Prepare compact train shards and emulator datasets for GPU training of Rungs 3, 4, and 5."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from .direct_weights import build_train_block_shards
from .emulator_weights import build_emulator_dataset


def main() -> None:
    out_dir = Path("/mnt/cail/scratch/track-a-weights")
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    print("[prep] Building 10 train block shards (200 tiles x 4 arms)...", flush=True)
    build_train_block_shards(out_dir / "train_blocks")
    print(f"[prep] Shards done in {time.time() - t0:.1f}s", flush=True)

    for split, max_rows in (("train", 1_200_000), ("val", 200_000), ("test", 200_000)):
        out_p = out_dir / f"emu_{split}.npz"
        if out_p.exists():
            print(f"[prep] {out_p.name} already exists, skipping.", flush=True)
            continue
        t1 = time.time()
        ds = build_emulator_dataset(split, max_rows=max_rows, seed=42)
        np.savez(out_p, **ds)
        print(
            f"[prep] Wrote {out_p.name}: N={len(ds['detected']):,} "
            f"(det={ds['detected'].mean():.3f}, sel={ds['sel_mcal'].mean():.3f}) "
            f"in {time.time() - t1:.1f}s",
            flush=True,
        )


if __name__ == "__main__":
    main()
