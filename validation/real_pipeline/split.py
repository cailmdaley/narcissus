"""Frozen block split for dark-rc2 (blocks 0-19).

Test blocks:       0, 4, 8, 12, 16  (100 tiles)
Validation blocks: 1, 5, 9, 13, 17  (100 tiles)
Train blocks:      2, 3, 6, 7, 10, 11, 14, 15, 18, 19  (200 tiles)

Balrog is never split for training on the weights track; it is a real-sky cross-check.
"""

from __future__ import annotations

import json
from pathlib import Path

SPLIT_PATH = Path(__file__).with_name("split.json")

TEST_BLOCKS: tuple[int, ...] = (0, 4, 8, 12, 16)
VAL_BLOCKS: tuple[int, ...] = (1, 5, 9, 13, 17)
TRAIN_BLOCKS: tuple[int, ...] = (2, 3, 6, 7, 10, 11, 14, 15, 18, 19)
ALL_BLOCKS: tuple[int, ...] = tuple(range(20))


def block_split(block: int) -> str:
    """Return 'train', 'val', or 'test' for a dark-rc2 block index (0..19)."""
    b = int(block)
    if b in TEST_BLOCKS:
        return "test"
    if b in VAL_BLOCKS:
        return "val"
    if b in TRAIN_BLOCKS:
        return "train"
    raise ValueError(f"Unexpected dark-rc2 block index {block}; expected 0..19")


def write_split(tile_to_block: dict[str, int], path: Path = SPLIT_PATH) -> dict:
    """Write the frozen dark-rc2 split JSON from a mapping of tile -> block."""
    blocks_seen = sorted(set(tile_to_block.values()))
    if tuple(blocks_seen) != ALL_BLOCKS:
        raise ValueError(f"Expected dark-rc2 blocks 0..19, got {blocks_seen}")
    by_split: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    by_block: dict[str, list[str]] = {str(b): [] for b in ALL_BLOCKS}
    for tile in sorted(tile_to_block):
        b = int(tile_to_block[tile])
        by_split[block_split(b)].append(tile)
        by_block[str(b)].append(tile)
    payload = {
        "dataset": "dark_rc2",
        "blocks": {
            "train": list(TRAIN_BLOCKS),
            "val": list(VAL_BLOCKS),
            "test": list(TEST_BLOCKS),
        },
        "tiles": by_split,
        "tile_to_block": {t: int(tile_to_block[t]) for t in sorted(tile_to_block)},
        "block_to_tiles": by_block,
        "balrog_policy": (
            "Balrog tiles (b0_balrog=block 0, b3_balrog/b3_balrog_rc2psf=block 3) "
            "are real-sky cross-check only and are never trained on for the weights track."
        ),
    }
    path.write_text(json.dumps(payload, indent=2) + "\n")
    return payload


def load_split(path: Path = SPLIT_PATH) -> dict:
    """Load the committed frozen dark-rc2 split."""
    return json.loads(path.read_text())


def tiles_for_split(split: str, path: Path = SPLIT_PATH) -> list[str]:
    """Return sorted tile names for 'train', 'val', 'test', or 'all'."""
    data = load_split(path)
    if split == "all":
        return sorted(data["tile_to_block"])
    if split not in ("train", "val", "test"):
        raise ValueError(
            f"Unknown split {split!r}; use 'train', 'val', 'test', or 'all'"
        )
    return list(data["tiles"][split])
