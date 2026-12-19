"""Thin CLI dispatcher for running `validation/` scripts and pytest gates from ASTRA recipes.

Keeps `astra.yaml` recipe commands decoupled from internal repository paths so
reorganizing `validation/` does not stale ASTRA records, and captures fixed-path
outputs cleanly into `{output}`.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path


def _repo_root(explicit: str | None = None) -> Path:
    if explicit:
        return Path(explicit).resolve()
    if env_root := os.environ.get("NARCISSUS_ROOT"):
        return Path(env_root).resolve()
    for base in (Path(__file__).resolve(), Path.cwd().resolve()):
        for candidate in (base, *base.parents):
            if (candidate / "pyproject.toml").is_file() and (candidate / "validation").is_dir():
                return candidate
    return Path.cwd().resolve()


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run a Narcissus validation script or pytest gate.")
    parser.add_argument(
        "target",
        help="Script path relative to validation/ (e.g. validate_theory.py) or pytest file under tests/.",
    )
    parser.add_argument("--out", required=True, help="Destination path for the produced artifact ({output}).")
    parser.add_argument(
        "--artifact",
        help="Repository-relative path written by the script to copy to --out (omit when the script writes --out directly).",
    )
    parser.add_argument(
        "--env",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Environment variable to set for the child process (repeatable).",
    )
    parser.add_argument(
        "--repo-root",
        default=None,
        help="Explicit repository root (defaults to $NARCISSUS_ROOT or auto-detected checkout root).",
    )
    parser.add_argument("--pytest", action="store_true", help="Invoke pytest on tests/<target> and write JUnit XML to --out.")
    parser.add_argument("--stdout", action="store_true", help="Capture child stdout directly into --out.")
    return parser


def parse_args(argv: list[str] | None = None) -> tuple[argparse.Namespace, list[str]]:
    """Parse CLI options before an optional ``--`` separator; everything after ``--`` forwards to target."""
    raw = list(sys.argv[1:] if argv is None else argv)
    if "--" in raw:
        split_at = raw.index("--")
        own, extra = raw[:split_at], raw[split_at + 1 :]
    else:
        own, extra = raw, []
    args = _build_parser().parse_args(own)
    for item in args.env:
        if "=" not in item:
            raise SystemExit(f"--env expects KEY=VALUE, got {item!r}")
    return args, extra


def _stat_sig(path: Path) -> tuple[int, int] | None:
    if not path.exists():
        return None
    st = path.stat()
    return (st.st_mtime_ns, st.st_size)


def main(argv: list[str] | None = None) -> int:
    args, extra = parse_args(argv)
    root = _repo_root(args.repo_root)

    env = os.environ.copy()
    env["PYTHONPATH"] = f"{root / 'src'}:{env['PYTHONPATH']}" if env.get("PYTHONPATH") else str(root / "src")
    for item in args.env:
        k, v = item.split("=", 1)
        env[k] = v

    out_path = Path(args.out).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    artifact_src = (root / args.artifact).resolve() if args.artifact else None
    pre_sig = _stat_sig(artifact_src) if artifact_src is not None else None

    if args.pytest:
        test_file = root / "tests" / args.target
        if not test_file.is_file():
            raise FileNotFoundError(f"Pytest target not found: {test_file}")
        cmd = [sys.executable, "-m", "pytest", "-q", str(test_file), f"--junitxml={out_path}", *extra]
    else:
        script = root / "validation" / args.target
        if not script.is_file():
            raise FileNotFoundError(f"Validation target not found: {script}")
        runner = ["bash", str(script)] if script.suffix == ".sh" else [sys.executable, str(script)]
        cmd = [*runner, *extra]

    if args.stdout:
        proc = subprocess.run(cmd, cwd=root, env=env, text=True, capture_output=True)
        if proc.stderr:
            sys.stderr.write(proc.stderr)
        if proc.returncode != 0:
            return proc.returncode
        out_path.write_text(proc.stdout, encoding="utf-8")
        return 0

    proc = subprocess.run(cmd, cwd=root, env=env)
    if proc.returncode != 0:
        return proc.returncode

    if artifact_src is not None:
        if not artifact_src.exists():
            raise FileNotFoundError(f"Expected artifact not produced: {artifact_src}")
        post_sig = _stat_sig(artifact_src)
        if pre_sig is not None and post_sig == pre_sig:
            raise RuntimeError(
                f"Script {args.target} exited 0 without updating {artifact_src}; refusing to copy stale artifact."
            )
        if artifact_src == out_path:
            return 0
        if artifact_src.is_dir():
            if out_path.exists():
                shutil.rmtree(out_path)
            shutil.copytree(artifact_src, out_path)
        else:
            shutil.copy2(artifact_src, out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
