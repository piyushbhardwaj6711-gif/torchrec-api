"""Download, safely extract, and verify the real MovieLens 100K dataset.

Usage:
    python data/fetch_movielens.py
    python data/fetch_movielens.py --verify-only
    python data/fetch_movielens.py --force
"""

from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path

import httpx

MOVIELENS_URL = "https://files.grouplens.org/datasets/movielens/ml-100k.zip"
DATA_DIR = Path(__file__).resolve().parent
ZIP_PATH = DATA_DIR / "ml-100k.zip"
EXTRACT_DIR = DATA_DIR / "ml-100k"

EXPECTED_COUNTS = {
    "u.data": 100_000,
    "u.user": 943,
    "u.item": 1_682,
    "u.genre": 19,
}


def count_nonempty_lines(path: Path) -> int:
    """Count non-empty lines in a latin-1 encoded MovieLens file."""
    with path.open("r", encoding="latin-1") as fh:
        return sum(1 for line in fh if line.strip())


def verify_dataset(dataset_dir: Path = EXTRACT_DIR) -> tuple[bool, dict[str, int]]:
    """Check that core MovieLens 100K files exist and match official row counts."""
    if not dataset_dir.exists():
        return False, {}

    counts: dict[str, int] = {}
    ok = True
    for filename, expected in EXPECTED_COUNTS.items():
        path = dataset_dir / filename
        if not path.exists():
            print(f"[MISS] {filename} not found in {dataset_dir}", file=sys.stderr)
            ok = False
            continue
        actual = count_nonempty_lines(path)
        counts[filename] = actual
        status = " OK " if actual == expected else "FAIL"
        print(f"[{status}] {filename:<10} rows={actual:7d} (expected={expected})")
        if actual != expected:
            ok = False
    return ok, counts


def _safe_extract(zip_file: zipfile.ZipFile, dest_dir: Path) -> None:
    """Prevent Zip Slip path traversal when extracting archive entries."""
    dest_resolved = dest_dir.resolve()
    for member in zip_file.infolist():
        target = (dest_dir / member.filename).resolve()
        if not str(target).startswith(str(dest_resolved)):
            raise ValueError(f"Unsafe archive entry path detected: {member.filename}")
    zip_file.extractall(dest_dir)


def download_and_extract(
    url: str = MOVIELENS_URL,
    data_dir: Path = DATA_DIR,
    *,
    force: bool = False,
) -> int:
    """Download MovieLens 100K zip atomically, extract, and verify integrity."""
    extract_dir = data_dir / "ml-100k"
    if not force and extract_dir.exists():
        ok, _ = verify_dataset(extract_dir)
        if ok:
            print(f"MovieLens 100K already present and verified at {extract_dir}")
            return 0

    data_dir.mkdir(parents=True, exist_ok=True)
    zip_path = data_dir / "ml-100k.zip"
    tmp_path = data_dir / "ml-100k.zip.tmp"
    print(f"[GET ] Downloading MovieLens 100K from {url} ...")
    headers = {"User-Agent": "torchrec-api/0.1 (local ML portfolio project)"}
    try:
        with (
            httpx.Client(headers=headers, follow_redirects=True, timeout=60.0) as client,
            client.stream("GET", url) as resp,
        ):
            resp.raise_for_status()
            with tmp_path.open("wb") as fh:
                for chunk in resp.iter_bytes(chunk_size=65536):
                    fh.write(chunk)
        tmp_path.replace(zip_path)
    except Exception as exc:
        tmp_path.unlink(missing_ok=True)
        print(f"[FAIL] Download failed: {exc}", file=sys.stderr)
        return 1

    size_mb = zip_path.stat().st_size / (1024 * 1024)
    print(f"[ OK ] Downloaded {zip_path.name} ({size_mb:.2f} MB). Extracting...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        _safe_extract(zf, data_dir)

    ok, _ = verify_dataset(extract_dir)
    if not ok:
        print("[FAIL] Integrity verification failed.", file=sys.stderr)
        return 1

    print(f"[ OK ] Verified MovieLens 100K at {extract_dir}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fetch and verify MovieLens 100K.")
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Verify extracted data/ml-100k without downloading.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force re-download even if data/ml-100k is valid.",
    )
    args = parser.parse_args(argv)

    if args.verify_only:
        ok, _ = verify_dataset(EXTRACT_DIR)
        return 0 if ok else 1
    return download_and_extract(force=args.force)


if __name__ == "__main__":
    raise SystemExit(main())
