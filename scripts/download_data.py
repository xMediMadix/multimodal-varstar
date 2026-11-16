#!/usr/bin/env python3
"""
Download the demonstration dataset and the released model.

    python scripts/download_data.py
    python scripts/download_data.py --force
    python scripts/download_data.py --from-file path/to/multimodal-varstar_demo.tar.gz

Fetches one archive from Zenodo, verifies its checksum, and extracts it into
the repository root, which creates:

    data/demo/training/      catalogue.csv and lightcurves/
    data/demo/inference/     catalogue.csv and lightcurves/
    models/paper_ztf_r/      the released model and its latent space

Existing copies of these directories are never overwritten silently: the
script stops and names them, and --force replaces them. --from-file uses an
archive already on disk instead of downloading it.

Uses only the Python standard library.

Author: Mate Madarasz
"""

import argparse
import hashlib
import shutil
import sys
import tarfile
import tempfile
import time
import urllib.request
from pathlib import Path

# =============================================================================
#  ARCHIVE
# =============================================================================

ZENODO_RECORD = "https://zenodo.org/records/24273504"
ARCHIVE_NAME = "multimodal-varstar_demo.tar.gz"
ARCHIVE_URL = f"{ZENODO_RECORD}/files/{ARCHIVE_NAME}?download=1"
ARCHIVE_MD5 = "9f1665f8e242ce40580a49ee1555d493"

# What the archive creates, relative to the repository root.
TARGETS = ["data/demo", "models/paper_ztf_r"]

REPO_ROOT = Path(__file__).resolve().parent.parent


# =============================================================================
#  HELPERS
# =============================================================================

def fail(msg):
    print(f"\nERROR: {msg}")
    sys.exit(1)


def md5sum(path, chunk=1 << 20):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def download(url, dest):
    """Download url to dest, with a simple progress line."""
    print(f"  {url}")
    t0 = time.time()

    def report(blocks, block_size, total):
        done = blocks * block_size
        if total > 0:
            pct = min(100.0, 100.0 * done / total)
            print(f"\r  {done / 1e6:7.1f} / {total / 1e6:.1f} MB  ({pct:5.1f}%)",
                  end="", flush=True)
        else:
            print(f"\r  {done / 1e6:7.1f} MB", end="", flush=True)

    try:
        urllib.request.urlretrieve(url, dest, reporthook=report)
    except Exception as exc:
        print()
        fail(f"Download failed ({exc.__class__.__name__}: {exc}).\n"
             f"  You can download the archive manually from\n"
             f"  {ZENODO_RECORD}\n"
             f"  and run: python scripts/download_data.py --from-file <archive>")
    print(f"\n  Done in {time.time() - t0:.0f}s")


def check_members(tar):
    """Refuse archives that would write outside the expected directories."""
    allowed = tuple(TARGETS)
    for m in tar.getmembers():
        p = Path(m.name)
        if p.is_absolute() or ".." in p.parts:
            fail(f"Unsafe path in archive: {m.name}")
        rel = p.as_posix()
        if not any(rel == t or rel.startswith(t + "/") or t.startswith(rel + "/")
                   for t in allowed):
            fail(f"Unexpected path in archive: {m.name}")


# =============================================================================
#  ENTRY POINT
# =============================================================================

def main():
    ap = argparse.ArgumentParser(
        description="Download the demonstration dataset and the released model.")
    ap.add_argument("--from-file", type=str, default=None,
                    help="Use an archive already on disk instead of downloading.")
    ap.add_argument("--force", action="store_true",
                    help="Replace existing copies of the data and the model.")
    args = ap.parse_args()

    print("=" * 70)
    print("  Demonstration data and released model")
    print("=" * 70)

    existing = [t for t in TARGETS if (REPO_ROOT / t).exists()]
    if existing and not args.force:
        fail("These already exist and would be replaced:\n"
             + "\n".join(f"    {t}/" for t in existing)
             + "\n  Pass --force to replace them.")

    with tempfile.TemporaryDirectory() as tmp:
        if args.from_file:
            archive = Path(args.from_file).expanduser().resolve()
            if not archive.is_file():
                fail(f"Archive not found: {archive}")
            print(f"\n[1/3] Using {archive}")
        else:
            if "PLACEHOLDER" in ZENODO_RECORD:
                fail("The Zenodo record is not set in this script yet. "
                     "Use --from-file.")
            archive = Path(tmp) / ARCHIVE_NAME
            print("\n[1/3] Downloading")
            download(ARCHIVE_URL, archive)

        print("\n[2/3] Verifying checksum")
        digest = md5sum(archive)
        if digest != ARCHIVE_MD5:
            fail(f"Checksum mismatch: got {digest}, expected {ARCHIVE_MD5}.\n"
                 f"  The file is incomplete or not the released archive.")
        print(f"  MD5 {digest}  ok")

        print("\n[3/3] Extracting")
        with tarfile.open(archive, "r:gz") as tar:
            check_members(tar)
            for t in existing:
                shutil.rmtree(REPO_ROOT / t)
                print(f"  Removed the existing {t}/")
            if sys.version_info >= (3, 12):
                tar.extractall(REPO_ROOT, filter="data")
            else:
                tar.extractall(REPO_ROOT)

    print()
    for t in TARGETS:
        path = REPO_ROOT / t
        if not path.exists():
            fail(f"{t}/ is missing after extraction.")
        n = sum(1 for p in path.rglob("*") if p.is_file())
        print(f"  {t + '/':<22s} {n:6,d} files")

    print("\n  Next: follow the tutorials in README.md, starting with")
    print("    python scripts/prepare_data.py --config "
          "config/tutorial/preprocess_demo_inference.yaml")
    print("=" * 70)


if __name__ == "__main__":
    main()
