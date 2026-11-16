#!/usr/bin/env python3
"""
Explore a latent space interactively, in the browser.

    python scripts/explore.py output/demo/001_2026-09-22_17-42
    python scripts/explore.py output/inference/demo__demo_inference/001_...
    python scripts/explore.py output/demo/001_... --port 8080

Accepts a training run or an inference output. The UMAP projection can be
coloured by any column and filtered by any label. Clicking a source shows its
light curve, the two views training would draw from it, their phase folds,
and their periodograms, either as the dense GLS or as the binned version the
model actually receives. "Resplit" draws a fresh pair of views, with the
run's own augmentation settings.

The latent space can be browsed without the light curves. Only the
per-source panels need them.

Author: Mate Madarasz
"""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def shown(path):
    """A path as short as possible for printing."""
    path = Path(path).resolve()
    try:
        return str(path.relative_to(Path.cwd()))
    except ValueError:
        return str(path)


def main():
    parser = argparse.ArgumentParser(
        description="Explore a latent space interactively.")
    parser.add_argument("directory",
                        help="A training run or an inference output directory.")
    parser.add_argument("--port", type=int, default=8060,
                        help="Port to serve on (default 8060).")
    parser.add_argument("--host", default="127.0.0.1",
                        help="Address to serve on. The default is reachable only "
                             "from this machine; 0.0.0.0 exposes it to the network.")
    args = parser.parse_args()

    from src.explore.app import Explorer, create_app
    from src.explore.sources import open_directory

    try:
        target = open_directory(args.directory)
    except FileNotFoundError as exc:
        sys.exit(f"ERROR: {exc}")

    explorer = Explorer(target)
    viewer = explorer.viewer
    pg = target["cfg"]["periodogram"]

    print("=" * 70)
    print("  Latent space explorer")
    print("=" * 70)
    print(f"  Directory:   {shown(target['path'])}  ({target['kind']})")
    print(f"  Sources:     {explorer.n:,d}, {len(explorer.emb_cols)} embedding dimensions")
    print(f"  Colour by:   {len(explorer.colour_columns)} columns, "
          f"filter by {len(explorer.categorical)}")
    if viewer.available:
        print(f"  Light curves: {shown(viewer.data_dir)}")
    else:
        print(f"  Light curves: not found at {shown(viewer.data_dir)}. The latent "
              f"space can be browsed, but the per-source panels stay empty.")
    if viewer.pg_enabled:
        print(f"  Periodogram: {viewer.method}, P = {pg['p_min']:g} to "
              f"{pg['p_max']:g} d, {pg['n_bins']} bins, {pg['n_dense']:,d} grid points")
        if viewer.method_note:
            print(f"  Note: {viewer.method_note}")
    else:
        print("  Periodogram: this model has no periodogram branch")
    print("=" * 70)

    title = f"{target['path'].parent.name}/{target['path'].name}"
    app = create_app(explorer, title)
    print(f"\n  Open http://{args.host}:{args.port} in a browser. Ctrl+C to stop.\n")
    app.run(debug=False, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
