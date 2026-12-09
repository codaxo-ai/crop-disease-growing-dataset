"""python -m cropdx {fetch,manifest,train,evaluate,figures,all}"""

from __future__ import annotations

import argparse
import sys


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m cropdx", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("fetch", help="download iBean and PlantDoc into data/raw and check the pinned hashes")
    sub.add_parser("manifest", help="hash, cluster, split and assign rounds; write manifest.csv and the 256 px cache")
    tr = sub.add_parser("train", help="train every run of the study on the GPU (skips runs already in results/runs)")
    tr.add_argument("--force", action="store_true", help="re-train runs that already have a results file")
    tr.add_argument("--save-weights", action="store_true",
                    help="keep every run's checkpoint in data/checkpoints/<run>.pt (off by default)")
    sub.add_parser("evaluate", help="compute results/metrics.json from results/runs (no GPU)")
    sub.add_parser("figures", help="draw the figures from results/metrics.json and write figures.sha256")
    al = sub.add_parser("all", help="fetch, manifest, train, evaluate, figures")
    al.add_argument("--force", action="store_true", help="re-train runs that already have a results file")
    al.add_argument("--save-weights", action="store_true",
                    help="keep every run's checkpoint in data/checkpoints/<run>.pt (off by default)")
    args = parser.parse_args(argv)

    try:
        if args.command in ("fetch", "all"):
            from . import fetch

            fetch.fetch()
        if args.command in ("manifest", "all"):
            from . import manifest

            manifest.run()
        if args.command in ("train", "all"):
            from . import train

            train.run_all(force=getattr(args, "force", False),
                          save_weights=getattr(args, "save_weights", False))
        if args.command in ("evaluate", "all"):
            from . import metrics

            metrics.run()
        if args.command in ("figures", "all"):
            from . import figures

            figures.run()
    except (RuntimeError, FileNotFoundError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
