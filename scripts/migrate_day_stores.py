"""Convert stored studies' map data to day stores (one-off, safe to re-run).

Studies saved before day stores existed keep their map data as one pickle of
the whole run per simulation (``<checkpoint>.viz.pkl``). The server converts
one of those the first time it is viewed, which takes ~20 s for 2,000 agents x
100 days; this does them all ahead of time instead, in parallel.

Simulations that already have a ``.viz.zip`` are skipped, and the pickles are
never touched: delete them yourself once you have checked the maps (they are
no longer read).

    set -a; . ./.env.server; set +a
    .venv/bin/python scripts/migrate_day_stores.py [--workers 8] [RUN_ID ...]
"""

from __future__ import annotations

import argparse
import glob
import os
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "backend"))
sys.path.insert(0, ROOT)

import viz  # noqa: E402
from welfare_rs import params  # noqa: E402

TASK_RESULT_DIR = os.path.join(params.GEO_PARAMS["cache_dir"], "study_tasks")


def _convert(checkpoint: str) -> str:
    with open(checkpoint + ".pkl", "rb") as fh:
        light = pickle.load(fh)
    t = time.time()
    viz.convert_legacy_store(checkpoint + ".viz.pkl", checkpoint + ".viz.zip",
                             light["condition"], int(light["seed"]))
    return f"{checkpoint}  ({light['condition']}, seed {light['seed']}) in {time.time() - t:.0f} s"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run_ids", nargs="*", help="only these studies (default: all)")
    ap.add_argument("--workers", type=int, default=8,
                    help="parallel conversions; each needs ~3 GB of RAM (default 8)")
    args = ap.parse_args()

    dirs = ([os.path.join(TASK_RESULT_DIR, r) for r in args.run_ids] if args.run_ids
            else sorted(glob.glob(os.path.join(TASK_RESULT_DIR, "*"))))
    todo = []
    for d in dirs:
        for legacy in sorted(glob.glob(os.path.join(d, "*.viz.pkl"))):
            checkpoint = legacy[: -len(".viz.pkl")]
            if os.path.exists(checkpoint + ".pkl") and not os.path.exists(checkpoint + ".viz.zip"):
                todo.append(checkpoint)
    print(f"{len(todo)} simulations to convert in {len(dirs)} studies", flush=True)

    failed = 0
    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = {pool.submit(_convert, c): c for c in todo}
        for i, fut in enumerate(as_completed(futures), 1):
            try:
                print(f"[{i}/{len(todo)}] {fut.result()}", flush=True)
            except Exception as exc:
                failed += 1
                print(f"[{i}/{len(todo)}] FAILED {futures[fut]}: {exc!r}", flush=True)
    print(f"done: {len(todo) - failed} converted, {failed} failed", flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
