"""
evaluation/torq_runner.py

Runs every query through the full TORQ graph at ONE token budget and
saves the results. Run it once per budget you want to test:

    python evaluation/torq_runner.py --budget 1000
    python evaluation/torq_runner.py --budget 2000
    python evaluation/torq_runner.py --budget 4000

Each run writes results/torq_results_<budget>.json, which compare.py
then pairs against the baseline.
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "src").is_dir())
sys.path.insert(0, str(ROOT))

from src.config import DEFAULT_TOKEN_BUDGET  # noqa: E402
from src.metrics_tracker import run_once  # noqa: E402


def main(queries_path: str, budget: int, out_path: str):
    queries = [q.strip() for q in Path(queries_path).read_text(encoding="utf-8").splitlines() if q.strip()]
    rows = []

    for i, q in enumerate(queries, 1):
        print(f"[budget={budget} {i}/{len(queries)}] {q[:70]}")
        try:
            rows.append(run_once(q, budget))
        except Exception as e:
            print(f"    FAILED: {e}")

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved {len(rows)} results to {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--queries", default=str(ROOT / "data" / "sample_queries.txt"))
    p.add_argument("--budget", type=int, default=DEFAULT_TOKEN_BUDGET)
    p.add_argument("--out", default=None, help="Defaults to results/torq_results_<budget>.json")
    args = p.parse_args()

    out = args.out or str(ROOT / "results" / f"torq_results_{args.budget}.json")
    main(args.queries, args.budget, out)