"""
evaluation/baseline_runner.py

Runs every query with an effectively unlimited token budget, so the
compression node never fires. These are the "before" numbers that
every budgeted TORQ run gets compared against in compare.py.

Run from anywhere inside the project:
    python evaluation/baseline_runner.py --queries data/sample_queries.txt
"""

import argparse
import json
import sys
from pathlib import Path

# Find the project root (the folder containing src/) so imports work
# no matter where this file lives or where it is run from.
ROOT = next(p for p in Path(__file__).resolve().parents if (p / "src").is_dir())
sys.path.insert(0, str(ROOT))

from src.metrics_tracker import run_once, BASELINE_BUDGET  # noqa: E402


def main(queries_path: str, out_path: str):
    queries = [q.strip() for q in Path(queries_path).read_text(encoding="utf-8").splitlines() if q.strip()]
    rows = []

    for i, q in enumerate(queries, 1):
        print(f"[baseline {i}/{len(queries)}] {q[:70]}")
        try:
            rows.append(run_once(q, BASELINE_BUDGET))
        except Exception as e:  # one failed query (e.g. rate limit) shouldn't kill the whole run
            print(f"    FAILED: {e}")

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved {len(rows)} baseline results to {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--queries", default=str(ROOT / "data" / "sample_queries.txt"))
    p.add_argument("--out", default=str(ROOT / "results" / "baseline_results.json"))
    args = p.parse_args()
    main(args.queries, args.out)