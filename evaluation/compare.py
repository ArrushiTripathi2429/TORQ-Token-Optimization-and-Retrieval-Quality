"""
evaluation/compare.py

Compares each TORQ run (results/torq_results_<budget>.json) against the
baseline (results/baseline_results.json), query by query. Only queries
present in BOTH files are compared, so a failed run on one side can't
skew the averages.

Writes results/comparison.csv and prints a summary table.

    python evaluation/compare.py
"""

import argparse
import csv
import glob
import json
import sys
from pathlib import Path

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "src").is_dir())
sys.path.insert(0, str(ROOT))

RESULTS = ROOT / "results"


def load(path) -> list:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def avg(rows: list, key: str) -> float:
    return sum(r[key] for r in rows) / len(rows) if rows else 0.0


def compare(baseline_rows: list, torq_rows: list) -> dict:
    base_by_query = {r["query"]: r for r in baseline_rows}
    pairs = [(base_by_query[r["query"]], r) for r in torq_rows if r["query"] in base_by_query]
    if not pairs:
        return {}

    base = [b for b, _ in pairs]
    torq = [t for _, t in pairs]

    tok_b, tok_t = avg(base, "tokens_used"), avg(torq, "tokens_used")
    q_b, q_t = avg(base, "quality_score"), avg(torq, "quality_score")
    lat_b, lat_t = avg(base, "latency_sec"), avg(torq, "latency_sec")
    cost_b, cost_t = avg(base, "est_cost_usd"), avg(torq, "est_cost_usd")

    return {
        "budget": torq_rows[0]["budget"],
        "n_paired_queries": len(pairs),
        "baseline_avg_tokens": round(tok_b, 1),
        "torq_avg_tokens": round(tok_t, 1),
        "token_savings_pct": round(100 * (1 - tok_t / tok_b), 1) if tok_b else 0.0,
        "baseline_avg_quality": round(q_b, 3),
        "torq_avg_quality": round(q_t, 3),
        "quality_retention_pct": round(100 * q_t / q_b, 1) if q_b else 0.0,
        "baseline_avg_latency_sec": round(lat_b, 3),
        "torq_avg_latency_sec": round(lat_t, 3),
        "latency_change_pct": round(100 * (lat_t - lat_b) / lat_b, 1) if lat_b else 0.0,
        "baseline_avg_cost_usd": round(cost_b, 6),
        "torq_avg_cost_usd": round(cost_t, 6),
        "avg_retries": round(avg(torq, "retry_count"), 2),
    }


def main(baseline_path: str, torq_glob: str):
    baseline_rows = load(baseline_path)
    torq_files = glob.glob(torq_glob)
    if not torq_files:
        print(f"No TORQ result files match {torq_glob}. Run torq_runner.py first.")
        return

    summaries = []
    for f in torq_files:
        s = compare(baseline_rows, load(f))
        if s:
            summaries.append(s)

    summaries.sort(key=lambda s: s["budget"])

    out = RESULTS / "comparison.csv"
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summaries[0].keys()))
        w.writeheader()
        w.writerows(summaries)

    print(f"{'budget':>7} | {'n':>3} | {'tokens saved':>12} | {'quality kept':>12} | {'latency chg':>11} | {'retries':>7}")
    print("-" * 68)
    for s in summaries:
        print(f"{s['budget']:>7} | {s['n_paired_queries']:>3} | {s['token_savings_pct']:>11}% | "
              f"{s['quality_retention_pct']:>11}% | {s['latency_change_pct']:>10}% | {s['avg_retries']:>7}")
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--baseline", default=str(RESULTS / "baseline_results.json"))
    p.add_argument("--torq", default=str(RESULTS / "torq_results_*.json"))
    args = p.parse_args()
    main(args.baseline, args.torq)