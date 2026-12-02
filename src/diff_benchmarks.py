from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESIDENT_RUN = "8b_dolly_resident"
STREAMED_RUN = "8b_dolly_streamed"
# Same preference order Soup's own capability-suite runner uses
# (soup_cli.utils.capability_suite._primary_metric): prefer a normalized
# accuracy, then plain accuracy, then any exact-match variant, then pass@1.
PREFERRED_METRICS = ("acc_norm", "acc", "exact_match", "pass@1", "pass_at_1")


def primary_metric(details: dict) -> tuple[str, float]:
    """Pick the representative scalar metric from one lm-eval task result.

    lm-eval emits keys like ``"acc,none"`` or ``"exact_match,strict-match"``
    — a metric name and a filter name joined by a comma. Soup's own
    ``soup eval benchmark`` only recognizes the exact keys
    ``acc,none``/``acc_norm,none``/``exact_match,none``/``em,none`` when it
    picks a benchmark's ``score``; GSM8K's actual key is
    ``exact_match,strict-match``, which matches none of those, so Soup falls
    back to "first numeric value in the dict" — which is ``sample_len``, a
    sample count, not a score. Matching on the metric name's prefix (before
    the comma) instead of the full key fixes that for any filter variant.
    Falls back to the first non-stderr numeric field if nothing preferred is
    present.
    """
    items = {
        str(key): float(value)
        for key, value in details.items()
        if isinstance(value, (int, float)) and not isinstance(value, bool)
    }
    for preferred in PREFERRED_METRICS:
        for key, value in items.items():
            if key.split(",")[0] == preferred:
                return key, value
    for key, value in items.items():
        if "stderr" not in key and key != "sample_len":
            return key, value
    raise SystemExit(f"no numeric metric found in {details}")


def latest_eval_row(tracker, run_id: str, benchmark: str) -> dict:
    """Most recent ``eval_results`` row for ``benchmark`` on ``run_id``.

    ``get_eval_results`` orders newest first, so the first match is the
    latest benchmark run for that arm — a re-run after a fix replaces the
    one used here without deleting the earlier row.
    """
    for row in tracker.get_eval_results(run_id):
        if row.get("benchmark") == benchmark:
            return row
    raise SystemExit(f"{run_id} has no {benchmark} result")


def benchmark_report(tracker, resident_run_id: str, streamed_run_id: str, benchmarks: list[str]) -> dict:
    """Build the per-benchmark resident-vs-streamed score report.

    Reads Soup's own ``~/.soup/experiments.db`` ``eval_results`` table and
    re-derives each score from the raw ``details_json`` via
    :func:`primary_metric`, instead of trusting the ``score`` column Soup
    wrote (wrong for GSM8K — see :func:`primary_metric`). Both arms must use
    the same metric for a benchmark; a mismatch means the two runs are not
    comparable and is a hard failure rather than a silently misleading diff.
    """
    report: dict = {"resident_run_id": resident_run_id, "streamed_run_id": streamed_run_id}
    for benchmark in benchmarks:
        resident_row = latest_eval_row(tracker, resident_run_id, benchmark)
        streamed_row = latest_eval_row(tracker, streamed_run_id, benchmark)
        r_metric, r_score = primary_metric(json.loads(resident_row["details_json"] or "{}"))
        s_metric, s_score = primary_metric(json.loads(streamed_row["details_json"] or "{}"))
        if r_metric != s_metric:
            raise SystemExit(f"{benchmark}: metric differs resident={r_metric} streamed={s_metric}")
        report[benchmark] = {
            "metric": r_metric,
            "resident": r_score,
            "streamed": s_score,
            "diff": r_score - s_score,
        }
    return report


def self_check() -> int:
    """Regression-test the gsm8k sample_len bug against a temp experiments.db.

    Mirrors the exact shape ``soup eval benchmark`` writes for GSM8K
    (``alias``, ``sample_len``, ``exact_match,strict-match``,
    ``exact_match,flexible-extract``) plus MMLU's plain ``acc,none``. If
    :func:`primary_metric` regresses to picking ``sample_len`` this fails.
    """
    from soup_cli.experiment.tracker import ExperimentTracker

    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        tracker = ExperimentTracker(db_path=Path(tmp) / "experiments.db")
        gsm8k_details = {
            "alias": "gsm8k",
            "sample_len": 1319,
            "exact_match,strict-match": 0.4859742228961335,
            "exact_match,flexible-extract": 0.4480667172100076,
        }
        mmlu_details = {"alias": "mmlu", "sample_len": 14042, "acc,none": 0.633}
        tracker.save_eval_result(
            model_path="a", benchmark="gsm8k", score=1319.0, details=gsm8k_details, run_id=RESIDENT_RUN
        )
        tracker.save_eval_result(
            model_path="b", benchmark="gsm8k", score=1319.0, details=gsm8k_details, run_id=STREAMED_RUN
        )
        tracker.save_eval_result(
            model_path="a", benchmark="mmlu", score=0.633, details=mmlu_details, run_id=RESIDENT_RUN
        )
        tracker.save_eval_result(
            model_path="b", benchmark="mmlu", score=0.632, details=dict(mmlu_details, **{"acc,none": 0.632}),
            run_id=STREAMED_RUN,
        )
        report = benchmark_report(tracker, RESIDENT_RUN, STREAMED_RUN, ["gsm8k", "mmlu"])
    if report["gsm8k"]["metric"] != "exact_match,strict-match":
        raise SystemExit(f"gsm8k picked {report['gsm8k']['metric']}, not exact_match,strict-match")
    if abs(report["gsm8k"]["resident"] - 0.4859742228961335) > 1e-12:
        raise SystemExit(f"gsm8k resident score {report['gsm8k']['resident']}")
    if abs(report["mmlu"]["diff"] - 0.001) > 1e-9:
        raise SystemExit(f"mmlu diff {report['mmlu']['diff']}")
    print("benchmark diff self-check ok")
    return 0


def main(argv: list[str] | None = None) -> int:
    """CLI entry. ``--self-check``, or write the live study's report.

    Run ids, benchmark list, and output path default from
    ``configs/<study>.yaml`` (``--study``, else ``SOUP_STUDY``).
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--out")
    parser.add_argument("--study")
    parser.add_argument("--self-check", action="store_true")
    args = parser.parse_args(argv)
    if args.self_check:
        return self_check()

    from soup_cli.experiment.tracker import ExperimentTracker

    from load_config import load_config, run_name

    config = load_config(args.study)
    benchmarks = [part.strip() for part in str(config["eval"]["benchmarks"]).split(",") if part.strip()]
    out_path = args.out or config["results"]["eval_diff"]
    report = benchmark_report(
        ExperimentTracker(),
        run_name(config, "resident"),
        run_name(config, "streamed"),
        benchmarks,
    )
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
