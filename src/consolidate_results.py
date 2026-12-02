"""Roll every study's scattered metrics into one file: ``results/metrics_summary.json``.

Reads only what earlier scripts already wrote — no training, no eval, no
model load:

- ``configs/<study>.yaml`` for the model id and arm output dirs (``load_config``)
- Soup's own ``~/.soup/experiments.db`` ``runs`` table for efficiency
  (``duration_secs``, ``total_steps``) and ``eval_results`` for MMLU/GSM8K
  (re-derived via ``diff_benchmarks.primary_metric`` — the same GSM8K
  ``sample_len`` fix ``diff_benchmarks.py`` already applies), including the
  pretrained ``<study>_base`` rows
- ``metrics.gpu_mem`` for peak VRAM (the max ``X/Y GB`` Soup logs each step;
  what the UI shows). ``runs.gpu_memory`` is the card's static capacity
  ("23.6 GB" on every row). The training log's last ``GPU peak`` line is
  only the fallback when a run has no metric rows.
- ``results/<study>/{weight_diff,loss_diff,exactness,checkpoint_exactness}.json``,
  whichever of those four a study already has

A study with neither arm trained (the staged ``qwen3_*`` scaling configs)
still gets an entry with ``status: "not started"`` so the file is a
complete map of configs/ to what has and has not been measured yet, not
just the studies that happened to finish.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "configs"

from diff_benchmarks import primary_metric  # noqa: E402


def _studies() -> list[str]:
    return sorted(p.stem for p in CONFIG_DIR.glob("*.yaml"))


def _run_row(tracker, run_id: str) -> dict | None:
    row = tracker.get_run(run_id)
    return dict(row) if row else None


_GPU_MEM = re.compile(r"([\d.]+)/[\d.]+\s*GB")


def _gb(text: str | None) -> float | None:
    if not text:
        return None
    match = _GPU_MEM.search(text)
    return float(match.group(1)) if match else None


def _peak_vram_gb(log_path: Path) -> float | None:
    """Last ``GPU peak: X/Y GB`` line in a training log, or ``None``."""
    if not log_path.is_file():
        return None
    matches = _GPU_MEM.findall(log_path.read_text(errors="replace"))
    return float(matches[-1]) if matches else None


def _peak_vram_from_metrics(rows: list[dict]) -> float | None:
    """Max per-step ``gpu_mem`` (``X/Y GB``). This is the peak the UI shows."""
    vals = [v for v in (_gb(row.get("gpu_mem")) for row in rows) if v is not None]
    return max(vals) if vals else None


def _final_val_loss(rows: list[dict]) -> float | None:
    """``val_loss`` at the last step that logged one."""
    points = [row for row in rows if row.get("val_loss") is not None]
    if not points:
        return None
    return float(max(points, key=lambda row: int(row["step"]))["val_loss"])


def _efficiency(
    resident_run: dict | None,
    streamed_run: dict | None,
    resident_log: Path | None = None,
    streamed_log: Path | None = None,
    resident_metrics: list[dict] | None = None,
    streamed_metrics: list[dict] | None = None,
) -> dict | None:
    if not resident_run and not streamed_run:
        return None
    out: dict = {}
    for label, run, log_path, metrics in (
        ("resident", resident_run, resident_log, resident_metrics),
        ("streamed", streamed_run, streamed_log, streamed_metrics),
    ):
        if not run:
            out[label] = None
            continue
        peak = _peak_vram_from_metrics(metrics or [])
        if peak is None and log_path:
            peak = _peak_vram_gb(log_path)
        out[label] = {
            "status": run.get("status"),
            "duration_secs": run.get("duration_secs"),
            "total_steps": run.get("total_steps"),
            "gpu_capacity_gb": run.get("gpu_memory"),
            "peak_vram_gb": peak,
            "initial_loss": run.get("initial_loss"),
            "final_loss": run.get("final_loss"),
        }
    r, s = out.get("resident"), out.get("streamed")
    if r and s and r.get("duration_secs") and s.get("duration_secs"):
        out["streamed_over_resident_wallclock"] = s["duration_secs"] / r["duration_secs"]
    if r and s and r.get("peak_vram_gb") and s.get("peak_vram_gb"):
        out["streamed_over_resident_peak_vram"] = s["peak_vram_gb"] / r["peak_vram_gb"]
    return out


def _base_run_id(name: str) -> str:
    # ponytail: `*_s42` is a seed rerun of the same pretrained checkpoint, so it
    # reuses `<study>_base`. A different suffix needs its own base row.
    return f"{name.removesuffix('_s42')}_base"


def _benchmarks(tracker, resident_run_id: str, streamed_run_id: str, base_run_id: str, benchmarks: list[str]) -> dict | None:
    report: dict = {}
    for benchmark in benchmarks:
        resident_rows = [r for r in tracker.get_eval_results(resident_run_id) if r.get("benchmark") == benchmark]
        streamed_rows = [r for r in tracker.get_eval_results(streamed_run_id) if r.get("benchmark") == benchmark]
        if not resident_rows or not streamed_rows:
            continue
        r_metric, r_score = primary_metric(json.loads(resident_rows[0]["details_json"] or "{}"))
        s_metric, s_score = primary_metric(json.loads(streamed_rows[0]["details_json"] or "{}"))
        if r_metric != s_metric:
            report[benchmark] = {"error": f"metric differs resident={r_metric} streamed={s_metric}"}
            continue
        cell = {
            "metric": r_metric,
            "resident": r_score,
            "streamed": s_score,
            "diff": r_score - s_score,
        }
        base_rows = [r for r in tracker.get_eval_results(base_run_id) if r.get("benchmark") == benchmark]
        if base_rows:
            b_metric, b_score = primary_metric(json.loads(base_rows[0]["details_json"] or "{}"))
            if b_metric == r_metric:
                cell["base"] = b_score
        report[benchmark] = cell
    return report or None


def _json_if_exists(path: Path) -> dict | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text())


def _weight_space(results_dir: Path) -> dict | None:
    data = _json_if_exists(results_dir / "weight_diff.json")
    if not data:
        return None
    summary = data["summary"]
    return {
        "n_modules": summary["n_modules"],
        "cosine_similarity_mean": summary["cosine_similarity"]["mean"],
        "relative_diff_mean": summary["relative_diff"]["mean"],
        "static_cka_mean": summary["static_cka"]["mean"],
        "retrieval_at_5_mean": summary[[k for k in summary if k.startswith("retrieval_at_")][0]]["mean"],
        "dynamic_cka_mean": data["dynamic_cka"]["mean"],
        "dynamic_cka_n_tokens": data["dynamic_cka"]["n_tokens"],
    }


def _final_eval_pair(resident: float, streamed: float) -> dict:
    """Relative gap of the last logged eval on each arm.

    27B and 32B only logged that final point, so a max over intermediate
    eval steps is not comparable. The curve-max stays in ``loss_diff.json``.
    """
    denom = max(abs(resident), abs(streamed), 1e-12)
    return {
        "max_relative_diff": abs(resident - streamed) / denom,
        "resident": resident,
        "streamed": streamed,
    }


def _loss_parity(results_dir: Path, resident_rows: list[dict], streamed_rows: list[dict]) -> dict | None:
    data = _json_if_exists(results_dir / "loss_diff.json") or {}
    ev = dict(data.get("eval_loss") or {})
    resident = _final_val_loss(resident_rows)
    streamed = _final_val_loss(streamed_rows)
    if resident is None:
        resident = ev.get("resident")
    if streamed is None:
        streamed = ev.get("streamed")
    if resident is not None and streamed is not None:
        ev = _final_eval_pair(resident, streamed)
    else:
        if resident is not None:
            ev["resident"] = resident
        if streamed is not None:
            ev["streamed"] = streamed
    train = data.get("loss")
    if not train and not ev:
        return None
    return {"train_loss": train, "eval_loss": ev or None}


def _mechanism_exactness(results_dir: Path) -> dict | None:
    data = _json_if_exists(results_dir / "exactness.json")
    if not data:
        return None
    return {
        "status": data["status"],
        "verdicts": data["verdicts"],
        "gate_a_forward_logits_max_abs": data["gate_a"]["max_abs"],
        "gate_b_worst_lora_grad_diff": data["gate_b"]["worst_grad_diff"],
        "loss_curve_max_rel_diff": data["loss_curve"]["max_rel_diff"],
        "loss_curve_n_steps": data["loss_curve"]["n_steps"],
        "streamed_self_repeat_max_abs": data["streamed_repeat"]["max_abs"],
    }


def _checkpoint_exactness(results_dir: Path) -> dict | None:
    data = _json_if_exists(results_dir / "checkpoint_exactness.json")
    if not data:
        return None
    return {"available_checkpoint_steps": data["available_checkpoint_steps"], "checkpoints": data["checkpoints"]}


def build_study_entry(tracker, study: str) -> dict:
    from load_config import load_config, run_name

    config = load_config(study)
    results_dir = ROOT / config["results"]["dir"]
    resident_run_id = run_name(config, "resident")
    streamed_run_id = run_name(config, "streamed")
    resident_run = _run_row(tracker, resident_run_id)
    streamed_run = _run_row(tracker, streamed_run_id)

    if resident_run and resident_run.get("status") == "completed" and streamed_run and streamed_run.get("status") == "completed":
        status = "complete (both arms)"
    elif resident_run and resident_run.get("status") == "completed":
        status = "resident only"
    elif resident_run and resident_run.get("status") != "completed":
        status = f"resident {resident_run.get('status')}"
    else:
        status = "not started"

    benchmarks = [b.strip() for b in str(config["eval"]["benchmarks"]).split(",") if b.strip()]
    resident_metrics = tracker.get_metrics(resident_run_id) if resident_run else []
    streamed_metrics = tracker.get_metrics(streamed_run_id) if streamed_run else []
    entry = {
        "model": config["model"]["base"],
        "seed": config["training"]["seed"],
        "status": status,
        "efficiency": _efficiency(
            resident_run,
            streamed_run,
            ROOT / config["resident"]["log"],
            ROOT / config["streamed"]["log"],
            resident_metrics,
            streamed_metrics,
        ),
        "benchmark_parity": _benchmarks(tracker, resident_run_id, streamed_run_id, _base_run_id(config["name"]), benchmarks) if status == "complete (both arms)" else None,
        "loss_parity": _loss_parity(results_dir, resident_metrics, streamed_metrics),
        "weight_space": _weight_space(results_dir),
        "mechanism_exactness_gate": _mechanism_exactness(results_dir),
        "checkpoint_exactness": _checkpoint_exactness(results_dir),
    }
    return entry


def build_summary() -> dict:
    from soup_cli.experiment.tracker import ExperimentTracker

    tracker = ExperimentTracker()
    studies = {study: build_study_entry(tracker, study) for study in _studies()}
    return {
        "generated_from": "results/*/*.json + ~/.soup/experiments.db (read-only, no new training/eval)",
        "studies": studies,
    }


def self_check() -> int:
    """CPU-only: the pure-dict/regex helpers that don't touch the tracker."""
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        log = Path(tmp) / "resident.log"
        log.write_text("step 1\nGPU peak: 9.7/23.6 GB\nstep 2\nGPU peak: 12.4/23.6 GB\n")
        if _peak_vram_gb(log) != 12.4:
            raise SystemExit(f"_peak_vram_gb picked the wrong (not last) match: {_peak_vram_gb(log)}")
        if _peak_vram_gb(Path(tmp) / "missing.log") is not None:
            raise SystemExit("_peak_vram_gb should be None for a missing file")
        if _peak_vram_from_metrics([{"gpu_mem": "4.0/23.6 GB"}, {"gpu_mem": "5.0/23.6 GB"}]) != 5.0:
            raise SystemExit("_peak_vram_from_metrics should take the max")
        if _final_val_loss([{"step": 10, "val_loss": 1.0}, {"step": 20, "val_loss": 1.5}]) != 1.5:
            raise SystemExit("_final_val_loss should take the last step")
        study = Path(tmp) / "study"
        study.mkdir()
        (study / "loss_diff.json").write_text(json.dumps({
            "loss": {"max_relative_diff": 0.02, "step": 10, "n_steps": 3},
            "eval_loss": {"max_relative_diff": 0.5, "step": 10, "n_steps": 3},
        }))
        parity = _loss_parity(
            study,
            [{"step": 10, "val_loss": 2.0}, {"step": 20, "val_loss": 1.0}],
            [{"step": 10, "val_loss": 2.0}, {"step": 20, "val_loss": 1.2}],
        )
        final = parity["eval_loss"]
        if "step" in final or abs(final["max_relative_diff"] - (0.2 / 1.2)) > 1e-12:
            raise SystemExit(f"eval parity should be the final pair only: {final}")
        if parity["train_loss"]["step"] != 10:
            raise SystemExit(f"train curve max should stay: {parity['train_loss']}")
        from_db = _efficiency(
            {"status": "completed", "duration_secs": 1.0},
            None,
            Path(tmp) / "missing.log",
            None,
            [{"gpu_mem": "5.0/23.6 GB"}],
            None,
        )
        if from_db["resident"]["peak_vram_gb"] != 5.0:
            raise SystemExit(f"DB peak should fill a missing log: {from_db}")

        resident_log = Path(tmp) / "r.log"
        streamed_log = Path(tmp) / "s.log"
        resident_log.write_text("GPU peak: 10.0/23.6 GB\n")
        streamed_log.write_text("GPU peak: 5.0/23.6 GB\n")
        eff = _efficiency(
            {"status": "completed", "duration_secs": 10.0},
            {"status": "completed", "duration_secs": 20.0},
            resident_log,
            streamed_log,
        )
    if eff["streamed_over_resident_wallclock"] != 2.0:
        raise SystemExit(f"_efficiency wallclock ratio {eff}")
    if eff["streamed_over_resident_peak_vram"] != 0.5:
        raise SystemExit(f"_efficiency peak_vram ratio {eff}")
    if _efficiency(None, None) is not None:
        raise SystemExit("_efficiency should be None with no runs")

    class _Eval:
        def get_eval_results(self, run_id):
            score = {"a_resident": 0.5, "a_streamed": 0.4, "a_base": 0.2}[run_id]
            return [{"benchmark": "gsm8k", "details_json": json.dumps({"sample_len": 1319, "exact_match,strict-match": score})}]

    bench = _benchmarks(_Eval(), "a_resident", "a_streamed", "a_base", ["gsm8k"])
    if bench["gsm8k"]["base"] != 0.2 or bench["gsm8k"]["metric"] != "exact_match,strict-match":
        raise SystemExit(f"_benchmarks base score picked the wrong field: {bench}")
    if _base_run_id("qwen35_2b_dolly_s42") != "qwen35_2b_dolly_base" or _base_run_id("qwen35_4b_dolly") != "qwen35_4b_dolly_base":
        raise SystemExit(f"_base_run_id {_base_run_id('qwen35_2b_dolly_s42')}")
    print("consolidate_results self-check ok")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default=str(ROOT / "results" / "metrics_summary.json"))
    parser.add_argument("--self-check", action="store_true")
    args = parser.parse_args(argv)
    if args.self_check:
        return self_check()

    import os

    os.chdir(ROOT)
    summary = build_summary()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
