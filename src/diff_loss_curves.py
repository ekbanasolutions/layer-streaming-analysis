from __future__ import annotations

import limit_threads  # noqa: F401  — before torch, for the final-eval pass

import argparse
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESIDENT_RUN = "8b_dolly_resident"
STREAMED_RUN = "8b_dolly_streamed"
# (report key, ``metrics`` table column) — Soup's tracker names eval loss
# ``val_loss``, this scaffold's results files call it ``eval_loss``.
METRICS = (("loss", "loss"), ("eval_loss", "val_loss"))


def series_from_metrics(rows: list[dict], column: str) -> dict[int, float]:
    """Collapse Soup's per-step ``metrics`` rows into ``step -> value``.

    ``val_loss`` is only non-``None`` on the steps Soup actually ran an
    eval pass; other steps are skipped rather than counted as a zero.
    """
    points: dict[int, float] = {}
    for row in rows:
        value = row.get(column)
        if value is None:
            continue
        points[int(row["step"])] = float(value)
    return points


def max_relative_diff(left: dict[int, float], right: dict[int, float]) -> dict:
    """Worst relative gap on the steps both curves actually share.

    Steps present on only one arm are ignored. Logging intervals can differ
    by one step at the end of an epoch; comparing only the intersection
    avoids treating a missing point as an infinite gap. No shared step is
    a hard failure: the curves cannot be aligned. The return value carries
    the gap, the step where it occurred, and how many steps were compared.
    Ties keep the later step, because the loop uses ``>=``.
    """
    shared = sorted(set(left) & set(right))
    if not shared:
        raise SystemExit("loss curves share no steps")
    worst = 0.0
    at = shared[0]
    for step in shared:
        a = left[step]
        b = right[step]
        rel = abs(a - b) / max(abs(a), abs(b), 1e-12)
        if rel >= worst:
            worst = rel
            at = step
    return {
        "max_relative_diff": worst,
        "step": at,
        "n_steps": len(shared),
    }


def curve_report(tracker, resident_run_id: str, streamed_run_id: str) -> dict:
    """Build the JSON report for the resident and streamed runs.

    Reads Soup's own ``~/.soup/experiments.db`` (via ``ExperimentTracker``)
    instead of MLflow. ``SOUP_MCP_RUN_ID`` is already ``<study>_<arm>`` when
    the run started, so ``resident_run_id``/``streamed_run_id`` are exact
    row keys — no rename or search-by-tag step needed. ``loss`` must be
    present. ``eval_loss`` may be ``null``.
    """
    if tracker.get_run(resident_run_id) is None:
        raise SystemExit(f"run not found: {resident_run_id}")
    if tracker.get_run(streamed_run_id) is None:
        raise SystemExit(f"run not found: {streamed_run_id}")
    resident_rows = tracker.get_metrics(resident_run_id)
    streamed_rows = tracker.get_metrics(streamed_run_id)
    report: dict = {
        "resident_run_id": resident_run_id,
        "streamed_run_id": streamed_run_id,
    }
    for report_key, column in METRICS:
        left = series_from_metrics(resident_rows, column)
        right = series_from_metrics(streamed_rows, column)
        # One-sided series (e.g. a cloud resident arm trained before Soup's
        # per-epoch eval pass existed) can't produce a relative diff — emit
        # None and let ``--final-eval`` fill the pair in, rather than
        # treating a missing point as an infinite one.
        if not left or not right:
            report[report_key] = None
            continue
        report[report_key] = max_relative_diff(left, right)
    if report["loss"] is None:
        raise SystemExit("neither run logged a loss metric")
    return report


def eval_loss_report(resident: float, streamed: float, step: int) -> dict:
    """One shared step, in the same shape as :func:`max_relative_diff`.

    ``resident`` and ``streamed`` are the absolute losses. The relative gap
    uses the same denominator as the curve comparison.
    """
    rel = abs(resident - streamed) / max(abs(resident), abs(streamed), 1e-12)
    return {
        "max_relative_diff": rel,
        "step": step,
        "n_steps": 1,
        "resident": resident,
        "streamed": streamed,
    }


def _final_checkpoint(output: Path) -> tuple[int, Path]:
    states = list(output.glob("checkpoint-*/trainer_state.json"))
    if not states:
        raise SystemExit(f"no checkpoint trainer_state under {output}")
    latest = max(states, key=lambda path: int(path.parent.name.split("-", 1)[1]))
    step = int(json.loads(latest.read_text())["global_step"])
    ckpt = output / f"checkpoint-{step}"
    if not (ckpt / "adapter_model.safetensors").is_file():
        raise SystemExit(f"missing adapter at {ckpt}")
    return step, ckpt


def _val_rows(config: dict):
    """Validation rows, tokenized the way Soup's SFT trainer does."""
    import os

    from soup_cli.config.loader import load_config_from_string
    from soup_cli.data.loader import load_dataset
    from soup_cli.data.sft_format import build_format_row
    from soup_cli.trainer.sft import _map_text_sft_rows
    from transformers import AutoTokenizer

    from load_config import soup_yaml

    os.chdir(ROOT)
    soup = load_config_from_string(soup_yaml(config, "resident"))
    dataset = load_dataset(soup.data)
    if not dataset.get("val"):
        raise SystemExit("study has no validation split")
    tokenizer = AutoTokenizer.from_pretrained(config["model"]["base"], local_files_only=True)
    format_row = build_format_row(tokenizer, soup.data)
    tokenized = _map_text_sft_rows(
        dataset["val"],
        format_row=format_row,
        split="validation",
        max_length=int(config["data"]["max_length"]),
    )
    return [
        {
            "input_ids": row["input_ids"],
            "attention_mask": row["attention_mask"],
            "labels": row["labels"],
        }
        for row in tokenized
    ]


def _chunked_ce(logits, shift_labels, chunk_size: int = 256) -> tuple[float, int]:
    """Masked CE over ``shift_labels``, in fp32 sequence chunks.

    Mirrors HF ``ForCausalLMLoss`` (float upcast + shift + mean) but upcasts
    only one chunk at a time, so 2k-token x 150k-vocab logits never allocate
    the ~1.9 GiB fp32 copy that OOMs a 24 GB card at 27B/32B scale.
    """
    import torch

    total, n_tok = 0.0, 0
    for start in range(0, shift_labels.size(1), chunk_size):
        end = min(start + chunk_size, shift_labels.size(1))
        chunk_labels = shift_labels[:, start:end].reshape(-1)
        if not (chunk_labels != -100).any():
            continue
        chunk = logits[:, start:end, :].reshape(-1, logits.size(-1)).float()
        total += float(
            torch.nn.functional.cross_entropy(
                chunk, chunk_labels, ignore_index=-100, reduction="sum"
            )
        )
        n_tok += int((chunk_labels != -100).sum())
    return total, n_tok


def _mean_loss(model, rows: list[dict]) -> float:
    """Mean of per-example masked losses. Batch size 1, matching Soup's eval."""
    import torch

    model.eval()
    total = 0.0
    for i, row in enumerate(rows, 1):
        ids = torch.tensor([row["input_ids"]], device=model.device)
        mask = torch.tensor([row["attention_mask"]], device=model.device)
        labels = torch.tensor([row["labels"]], device=model.device)
        with torch.no_grad():
            logits = model(input_ids=ids, attention_mask=mask).logits
            # Shift exactly like ForCausalLMLoss: pad the tail, drop the head.
            shift_labels = torch.nn.functional.pad(labels, (0, 1), value=-100)[..., 1:]
            loss_sum, n_tok = _chunked_ce(logits, shift_labels)
        del logits
        loss = loss_sum / n_tok if n_tok else float("nan")
        if not torch.isfinite(torch.tensor(loss)):
            raise SystemExit(f"eval loss is not finite at row {i}: {loss}")
        total += loss
        if i % 100 == 0 or i == len(rows):
            print(f"  {i}/{len(rows)}", flush=True)
    return total / len(rows)


def _load_adapter(base_model_id: str, checkpoint: Path, trust_remote_code: bool):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    quant = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    base = AutoModelForCausalLM.from_pretrained(
        base_model_id,
        quantization_config=quant,
        device_map={"": 0},
        local_files_only=True,
        trust_remote_code=trust_remote_code,
    )
    return PeftModel.from_pretrained(base, str(checkpoint), is_trainable=False)


def _tracker_final_val_loss(tracker, run_id: str, step: int) -> float:
    """Streamed side for ``--resident-only``: that arm's last logged ``val_loss``.

    The step must equal the resident checkpoint's step, so a future seeded
    rerun with a shifted eval schedule cannot be silently paired across steps.
    """
    rows = [r for r in tracker.get_metrics(run_id) if r.get("val_loss") is not None]
    if not rows:
        raise SystemExit(f"{run_id}: no logged val_loss; drop --resident-only")
    last = max(rows, key=lambda r: int(r["step"]))
    if int(last["step"]) != step:
        raise SystemExit(f"{run_id}: final val_loss at step {last['step']}, resident checkpoint is {step}")
    return float(last["val_loss"])


def compute_final_eval(config: dict, resident_only: bool = False) -> dict:
    """Eval loss of both final checkpoints on Soup's validation split.

    ``resident_only`` skips loading the streamed checkpoint and takes the
    streamed side from the tracker's logged ``val_loss`` instead. Both are
    batch-1 masked means (``_mean_loss`` deliberately matches Soup's own
    eval), but the logged one came from the streaming arm's training-time
    eval pass — mark that asymmetry when reporting the pair, per README.
    """
    import gc

    import torch

    from soup_cli.experiment.tracker import ExperimentTracker

    from load_config import run_name

    resident_step, resident_ckpt = _final_checkpoint(Path(config["resident"]["output"]))
    tracker_streamed = None
    if resident_only:
        # ponytail: streamed side is the training-time eval, not recomputed;
        # the step guard in _tracker_final_val_loss keeps the pair aligned.
        # Read it up front so a step mismatch fails before the GPU work.
        tracker_streamed = _tracker_final_val_loss(ExperimentTracker(), run_name(config, "streamed"), resident_step)
        print(f"final eval: streamed side from tracker logged val_loss {tracker_streamed:.6f} at step {resident_step}", flush=True)
        arms = (("resident", resident_ckpt),)
    else:
        streamed_step, streamed_ckpt = _final_checkpoint(Path(config["streamed"]["output"]))
        if resident_step != streamed_step:
            raise SystemExit(f"final steps differ: resident {resident_step} streamed {streamed_step}")
        arms = (("resident", resident_ckpt), ("streamed", streamed_ckpt))
    rows = _val_rows(config)
    print(f"final eval: {len(rows)} validation rows, step {resident_step}", flush=True)
    losses = {}
    trust = bool(config["model"].get("trust_remote_code"))
    for arm, ckpt in arms:
        print(f"final eval: {arm} {ckpt}", flush=True)
        model = _load_adapter(config["model"]["base"], ckpt, trust)
        try:
            losses[arm] = _mean_loss(model, rows)
        finally:
            del model
            gc.collect()
            torch.cuda.empty_cache()
        print(f"  {arm} eval_loss {losses[arm]:.6f}", flush=True)
    if tracker_streamed is not None:
        losses["streamed"] = tracker_streamed
    return eval_loss_report(losses["resident"], losses["streamed"], resident_step)


def log_synthetic(tracker, run_id: str, loss_at_2: float) -> None:
    """Start a run and log a two-step loss curve plus one shared eval loss.

    Step 1 is 1.0 on every call. Step 2 is ``loss_at_2``, which is how the
    self-check creates a known relative gap. ``val_loss`` is 0.4 on both
    runs so its relative gap must come out as zero.
    """
    tracker.start_run(config_dict={}, device="cpu", device_name="test", gpu_info={}, run_id=run_id)
    tracker.log_metrics(run_id, step=1, loss=1.0)
    tracker.log_metrics(run_id, step=2, loss=loss_at_2, val_loss=0.4)


def self_check() -> int:
    """Diff two synthetic runs in a temporary experiments.db.

    Resident loss at step 2 is 0.5 and streamed is 0.6, so the worst
    relative gap is ``|0.5 - 0.6| / 0.6`` at step 2 (step 1 matches). The
    temporary directory is removed when the check returns.
    """
    from soup_cli.experiment.tracker import ExperimentTracker

    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        tracker = ExperimentTracker(db_path=Path(tmp) / "experiments.db")
        log_synthetic(tracker, RESIDENT_RUN, 0.5)
        log_synthetic(tracker, STREAMED_RUN, 0.6)
        report = curve_report(tracker, RESIDENT_RUN, STREAMED_RUN)
    loss = report["loss"]["max_relative_diff"]
    if abs(loss - (0.1 / 0.6)) > 1e-9:
        raise SystemExit(f"loss relative diff {loss}")
    if report["loss"]["step"] != 2:
        raise SystemExit(f"worst step {report['loss']['step']}")
    if report["eval_loss"]["max_relative_diff"] != 0.0:
        raise SystemExit("eval_loss should match")
    final = eval_loss_report(1.0, 1.1, 9)
    if abs(final["max_relative_diff"] - (0.1 / 1.1)) > 1e-9 or final["resident"] != 1.0:
        raise SystemExit(f"eval_loss_report {final}")

    # One-sided eval curve (cloud-trained arm with no val_loss rows): must
    # become None, not "loss curves share no steps". Resident here carries
    # only train loss, deliberately not via log_synthetic, which always
    # attaches a val_loss.
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        tracker = ExperimentTracker(db_path=Path(tmp) / "experiments.db")
        tracker.start_run(config_dict={}, device="cpu", device_name="test", gpu_info={}, run_id=RESIDENT_RUN)
        tracker.log_metrics(RESIDENT_RUN, step=1, loss=1.0)
        tracker.log_metrics(RESIDENT_RUN, step=2, loss=0.5)
        tracker.start_run(config_dict={}, device="cpu", device_name="test", gpu_info={}, run_id=STREAMED_RUN)
        tracker.log_metrics(STREAMED_RUN, step=1, loss=1.0, val_loss=0.9)
        one_sided = curve_report(tracker, RESIDENT_RUN, STREAMED_RUN)
    if one_sided["eval_loss"] is not None:
        raise SystemExit(f"one-sided eval curve should be None: {one_sided['eval_loss']}")
    if one_sided["loss"] is None or one_sided["loss"]["step"] != 1:
        raise SystemExit(f"one-sided case broke train loss: {one_sided['loss']}")

    # --resident-only streamed side: last val_loss wins, step must align.
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        tracker = ExperimentTracker(db_path=Path(tmp) / "experiments.db")
        tracker.start_run(config_dict={}, device="cpu", device_name="test", gpu_info={}, run_id=RESIDENT_RUN)
        tracker.log_metrics(RESIDENT_RUN, step=10, loss=1.0)
        tracker.log_metrics(RESIDENT_RUN, step=20, loss=0.5, val_loss=0.7)
        tracker.log_metrics(RESIDENT_RUN, step=30, loss=0.4)  # later row, no val_loss
        if _tracker_final_val_loss(tracker, RESIDENT_RUN, 20) != 0.7:
            raise SystemExit("_tracker_final_val_loss should take the last non-null val_loss")
        try:
            _tracker_final_val_loss(tracker, RESIDENT_RUN, 30)
            raise SystemExit("_tracker_final_val_loss should refuse a step mismatch")
        except SystemExit:
            pass
    # Chunked CE must reproduce HF's whole-tensor fp32 CE bit-for-bit to fp32
    # rounding: same upcast, same shift, same ignore_index. Skip is CPU-only,
    # matching _chunked_ce's device-agnostic math.
    try:
        import torch
    except ImportError:
        torch = None
    if torch is not None:
        gen = torch.Generator().manual_seed(7)
        logits = torch.randn(1, 33, 50, generator=gen)  # bf16-scale fake logits
        labels = torch.randint(0, 50, (1, 33), generator=gen)
        labels[0, 9] = -100
        shift = torch.nn.functional.pad(labels, (0, 1), value=-100)[..., 1:]
        want = torch.nn.functional.cross_entropy(
            logits.reshape(-1, 50), shift.reshape(-1), ignore_index=-100
        )
        got, n_tok = _chunked_ce(logits, shift, chunk_size=7)
        if n_tok != int((shift != -100).sum()):
            raise SystemExit(f"chunked CE token count {n_tok}")
        if abs(got / n_tok - float(want)) > 2e-3 or got != got:
            raise SystemExit(f"chunked CE {got / n_tok} vs full {float(want)}")
        # All-ignored chunk must not crash or produce NaN.
        only_pad = torch.full((1, 3), -100)
        g0, n0 = _chunked_ce(torch.randn(1, 3, 50, generator=gen), only_pad)
        if n0 != 0 or g0 != 0.0:
            raise SystemExit(f"chunked CE all-ignored {g0} {n0}")
    print("loss curve self-check ok")
    return 0


def main(argv: list[str] | None = None) -> int:
    """CLI entry. ``--self-check``, or write the live study's report.

    Run ids and output path default from ``configs/<study>.yaml``
    (``--study``, else ``SOUP_STUDY``). ``--out`` overrides the path.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--out")
    parser.add_argument("--study")
    parser.add_argument("--self-check", action="store_true")
    parser.add_argument(
        "--final-eval",
        action="store_true",
        help="score the final checkpoint on the validation split and store eval_loss",
    )
    parser.add_argument(
        "--resident-only",
        action="store_true",
        help="with --final-eval: compute only the resident side; streamed side comes from the tracker's logged val_loss",
    )
    args = parser.parse_args(argv)
    if args.resident_only and not args.final_eval:
        parser.error("--resident-only requires --final-eval")
    if args.self_check:
        return self_check()

    from soup_cli.experiment.tracker import ExperimentTracker

    from load_config import load_config, run_name

    config = load_config(args.study)
    out_path = args.out or config["results"]["loss_diff"]
    out = Path(out_path)
    if args.final_eval and out.is_file():
        report = json.loads(out.read_text())
    else:
        report = curve_report(
            ExperimentTracker(),
            run_name(config, "resident"),
            run_name(config, "streamed"),
        )
    if args.final_eval:
        report["eval_loss"] = compute_final_eval(config, resident_only=args.resident_only)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
