"""NF4 benchmark eval that writes Soup's ``eval_results`` table.

``soup eval benchmark`` has no quantization flag, so lm-eval loads the base
in bf16. A 14B model does not fit on a 24GB card that way, and Transformers
5 rejects the old ``load_in_4bit=True`` shortcut. This loads NF4 the same
way training does, then calls ``ExperimentTracker.save_eval_result`` so
``soup runs show`` and ``diff_benchmarks.py`` see the row.
"""

from __future__ import annotations

import limit_threads  # noqa: F401  — before numpy/torch

import argparse
import json
import os
import re
import sys
from pathlib import Path

from diff_benchmarks import primary_metric
from load_config import ARMS, load_config, run_name

_TABLE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def bench_payload(results: dict, name: str) -> tuple[dict, float]:
    """Metrics dict and the scalar Soup should store for one benchmark.

    # ponytail: mmlu is an lm-eval group, so its aggregate is under ``groups``
    # while gsm8k is under ``results``. One lookup covers both.
    """
    details = (results.get("results") or {}).get(name) or (results.get("groups") or {}).get(name)
    if not isinstance(details, dict) or not details:
        raise SystemExit(f"lm-eval returned no metrics for {name}")
    _key, score = primary_metric(details)
    return details, score


def limited_run_id(run_id: str, limit: int | None) -> str:
    """Keep a short GSM8K trace off the full-test id.

    ``<study>_base`` is what the summary reads. A limited run must not reuse it,
    or the 50-item score becomes the newest base row.
    """
    if limit is None:
        return run_id
    return f"{run_id}_gsm{limit}"


def _flat_text(value) -> str:
    while isinstance(value, list):
        if not value:
            return ""
        value = value[0]
    return "" if value is None else str(value)


def gsm_sample_rows(samples: list[dict], n_tokens) -> list[dict]:
    """One row per GSM8K doc: prompt, generation, and why the string stopped.

    lm-eval logs one entry per filter, so strict-match and flexible-extract
    land on the same doc. Stop strings are stripped before the text is scored,
    so a generation at the 256-token cap is the cutoff case.
    """
    by: dict[int, dict] = {}
    for ex in samples:
        doc_id = int(ex["doc_id"])
        row = by.get(doc_id)
        if row is None:
            args = (ex.get("arguments") or [("", {})])[0]
            prompt = args[0] if isinstance(args, (list, tuple)) else args
            generation = _flat_text(ex.get("resps"))
            target = _flat_text(ex.get("target"))
            gold = re.search(r"####\s*(-?[0-9][0-9,]*(?:\.[0-9]+)?)", target)
            row = {
                "doc_id": doc_id,
                "question": (ex.get("doc") or {}).get("question"),
                "prompt": prompt,
                "generation": generation,
                "new_tokens": int(n_tokens(generation)),
                "gold": target,
                "gold_number": gold.group(1) if gold else None,
                "has_think_open": "<think>" in generation,
                "has_think_close": "</think>" in generation,
                "has_hash_answer": "####" in generation,
            }
            row["hit_token_cap"] = row["new_tokens"] >= 248
            by[doc_id] = row
        filt = ex.get("filter")
        if filt:
            row[filt.replace("-", "_")] = ex.get("exact_match")
    if not by:
        raise SystemExit("lm-eval returned no gsm8k samples")
    return [by[doc_id] for doc_id in sorted(by)]


def eval_target(config: dict, arm: str | None, base: bool) -> tuple[str, str, int]:
    """Run id, tracker model path, and batch size.

    # ponytail: one base score for both arms. The pretrained weights do not
    # depend on resident vs streamed, so a second load would duplicate the row.
    """
    if base:
        return f"{config['name']}_base", config["model"]["base"], int(config["resident"]["batch_size"])
    if arm not in ARMS:
        raise SystemExit("pass --arm resident or --arm streamed, or --base")
    return run_name(config, arm), config[arm]["output"], int(config[arm]["batch_size"])


def eval_arm(arm: str | None, study: str | None = None, *, base: bool = False, limit: int | None = None) -> None:
    """Load the study arm in NF4, run its benchmarks, write Soup's tracker."""
    config = load_config(study)
    if config["training"].get("quantization") != "4bit":
        raise SystemExit("eval_benchmark only loads NF4; study quantization is not 4bit")
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", str(config["gpu"]["device"]))

    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    import lm_eval
    from lm_eval.models.huggingface import HFLM
    from soup_cli.experiment.tracker import ExperimentTracker
    from soup_cli.utils.gpu import get_compute_dtype

    base_id = config["model"]["base"]
    trust = bool(config["model"].get("trust_remote_code"))
    run_id, model_path, batch = eval_target(config, arm, base)
    run_id = limited_run_id(run_id, limit)
    benchmarks = [part.strip() for part in config["eval"]["benchmarks"].split(",") if part.strip()]
    if limit is not None:
        # The drop under investigation is generative GSM8K. MMLU does not produce text.
        benchmarks = ["gsm8k"]

    model = AutoModelForCausalLM.from_pretrained(
        base_id,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=get_compute_dtype(),
            bnb_4bit_use_double_quant=config["training"].get("bnb_4bit_use_double_quant") is not False,
        ),
        device_map={"": "cuda"},
        trust_remote_code=trust,
    )
    if not base:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, model_path)
    lm = HFLM(
        pretrained=model,
        tokenizer=base_id,
        batch_size=batch,
        trust_remote_code=trust,
    )
    results = lm_eval.simple_evaluate(
        model=lm,
        tasks=benchmarks,
        batch_size=batch,
        limit=limit,
        log_samples=limit is not None,
    )
    tracker = ExperimentTracker()
    for name in benchmarks:
        details, score = bench_payload(results, name)
        tracker.save_eval_result(
            model_path=model_path,
            benchmark=name,
            score=score,
            details=details,
            run_id=run_id,
        )
        print(f"{run_id} {name} {score}")
    dest = Path(model_path) if not base and limit is None else Path("output") / run_id
    if limit is not None:
        rows = gsm_sample_rows(
            (results.get("samples") or {}).get("gsm8k") or [],
            lambda text: len(lm.tokenizer(text, add_special_tokens=False)["input_ids"]),
        )
        dest.mkdir(parents=True, exist_ok=True)
        samples_path = dest / "gsm8k_samples.json"
        samples_path.write_text(
            json.dumps(
                {
                    "run_id": run_id,
                    "task": "gsm8k",
                    "limit": limit,
                    "which": "first N test items, same order lm-eval uses",
                    "max_gen_toks": 256,
                    "rows": rows,
                },
                indent=2,
            )
            + "\n"
        )
        print(f"wrote {samples_path} ({len(rows)} rows)")
    log = None if base else Path(config[arm]["log"])
    export_soup_run(tracker, run_id, dest, log)


def soup_snapshot(tracker, run_id: str) -> dict:
    """Every tracker table row for ``run_id``.

    Selects each table that has a ``run_id`` column, so a later table is
    included without a second writer. ``details_json`` stays the raw string.
    """
    conn = tracker._get_conn()
    names = [
        row[0]
        for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'"
        )
    ]
    payload: dict = {}
    for name in names:
        if not _TABLE.fullmatch(name):
            continue
        columns = [row[1] for row in conn.execute(f"PRAGMA table_info({name})")]
        if "run_id" not in columns:
            continue
        rows = conn.execute(
            f"SELECT * FROM {name} WHERE run_id = ? ORDER BY rowid",
            (run_id,),
        ).fetchall()
        payload[name] = [dict(row) for row in rows]
    # ponytail: a --base id never has a runs row. eval_results is enough to
    # carry the score home; a training export still needs its runs row.
    if not payload.get("runs") and not payload.get("eval_results"):
        raise SystemExit(f"{run_id} has no runs or eval_results row to export")
    return payload


def export_soup_run(tracker, run_id: str, dest: Path, log_path: Path | None = None) -> Path:
    """Write the tracker snapshot, and the train log, into the arm directory."""
    dest.mkdir(parents=True, exist_ok=True)
    out = dest / "soup_run.json"
    out.write_text(json.dumps(soup_snapshot(tracker, run_id), indent=2, default=str) + "\n")
    if log_path is not None and log_path.is_file():
        target = dest / log_path.name
        if target.resolve() != log_path.resolve():
            target.write_bytes(log_path.read_bytes())
    print(f"wrote {out}")
    return out


def self_check() -> None:
    """Score extraction only. Does not load a model or touch the tracker."""
    details, score = bench_payload(
        {"results": {}, "groups": {"mmlu": {"acc,none": 0.5, "sample_len": 10}}},
        "mmlu",
    )
    assert score == 0.5 and details["acc,none"] == 0.5
    _details, score = bench_payload(
        {"results": {"gsm8k": {"exact_match,strict-match": 0.25, "sample_len": 1319}}},
        "gsm8k",
    )
    assert score == 0.25
    config = {
        "name": "s",
        "model": {"base": "hub/id"},
        "resident": {"batch_size": 1, "output": "out/r"},
    }
    assert eval_target(config, None, True) == ("s_base", "hub/id", 1)
    assert eval_target(config, "resident", False) == ("s_resident", "out/r", 1)
    assert limited_run_id("s_base", None) == "s_base"
    assert limited_run_id("s_base", 50) == "s_base_gsm50"
    rows = gsm_sample_rows(
        [
            {
                "doc_id": 3,
                "doc": {"question": "Q"},
                "target": "calc\n#### 5",
                "arguments": [("Question: Q\nAnswer:", {"until": ["Question:"]})],
                "resps": [["<think>\n" + ("1 " * 300)]],
                "filter": "strict-match",
                "exact_match": 0,
            },
            {
                "doc_id": 3,
                "doc": {"question": "Q"},
                "target": "calc\n#### 5",
                "arguments": [("Question: Q\nAnswer:", {})],
                "resps": [["<think>\n" + ("1 " * 300)]],
                "filter": "flexible-extract",
                "exact_match": 1,
            },
        ],
        lambda text: 256 if "<think>" in text else 4,
    )
    assert len(rows) == 1 and rows[0]["gold_number"] == "5"
    assert rows[0]["strict_match"] == 0 and rows[0]["flexible_extract"] == 1
    assert rows[0]["hit_token_cap"] and rows[0]["has_think_open"] and not rows[0]["has_think_close"]
    import tempfile

    from soup_cli.experiment.tracker import ExperimentTracker

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        tracker = ExperimentTracker(db_path=root / "experiments.db")
        run_id = tracker.start_run({"base": "hub/id", "task": "sft"}, "cuda", "gpu", {})
        tracker.log_metrics(run_id, step=1, loss=1.2, val_loss=1.1, gpu_mem="1.0/24.0 GB")
        tracker.finish_run(run_id, 1.2, 1.0, 1, 10.0, "out/r")
        tracker.save_eval_result("out/r", "gsm8k", 0.25, {"exact_match,strict-match": 0.25}, run_id=run_id)
        log = root / "resident.log"
        log.write_text("gpu peak\n")
        dest = root / "out"
        export_soup_run(tracker, run_id, dest, log)
        saved = json.loads((dest / "soup_run.json").read_text())
        assert saved["runs"][0]["final_loss"] == 1.0
        assert saved["metrics"][0]["val_loss"] == 1.1
        assert saved["metrics"][0]["gpu_mem"] == "1.0/24.0 GB"
        assert "exact_match,strict-match" in saved["eval_results"][0]["details_json"]
        assert (dest / "resident.log").read_text() == "gpu peak\n"
        base_id = "s_base"
        tracker.save_eval_result("hub/id", "mmlu", 0.5, {"acc,none": 0.5}, run_id=base_id)
        export_soup_run(tracker, base_id, root / "base")
        base_saved = json.loads((root / "base" / "soup_run.json").read_text())
        assert not base_saved.get("runs")
        assert base_saved["eval_results"][0]["run_id"] == base_id
        assert "acc,none" in base_saved["eval_results"][0]["details_json"]
    print("eval_benchmark self-check ok")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--study")
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--base", action="store_true", help="score the pretrained checkpoint, no adapter")
    parser.add_argument(
        "--limit",
        type=int,
        help="first N GSM8K test items only; writes <run>_gsmN and does not touch the full-test row",
    )
    parser.add_argument("--self-check", action="store_true")
    args = parser.parse_args(argv)
    if args.self_check:
        self_check()
        return 0
    if args.base and args.arm:
        raise SystemExit("--base scores the pretrained checkpoint; drop --arm")
    if not args.base and not args.arm:
        raise SystemExit("pass --arm resident or --arm streamed, or --base")
    if args.limit is not None and args.limit < 1:
        raise SystemExit("--limit must be a positive number of GSM8K items")
    eval_arm(args.arm, args.study, base=args.base, limit=args.limit)
    return 0


if __name__ == "__main__":
    sys.exit(main())
