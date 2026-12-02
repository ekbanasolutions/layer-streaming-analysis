"""Render ``results/metrics_summary.json`` (from ``consolidate_results.py``) as
``results/metrics_summary.md`` — the same comparison tables, as a file instead
of a one-off chat reply.

Pure formatting: reads the JSON, writes markdown, no DB/model/GPU access.
Re-run ``consolidate_results.py`` first if the JSON is stale.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_IN = ROOT / "results" / "metrics_summary.json"
DEFAULT_OUT = ROOT / "results" / "metrics_summary.md"


def _complete(studies: dict) -> dict:
    return {
        name: s
        for name, s in studies.items()
        if s["status"] == "complete (both arms)" and name != "8b_dolly"
    }


def _primary(studies: dict) -> dict:
    """Within-seed tables. Seed-42 reruns are reported only in the replication section."""
    return {name: s for name, s in studies.items() if s.get("seed") != 42}


def _num(value, nd: int = 4) -> str:
    return "—" if value is None else f"{value:.{nd}f}"


def _row(cells: list[str]) -> str:
    # ponytail: escape literal "|" so a stray one in cell content (a header
    # label, a tensor/model name) can never silently turn into an extra
    # column instead of a table-rendering break.
    return "| " + " | ".join(c.replace("|", "\\|") for c in cells) + " |"


def render_efficiency(studies: dict) -> str:
    lines = [
        "## Efficiency (wall-clock + peak VRAM)",
        "",
        _row(
            [
                "Study",
                "Model",
                "Resident (s)",
                "Streamed (s)",
                "Wallclock x",
                "Resident peak VRAM (GB)",
                "Streamed peak VRAM (GB)",
                "Peak VRAM x",
            ]
        ),
        _row(["---"] * 8),
    ]
    for name, s in sorted(studies.items()):
        eff = s.get("efficiency")
        if not eff:
            continue
        r, st = eff.get("resident") or {}, eff.get("streamed") or {}
        lines.append(
            _row(
                [
                    f"`{name}`",
                    s["model"],
                    _num(r.get("duration_secs"), 0),
                    _num(st.get("duration_secs"), 0),
                    (
                        _num(eff.get("streamed_over_resident_wallclock"), 2)
                        + "x"
                        if eff.get("streamed_over_resident_wallclock")
                        else "—"
                    ),
                    _num(r.get("peak_vram_gb"), 1),
                    _num(st.get("peak_vram_gb"), 1),
                    (
                        _num(eff.get("streamed_over_resident_peak_vram"), 2)
                        + "x"
                        if eff.get("streamed_over_resident_peak_vram")
                        else "—"
                    ),
                ]
            )
        )
    return "\n".join(lines)


def render_benchmarks(studies: dict) -> str:
    names = sorted(
        {
            b
            for s in studies.values()
            for b in (s.get("benchmark_parity") or {})
        }
    )
    header = ["Study"]
    for b in names:
        header += [f"{b} base", f"{b} resident", f"{b} streamed", f"{b} diff"]
    lines = [
        "## Downstream benchmark parity",
        "",
        _row(header),
        _row(["---"] * len(header)),
    ]
    for name, s in sorted(studies.items()):
        bench = s.get("benchmark_parity") or {}
        cells = [f"`{name}`"]
        for b in names:
            row = bench.get(b)
            cells += [
                _num(row.get("base") if row else None),
                _num(row.get("resident") if row else None),
                _num(row.get("streamed") if row else None),
                _num(row.get("diff") if row else None),
            ]
        lines.append(_row(cells))
    return "\n".join(lines)


def render_loss(studies: dict) -> str:
    lines = [
        "## Training-trajectory parity (loss curves)",
        "",
        _row(
            [
                "Study",
                "Max train-loss rel. diff",
                "at train step",
                "Final eval-loss rel. diff",
            ]
        ),
        _row(["---"] * 4),
    ]
    for name, s in sorted(studies.items()):
        lp = s.get("loss_parity")
        train = (lp or {}).get("train_loss")
        ev = (lp or {}).get("eval_loss")
        lines.append(
            _row(
                [
                    f"`{name}`",
                    _num(train.get("max_relative_diff")) if train else "—",
                    str(train.get("step")) if train else "—",
                    _num(ev.get("max_relative_diff"), 6) if ev else "—",
                ]
            )
        )
    return "\n".join(lines)


def render_seed_pairs(studies: dict) -> str:
    """Models trained at more than one seed. One row per completed study.

    Columns are the ones that move with the seed, or that show the
    resident-vs-streamed gap is smaller than that move: both GSM8K arms and
    their diff, both MMLU arms and their diff, and the final eval-loss relative
    diff. Empty when every model has a single seed.
    """
    by_model: dict[str, list[tuple[str, dict]]] = {}
    for name, study in studies.items():
        if study.get("seed") is None:
            continue
        by_model.setdefault(study["model"], []).append((name, study))
    groups = [
        rows
        for rows in by_model.values()
        if len({row[1]["seed"] for row in rows}) > 1
    ]
    if not groups:
        return ""
    lines = [
        "## Replication across training seeds",
        "",
        _row(
            [
                "Study",
                "Seed",
                "gsm8k resident",
                "gsm8k streamed",
                "gsm8k diff",
                "mmlu resident",
                "mmlu streamed",
                "mmlu diff",
                "Final eval-loss rel. diff",
            ]
        ),
        _row(["---"] * 9),
    ]
    for rows in sorted(groups, key=lambda group: group[0][1]["model"]):
        for name, study in sorted(rows, key=lambda row: (row[1]["seed"], row[0])):
            bench = study.get("benchmark_parity") or {}
            gsm = bench.get("gsm8k") or {}
            mmlu = bench.get("mmlu") or {}
            ev = ((study.get("loss_parity") or {}).get("eval_loss")) or {}
            lines.append(
                _row(
                    [
                        f"`{name}`",
                        str(study["seed"]),
                        _num(gsm.get("resident")),
                        _num(gsm.get("streamed")),
                        _num(gsm.get("diff")),
                        _num(mmlu.get("resident")),
                        _num(mmlu.get("streamed")),
                        _num(mmlu.get("diff")),
                        _num(ev.get("max_relative_diff"), 6),
                    ]
                )
            )
    return "\n".join(lines)


def render_weight_space(studies: dict) -> str:
    lines = [
        "## Weight-space equivalence (merged \u0394W, per-module means)",
        "",
        _row(
            [
                "Study",
                "Modules",
                "Cosine sim.",
                "Static CKA",
                "Dynamic CKA",
                "Retrieval@5",
            ]
        ),
        _row(["---"] * 6),
    ]
    for name, s in sorted(studies.items()):
        ws = s.get("weight_space")
        if not ws:
            lines.append(_row([f"`{name}`"] + ["—"] * 5))
            continue
        lines.append(
            _row(
                [
                    f"`{name}`",
                    str(ws["n_modules"]),
                    _num(ws["cosine_similarity_mean"]),
                    _num(ws["static_cka_mean"]),
                    _num(ws["dynamic_cka_mean"], 5),
                    _num(ws["retrieval_at_5_mean"]),
                ]
            )
        )
    return "\n".join(lines)


def render_mechanism_gate(studies: dict) -> str:
    lines = [
        "## Bit-exactness \u2014 mechanism-level probe (`exactness_gate.py`, fresh randomized-adapter build)",
        "",
        _row(
            [
                "Study",
                "Status",
                "Gate A max abs logit diff",
                "Gate B worst LoRA grad diff",
                "5-step loss curve max rel. diff",
                "Self-repeat (sanity)",
            ]
        ),
        _row(["---"] * 6),
    ]
    for name, s in sorted(studies.items()):
        gate = s.get("mechanism_exactness_gate")
        if not gate:
            lines.append(_row([f"`{name}`"] + ["— (not run)"] * 5))
            continue
        lines.append(
            _row(
                [
                    f"`{name}`",
                    f"**{gate['status']}**",
                    _num(gate["gate_a_forward_logits_max_abs"]),
                    _num(gate["gate_b_worst_lora_grad_diff"]),
                    _num(gate["loss_curve_max_rel_diff"]),
                    (
                        _num(gate["streamed_self_repeat_max_abs"]) + " \u2713"
                        if gate["streamed_self_repeat_max_abs"] == 0.0
                        else _num(gate["streamed_self_repeat_max_abs"])
                    ),
                ]
            )
        )
    return "\n".join(lines)


def render_checkpoint_gate(studies: dict) -> str:
    lines = [
        "## Bit-exactness \u2014 real trained checkpoints (`checkpoint_exactness.py`)",
        "",
        _row(
            [
                "Study",
                "Checkpoint step",
                "Logits `torch.equal`",
                "Max abs \u0394 logit",
                "Worst LoRA grad diff",
                "Worst tensor",
                "Status",
            ]
        ),
        _row(["---"] * 7),
    ]
    for name, s in sorted(studies.items()):
        ckpt = s.get("checkpoint_exactness")
        if not ckpt:
            lines.append(_row([f"`{name}`"] + ["— (not run)"] * 6))
            continue
        steps = sorted(int(step) for step in ckpt["checkpoints"])
        final = max(steps) if steps else None
        for step in steps:
            c = ckpt["checkpoints"][str(step)]
            label = f"{step} (final)" if step == final else str(step)
            lines.append(
                _row(
                    [
                        f"`{name}`",
                        label,
                        str(c["gate_a_forward_logits"]["torch_equal"]),
                        _num(c["gate_a_forward_logits"]["max_abs"]),
                        _num(c["gate_b_lora_grad"]["worst_grad_diff"]),
                        f"`{c['gate_b_lora_grad']['worst_name'].split('.', 3)[-1]}`",
                        f"**{c['status']}**",
                    ]
                )
            )
    return "\n".join(lines)


def render(summary: dict) -> str:
    studies = summary["studies"]
    complete = _complete(studies)
    primary = _primary(complete)
    parts = [
        render_efficiency(primary),
        render_benchmarks(primary),
        render_loss(primary),
        render_seed_pairs(complete),
        render_weight_space(primary),
        render_mechanism_gate(primary),
        render_checkpoint_gate(primary),
    ]
    sections = [
        "# Metrics summary",
        "",
        f"Generated from `{summary.get('generated_from', 'results/metrics_summary.json')}`. "
        "Do not hand-edit — re-run `src/consolidate_results.py` then `src/render_metrics_md.py`.",
        "",
    ]
    for part in parts:
        if part:
            sections += [part, ""]
    return "\n".join(sections)


def self_check() -> int:
    """Pure formatting, on a minimal two-study synthetic summary."""
    summary = {
        "generated_from": "test",
        "studies": {
            "a": {
                "model": "m",
                "status": "complete (both arms)",
                "efficiency": {
                    "resident": {"duration_secs": 10.0, "peak_vram_gb": 10.0},
                    "streamed": {"duration_secs": 20.0, "peak_vram_gb": 5.0},
                    "streamed_over_resident_wallclock": 2.0,
                    "streamed_over_resident_peak_vram": 0.5,
                },
                "benchmark_parity": {
                    "mmlu": {
                        "base": 0.4,
                        "resident": 0.6,
                        "streamed": 0.59,
                        "diff": 0.01,
                    }
                },
                "loss_parity": {
                    "train_loss": {"max_relative_diff": 0.01, "step": 5},
                    "eval_loss": {
                        "max_relative_diff": 0.001,
                        "step": 9,
                        "resident": 1.25,
                        "streamed": 1.26,
                    },
                },
                "weight_space": {
                    "n_modules": 4,
                    "cosine_similarity_mean": 0.5,
                    "relative_diff_mean": 1.0,
                    "static_cka_mean": 0.9,
                    "dynamic_cka_mean": 0.99,
                    "retrieval_at_5_mean": 0.1,
                },
                "mechanism_exactness_gate": None,
                "checkpoint_exactness": {
                    "available_checkpoint_steps": [10],
                    "checkpoints": {
                        "10": {
                            "gate_a_forward_logits": {
                                "torch_equal": False,
                                "max_abs": 1.0,
                            },
                            "gate_b_lora_grad": {
                                "worst_grad_diff": 0.1,
                                "worst_name": "x.y.z.lora_B",
                            },
                            "status": "FAIL",
                        }
                    },
                },
            },
            "b": {"model": "m2", "status": "not started"},
        },
    }
    summary["studies"]["a"]["seed"] = 1234
    pair = json.loads(json.dumps(summary["studies"]["a"]))
    pair["seed"] = 42
    summary["studies"]["a_s42"] = pair
    summary["studies"]["8b_dolly"] = summary["studies"]["a"]
    out = render(summary)
    for needed in ("`a`", "`a_s42`", "Replication across training seeds", "0.5000", "FAIL", "0.001000", "0.4000"):
        if needed not in out:
            raise SystemExit(
                f"render_metrics_md self-check: missing {needed!r} in output"
            )
    loss_header = next(line for line in out.splitlines() if "Max train-loss" in line)
    if loss_header.count("at train step") != 1 or " | 9 | " in out or "Final eval loss" in loss_header:
        raise SystemExit(f"eval step column leaked: {loss_header}")
    weight_header = next(line for line in out.splitlines() if "Cosine sim." in line)
    if "Relative diff" in weight_header:
        raise SystemExit(f"relative diff column leaked: {weight_header}")
    for part in out.split("## "):
        if part.startswith("Replication across training seeds"):
            if "`a_s42`" not in part:
                raise SystemExit("seed-42 study missing from the replication section")
        elif "`a_s42`" in part:
            raise SystemExit("seed-42 study leaked into a within-seed table")
    for dropped in ("`b`", "`8b_dolly`", "m2", "not started", "Incomplete"):
        if dropped in out:
            raise SystemExit(
                f"render_metrics_md self-check: incomplete study leaked into output via {dropped!r}"
            )
    print("render_metrics_md self-check ok")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--in", dest="in_path", default=str(DEFAULT_IN))
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--self-check", action="store_true")
    args = parser.parse_args(argv)
    if args.self_check:
        return self_check()

    in_path = Path(args.in_path)
    if not in_path.is_file():
        raise SystemExit(
            f"missing {in_path} — run src/consolidate_results.py first"
        )
    summary = json.loads(in_path.read_text())
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render(summary))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
