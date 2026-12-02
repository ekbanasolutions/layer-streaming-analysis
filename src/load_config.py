from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "configs"
STUDY_ENV = "SOUP_STUDY"
ARMS = ("resident", "streamed")


def load_dotenv(path: Path | None = None) -> None:
    """Copy ``.env`` into the process environment. Existing variables win.

    Hugging Face reads ``HF_TOKEN`` from the environment. The train scripts
    source the same file in the shell so ``soup train`` sees it too. A
    missing file is ignored; an empty token is left for the caller to catch.
    """
    path = path or (ROOT / ".env")
    if not path.is_file():
        return
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export ") :]
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip("'").strip('"')
        if key:
            os.environ.setdefault(key, value)


def study_name(explicit: str | None = None) -> str:
    """Resolve which ``configs/<study>.yaml`` to use.

    ``explicit`` (a ``--study`` flag) wins. Otherwise ``SOUP_STUDY``, which the
    run scripts export once so every later ``uv run`` call in the same script
    picks up the same study without repeating it. Neither present lists what
    is on disk so the error is actionable instead of a bare ``KeyError``.
    """
    name = explicit or os.environ.get(STUDY_ENV)
    if name:
        return name
    available = sorted(p.stem for p in CONFIG_DIR.glob("*.yaml")) if CONFIG_DIR.is_dir() else []
    raise SystemExit(
        "no study selected: pass --study <name> or export SOUP_STUDY=<name>. "
        f"Available: {available or '(configs/ is empty)'}"
    )


def config_path(study: str | None = None) -> Path:
    """Path to the study's YAML file. Exits if it does not exist."""
    path = CONFIG_DIR / f"{study_name(study)}.yaml"
    if not path.is_file():
        raise SystemExit(f"missing study config: {path}")
    return path


def load_config(study: str | None = None) -> dict:
    """Read ``configs/<study>.yaml`` and fill in the names derived from the study id.

    A study file only authors ``model``, ``data``, ``training``, ``resident``,
    ``streamed``, and ``eval``. A few things must always match the study id so
    that two studies never collide in Soup's experiment tracker or on disk:
    ``name`` itself, the resident and streamed ``output``/``log`` paths
    (filled with ``setdefault`` so a study can still override them), and the
    whole ``results`` block (always overwritten — letting a study author this
    would let a typo point one study's results at another's). ``.env`` is
    loaded first so a later Hugging Face call in this process sees
    ``HF_TOKEN``.
    """
    load_dotenv()
    name = study_name(study)
    path = config_path(name)
    raw = yaml.safe_load(path.read_text())
    if not isinstance(raw, dict):
        raise SystemExit(f"{path} must be a YAML mapping")
    for arm in ARMS:
        if not isinstance(raw.get(arm), dict):
            raise SystemExit(f"{path} is missing a {arm}: section")
        raw[arm].setdefault("output", f"./output/{name}_{arm}")
        raw[arm].setdefault("log", f"results/{name}/{arm}.log")
    raw["name"] = name
    raw["results"] = {
        "dir": f"results/{name}",
        "weight_diff": f"results/{name}/weight_diff.json",
        "loss_diff": f"results/{name}/loss_diff.json",
        "eval_diff": f"results/{name}/eval_diff.json",
    }
    return raw


def run_name(config: dict, arm: str) -> str:
    """Experiment-tracker run id for ``arm`` (``resident`` or ``streamed``).

    This is passed as ``SOUP_MCP_RUN_ID`` before ``soup train``/``soup eval
    benchmark`` run, and Soup uses it verbatim as the row key in
    ``~/.soup/experiments.db`` — so it doubles as the lookup key our own diff
    tools use to read that same row back, with no rename step in between.
    """
    if arm not in ARMS:
        raise SystemExit(f"arm must be one of {ARMS}")
    return f"{config['name']}_{arm}"


def soup_document(config: dict, arm: str) -> dict:
    """Soup-shaped mapping for one arm, built from the shared sections plus that arm.

    ``seed`` is nested under ``training`` because that is where Soup's schema
    reads it. Stream-only keys are omitted on the resident arm: Soup rejects
    them when ``stream_layers`` is false. ``gpu.device`` is not a Soup field;
    the shell exports it as ``CUDA_VISIBLE_DEVICES`` instead.
    """
    if arm not in ARMS:
        raise SystemExit(f"arm must be one of {ARMS}")
    shared = config["training"]
    specific = config[arm]
    training = {
        "seed": shared["seed"],
        "epochs": shared["epochs"],
        "lr": shared["lr"],
        "batch_size": specific["batch_size"],
        "gradient_accumulation_steps": shared["gradient_accumulation_steps"],
        "gradient_checkpointing": shared["gradient_checkpointing"],
        "quantization": shared["quantization"],
        "stream_layers": specific["stream_layers"],
        "lora": shared["lora"],
    }
    if arm == "streamed":
        training["stream_source"] = specific["stream_source"]
        training["stream_buffers"] = specific["stream_buffers"]
    return {
        "base": config["model"]["base"],
        "task": config["model"]["task"],
        "data": {
            "train": config["data"]["train"],
            "format": config["data"]["format"],
            "chat_template": config["data"]["chat_template"],
            "val_split": config["data"]["val_split"],
            "max_length": config["data"]["max_length"],
        },
        "training": training,
        "output": specific["output"],
    }


def soup_yaml(config: dict, arm: str) -> str:
    """Serialize :func:`soup_document` to YAML text Soup can load."""
    return yaml.safe_dump(soup_document(config, arm), sort_keys=False)


def write_soup(arm: str, dest: Path, study: str | None = None) -> None:
    """Write the Soup config for ``arm`` to ``dest``."""
    dest.write_text(soup_yaml(load_config(study), arm))


def shell_exports(arm: str, study: str | None = None) -> str:
    """Shell ``export`` lines for one arm, including the chosen GPU.

    ``gpu.device`` becomes ``CUDA_VISIBLE_DEVICES``. Soup always uses
    whichever CUDA devices the process can see, and it has no config key
    for the index, so this export is what selects the card for train and
    for the benchmark that follows it.
    """
    config = load_config(study)
    values = {
        "CUDA_VISIBLE_DEVICES": config["gpu"]["device"],
        "SOUP_MCP_RUN_ID": run_name(config, arm),
        "ARM_OUTPUT": config[arm]["output"],
        "ARM_LOG": config[arm]["log"],
        "DATASET_ID": config["data"]["dataset_id"],
        "DATA_TRAIN": config["data"]["train"],
        "DATA_RAW": config["data"]["raw"],
        "RESULTS_DIR": config["results"]["dir"],
        "BENCHMARKS": config["eval"]["benchmarks"],
    }
    # Soup's schema has no trust_remote_code field (unknown keys fail to load).
    # The run scripts turn this export into --trust-remote-code.
    if config["model"].get("trust_remote_code"):
        values["TRUST_REMOTE_CODE"] = "1"
    return "\n".join(
        f"export {key}={shlex.quote(str(value))}" for key, value in values.items()
    )


def ensure_data(study: str | None = None) -> None:
    """Download Dolly and rewrite rows to Alpaca if ``data.train`` is missing.

    Soup's alpaca loader requires ``instruction`` and ``output``. Dolly's
    columns are ``instruction``, ``context``, and ``response``, so each row
    is remapped before training. A non-empty train file is left as it is.
    """
    config = load_config(study)
    train = ROOT / config["data"]["train"]
    if train.is_file() and train.stat().st_size > 0:
        return
    raw = ROOT / config["data"]["raw"]
    raw.parent.mkdir(parents=True, exist_ok=True)
    subprocess.check_call(
        [
            "soup",
            "data",
            "download",
            config["data"]["dataset_id"],
            "--output",
            str(raw),
        ]
    )
    kept = 0
    with raw.open() as inp, train.open("w") as out:
        for line in inp:
            row = json.loads(line)
            instruction = row.get("instruction") or ""
            context = row.get("context") or ""
            response = row.get("response") or row.get("output") or ""
            if not instruction or not response:
                continue
            json.dump(
                {"instruction": instruction, "input": context, "output": response},
                out,
            )
            out.write("\n")
            kept += 1
    raw.unlink(missing_ok=True)
    if kept == 0:
        raise SystemExit("dolly remap produced no rows")
    print(f"remapped {kept} rows")


def drop_overlong(study: str | None = None) -> None:
    """Remove rows whose assistant reply is gone after ``data.max_length``.

    Soup draws the validation split from this same file, so filtering it
    once covers both splits. The check is Soup's own: a row stays only when
    a non-masked label survives truncation. Short replies that still fit
    inside the window are kept.
    """
    from transformers import AutoTokenizer

    from soup_cli.data.chat_templates import apply_chat_template_override
    from soup_cli.data.formats import format_to_messages
    from soup_cli.data.loss_mask import (
        NoCausalLossTargetError,
        build_assistant_only_labels,
        ensure_causal_loss_target,
    )

    config = load_config(study)
    train = ROOT / config["data"]["train"]
    if not train.is_file():
        raise SystemExit(f"missing data: {train}")
    max_length = int(config["data"]["max_length"])
    # Cache hit stays local. A miss downloads the tokenizer; soup train fetches the weights.
    tokenizer = AutoTokenizer.from_pretrained(
        config["model"]["base"],
        trust_remote_code=bool(config["model"].get("trust_remote_code")),
    )
    apply_chat_template_override(tokenizer, config["data"]["chat_template"])

    kept_lines: list[str] = []
    dropped = 0
    for line in train.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        converted = format_to_messages(row, config["data"]["format"])
        if not converted:
            dropped += 1
            continue
        formatted = build_assistant_only_labels(
            converted["messages"], tokenizer, max_length=max_length
        )
        try:
            ensure_causal_loss_target(formatted["labels"], max_length=max_length)
        except NoCausalLossTargetError:
            dropped += 1
            continue
        kept_lines.append(line)
    if not kept_lines:
        raise SystemExit("every row was dropped")
    tmp = train.with_suffix(train.suffix + ".tmp")
    tmp.write_text("\n".join(kept_lines) + "\n")
    tmp.replace(train)
    print(f"kept {len(kept_lines)} rows, dropped {dropped} over max_length={max_length}")


def apply_resident_batch(study: str | None = None) -> str:
    """Make ``streamed.batch_size`` the same integer the resident arm uses.

    A concrete resident ``batch_size`` is copied as-is. ``auto`` is resolved
    from the resident log, because streaming rejects ``auto`` and Soup's probe
    sizes a resident model. The rewrite touches only that one line.
    """
    config = load_config(study)
    configured = config["resident"]["batch_size"]
    if configured != "auto":
        batch = str(configured)
    else:
        log_path = ROOT / config["resident"]["log"]
        if not log_path.is_file():
            raise SystemExit(
                f"{log_path} is missing. Run scripts/run_resident.sh first "
                "so both arms share its batch size."
            )
        log = re.sub(r"\x1b\[[0-9;]*m", "", log_path.read_text(errors="replace"))
        found = re.findall(r"Auto batch size:\s*(\d+)", log)
        if not found:
            raise SystemExit(f"{log_path} has no 'Auto batch size:' line")
        batch = found[-1]
    path = config_path(study)
    text = path.read_text()
    match = re.search(r"(?ms)^streamed:\n.*?(?=^[A-Za-z_]+:|\Z)", text)
    if match is None:
        raise SystemExit(f"{path} has no streamed: section")
    block = match.group(0)
    updated, n = re.subn(
        r"(?m)^(\s*batch_size:\s*)\S+",
        rf"\g<1>{batch}",
        block,
        count=1,
    )
    if n != 1:
        raise SystemExit(f"{path} streamed.batch_size line is missing")
    path.write_text(text[: match.start()] + updated + text[match.end() :])
    print(f"streamed batch_size={batch}")
    return batch


def main(argv: list[str] | None = None) -> int:
    """CLI for the train scripts: exports, Soup YAML, data, batch size.

    ``--study`` overrides ``SOUP_STUDY`` on every subcommand; the run scripts
    export the latter once instead of repeating the flag on each call.
    """
    study_parent = argparse.ArgumentParser(add_help=False)
    study_parent.add_argument("--study")

    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)

    env = sub.add_parser("env", parents=[study_parent])
    env.add_argument("arm", choices=ARMS)

    write = sub.add_parser("write-soup", parents=[study_parent])
    write.add_argument("arm", choices=ARMS)
    write.add_argument("--out", required=True)

    sub.add_parser("ensure-data", parents=[study_parent])
    sub.add_parser("drop-overlong", parents=[study_parent])
    sub.add_parser("apply-resident-batch", parents=[study_parent])

    args = parser.parse_args(argv)
    if args.cmd == "env":
        print(shell_exports(args.arm, args.study))
    elif args.cmd == "write-soup":
        write_soup(args.arm, Path(args.out), args.study)
    elif args.cmd == "ensure-data":
        ensure_data(args.study)
    elif args.cmd == "drop-overlong":
        drop_overlong(args.study)
    elif args.cmd == "apply-resident-batch":
        apply_resident_batch(args.study)
    return 0


if __name__ == "__main__":
    sys.exit(main())
