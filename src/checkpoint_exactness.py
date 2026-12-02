"""Bit-exactness of the *real* trained checkpoints, resident vs streamed.

``exactness_gate.py`` answers a mechanism question: with both arms forced
onto an identical randomized adapter, does one forward/backward step agree?
It never loads the study's actual trained weights. This script answers the
weight-level question instead: load the same checkpoint step's real adapter
from each arm onto a fresh NF4 base, run the same probe prompts through
both, and diff forward logits (Gate A) and LoRA gradients (Gate B) the same
way ``exactness_gate.py`` does, but on production artifacts.

Every study only checkpoints at steps 10000, 10100, and the final step
(10113-10119 depending on model) — there is no step-100 checkpoint, so
"after 100 steps" from the research plan cannot be answered from existing
artifacts. ``--steps`` takes whatever checkpoint directories exist; this
script does not train anything or create new checkpoints.

# ponytail: five fixed preflight prompts via per-prompt forward/backward
# (no padding, no Soup collator) — plenty to detect "are these bit-equal",
# not meant as a loss-quality probe. Upgrade path: route through the same
# tokenized Dolly batch the exactness_gate probe uses if finer-grained
# per-token stats are ever needed.
"""

from __future__ import annotations

import limit_threads  # noqa: F401  — before numpy/torch

import argparse
import gc
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

from diff_adapters import _prompt_texts  # noqa: E402
from exactness_gate import worst_grad_diff  # noqa: E402
from preflight_gate import dead_lora_grads, max_abs  # noqa: E402


def available_checkpoints(resident_dir: str, streamed_dir: str) -> list[int]:
    """Checkpoint steps present under both arms' output dirs, ascending."""
    resident_steps = {
        int(p.name.split("-", 1)[1])
        for p in Path(resident_dir).glob("checkpoint-*")
        if p.name.split("-", 1)[1].isdigit()
    }
    streamed_steps = {
        int(p.name.split("-", 1)[1])
        for p in Path(streamed_dir).glob("checkpoint-*")
        if p.name.split("-", 1)[1].isdigit()
    }
    return sorted(resident_steps & streamed_steps)


def _encode_prompts(tokenizer, chat_template: str | None, prompts_path: Path, n: int, max_length: int):
    from soup_cli.data.chat_templates import apply_chat_template_override

    apply_chat_template_override(tokenizer, chat_template)
    encoded = []
    for text in _prompt_texts(prompts_path, n):
        ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": text}], add_generation_prompt=True, return_tensors="pt"
        )
        if not hasattr(ids, "shape"):
            ids = ids["input_ids"]
        encoded.append(ids[:, :max_length])
    return encoded


def load_checkpoint_arm(base_model_id: str, checkpoint_dir: str, trust_remote_code: bool):
    """Fresh NF4 base + the real trained adapter from one checkpoint dir.

    ``is_trainable=True`` is required or PEFT loads ``lora_`` params with
    ``requires_grad=False`` and the backward gate silently reports every
    gradient as dead.
    """
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    quant = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16
    )
    base = AutoModelForCausalLM.from_pretrained(
        base_model_id,
        quantization_config=quant,
        device_map={"": 0},
        local_files_only=True,
        trust_remote_code=trust_remote_code,
    )
    return PeftModel.from_pretrained(base, checkpoint_dir, is_trainable=True)


def capture_arm(model, encoded: list) -> tuple:
    """Eval-mode forward logits (concatenated over prompts) + train-mode LoRA grads.

    Mirrors ``preflight_gate.forward_logits``/``backward_lora_grads``, but
    per-prompt (no padding/collator) and with a plain shifted-LM loss
    (``labels=input_ids``) standing in for Soup's assistant-masked SFT loss
    — unmasked, but identical and deterministic across both arms, which is
    all a bit-exactness diff needs.
    """
    import torch

    model.eval()
    logits_chunks = []
    with torch.no_grad():
        for ids in encoded:
            out = model(input_ids=ids.to(model.device))
            logits_chunks.append(out.logits.detach().float().cpu())
    logits = torch.cat([c.reshape(-1, c.shape[-1]) for c in logits_chunks], dim=0)

    model.train()
    model.zero_grad(set_to_none=True)
    for ids in encoded:
        ids = ids.to(model.device)
        loss = model(input_ids=ids, labels=ids).loss
        if loss is None or not torch.isfinite(loss):
            raise SystemExit(f"checkpoint probe loss is not finite: {loss}")
        loss.backward()
    grads: dict = {}
    for name, param in model.named_parameters():
        if "lora_" not in name or not param.requires_grad:
            continue
        grads[name] = (
            param.grad.detach().float().cpu().clone() if param.grad is not None else torch.zeros(1)
        )
    return logits, grads


def release(model) -> None:
    import gc

    import torch

    del model
    gc.collect()
    torch.cuda.empty_cache()


def diff_checkpoint(
    base_model_id: str,
    resident_ckpt: str,
    streamed_ckpt: str,
    trust_remote_code: bool,
    prompts_path: Path,
    chat_template: str | None,
    n_prompts: int,
    max_length: int,
) -> dict:
    import torch

    from soup_cli.data.chat_templates import apply_chat_template_override
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(base_model_id, local_files_only=True)
    apply_chat_template_override(tokenizer, chat_template)
    encoded = _encode_prompts(tokenizer, chat_template, prompts_path, n_prompts, max_length)

    print(f"  loading resident checkpoint: {resident_ckpt}", flush=True)
    model = load_checkpoint_arm(base_model_id, resident_ckpt, trust_remote_code)
    try:
        resident_logits, resident_grads = capture_arm(model, encoded)
    finally:
        release(model)
        # release() only unbinds its own local name; free the caller's too,
        # or the 27B/32B arm-2 load OOMs with arm 1's ~20 GiB still held.
        del model
        gc.collect()
    r_dead = dead_lora_grads({k: float(v.norm()) for k, v in resident_grads.items()})
    if r_dead:
        raise SystemExit(f"resident checkpoint zero LoRA grad: {r_dead[:8]}")

    print(f"  loading streamed checkpoint: {streamed_ckpt}", flush=True)
    model = load_checkpoint_arm(base_model_id, streamed_ckpt, trust_remote_code)
    try:
        streamed_logits, streamed_grads = capture_arm(model, encoded)
    finally:
        release(model)
        del model
        gc.collect()
    s_dead = dead_lora_grads({k: float(v.norm()) for k, v in streamed_grads.items()})
    if s_dead:
        raise SystemExit(f"streamed checkpoint zero LoRA grad: {s_dead[:8]}")

    equal = bool(torch.equal(resident_logits, streamed_logits))
    logit_diff = max_abs(resident_logits, streamed_logits)
    grad_diff, grad_name = worst_grad_diff(streamed_grads, resident_grads)

    return {
        "n_prompts": len(encoded),
        "n_logit_rows": int(resident_logits.shape[0]),
        "gate_a_forward_logits": {"torch_equal": equal, "max_abs": logit_diff},
        "gate_b_lora_grad": {
            "tensors_compared": len(streamed_grads),
            "worst_grad_diff": grad_diff,
            "worst_name": grad_name,
        },
        "status": "PASS" if (equal and grad_diff == 0.0) else "FAIL",
    }


def run_study(study: str, steps_wanted: list[int] | None, n_prompts: int, max_length: int) -> dict:
    from load_config import load_config

    config = load_config(study)
    base_model_id = config["model"]["base"]
    trust = bool(config["model"].get("trust_remote_code"))
    prompts_path = ROOT / config["data"]["preflight_prompts"]
    chat_template = config["data"].get("chat_template")
    resident_dir = config["resident"]["output"]
    streamed_dir = config["streamed"]["output"]

    common = available_checkpoints(resident_dir, streamed_dir)
    if not common:
        raise SystemExit(f"{study}: no checkpoint step is present in both arms")
    chosen = sorted(set(steps_wanted) & set(common)) if steps_wanted else common
    missing = sorted(set(steps_wanted or []) - set(common))

    report: dict = {"study": study, "available_checkpoint_steps": common, "missing_requested_steps": missing}
    checkpoints: dict = {}
    for step in chosen:
        print(f"== {study} checkpoint-{step} ==", flush=True)
        checkpoints[str(step)] = diff_checkpoint(
            base_model_id,
            f"{resident_dir}/checkpoint-{step}",
            f"{streamed_dir}/checkpoint-{step}",
            trust,
            prompts_path,
            chat_template,
            n_prompts,
            max_length,
        )
    report["checkpoints"] = checkpoints
    out_dir = ROOT / "results" / study
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "checkpoint_exactness.json"
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote {out}")
    return report


def self_check() -> int:
    """CPU-only: checkpoint-set intersection, device-free."""
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "a" / "checkpoint-100").mkdir(parents=True)
        (root / "a" / "checkpoint-200").mkdir(parents=True)
        (root / "b" / "checkpoint-200").mkdir(parents=True)
        (root / "b" / "checkpoint-300").mkdir(parents=True)
        got = available_checkpoints(str(root / "a"), str(root / "b"))
        if got != [200]:
            raise SystemExit(f"available_checkpoints {got}")
    print("checkpoint_exactness self-check ok")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--study", required=False)
    parser.add_argument(
        "--steps",
        type=int,
        nargs="*",
        default=None,
        help="checkpoint step(s) to diff; default is every step present in both arms",
    )
    parser.add_argument("--n-prompts", type=int, default=5)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--self-check", action="store_true")
    args = parser.parse_args(argv)
    if args.self_check:
        return self_check()
    import os

    os.chdir(ROOT)
    run_study(args.study, args.steps, args.n_prompts, args.max_length)
    return 0


if __name__ == "__main__":
    sys.exit(main())
