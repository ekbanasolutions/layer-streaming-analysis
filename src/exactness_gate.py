"""Post-training exactness gate — the paper's protocol as a standalone script.

Implements the four real-size checks from "Exact Layer Streaming" v3 (§4.2):
(1) torch.equal on logits against the resident reference, (2) backward
liveness (every LoRA parameter receives a gradient — a liveness check, kept
deliberately separate from the forward equality), (3) decoder parameters
still on the meta device, (4) step-by-step loss-curve parity — plus the
load-bearing vacuity defence (§4.2): PEFT initialises lora_B = 0, so both
arms receive randomized adapters copied across the .inner. wrapper namespace,
with a non-zero copy count asserted, or every parity assertion passes for the
wrong reason. The reference must match the numerics under test (§4.1):
streamed NF4 against resident NF4, never NF4 against bf16 — both arms come
from the same study config, so this holds by construction.

Unlike preflight_gate (the pre-training smoke gate), this script is a
post-training comparison step for a finished study: it builds fresh arms,
runs every gate, and records results/<study>/exactness.json. It never reads
the study's trained adapters and never trains them.
"""

from __future__ import annotations

import limit_threads  # noqa: F401  — before numpy/torch

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import peft.utils.other as _peft_other

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
PROBE_OUTPUT = ROOT / "output" / "_exactness"

from preflight_gate import (
    arm_config as gate_arm_config,
    build as _gate_build,
    dead_lora_grads as gate_dead_lora_grads,
    forward_logits as gate_forward_logits,
    max_abs as gate_max_abs,
    release as gate_release,
)
from preflight_gate import _probe_batch as gate_probe_batch


def de_inner(name: str) -> str:
    """Strip the streamed wrapper's .inner. segments from a parameter name.

    Soup's wrapper already yields stripped names; applying the rule on both
    sides is the paper's cross-wrapper copy rule and a no-op for resident.
    """
    return name.replace(".inner.", ".")


def _lora_params(model) -> dict:
    import torch

    return {
        de_inner(name): param
        for name, param in model.named_parameters()
        if "lora_" in name and isinstance(param, torch.nn.Parameter)
    }


def randomize_and_snapshot(model) -> dict:
    """Randomize lora_B (std 0.02) and snapshot every lora_ tensor to CPU.

    With PEFT's zero B the forward contribution is identically zero, so a
    detached adapter is byte-identical to a fresh one and every parity
    assertion passes vacuously (paper §4.2). Randomizing makes the adapter
    path observable in the forward; both training arms load this snapshot so
    their initial weights match exactly.
    """
    import torch

    snapshot: dict = {}
    with torch.no_grad():
        for name, param in _lora_params(model).items():
            if "lora_B" in name:
                torch.nn.init.normal_(param, mean=0.0, std=0.02)
            snapshot[name] = param.detach().float().cpu().clone()
    if not snapshot:
        raise SystemExit("vacuity defence: no lora_ parameters found")
    zero_b = [
        name
        for name, tensor in snapshot.items()
        if "lora_B" in name and float(tensor.abs().max()) == 0.0
    ]
    if zero_b:
        raise SystemExit(f"vacuity defence: lora_B still zero: {zero_b[:4]}")
    return snapshot


def copy_snapshot_into(model, snapshot) -> int:
    """Copy snapshot tensors into the model's lora_ params by clean name.

    Returns the count actually copied; the caller asserts a non-zero count
    (§4.2: '0 of 12 tensors landing' was reported as success once). Params
    absent from the snapshot mean the resident arm never had them — a
    wrapper-namespace mismatch — and fail loudly.
    """
    import torch

    params = _lora_params(model)
    missing = sorted(set(params) - set(snapshot))
    if missing:
        raise SystemExit(
            f"vacuity defence: adapter names absent from snapshot: {missing[:4]}"
        )
    count = 0
    with torch.no_grad():
        for name, param in params.items():
            source = snapshot[name]
            target = param.detach()
            if tuple(target.shape) != tuple(source.shape):
                raise SystemExit(f"adapter shape mismatch on {name}")
            target.copy_(source.to(target.device, target.dtype))
            count += 1
    return count


def backward_lora_grad_tensors(model, batch) -> dict:
    """One train-mode backward; return lora_ grads as CPU float32 tensors.

    Norms answer liveness only; per-tensor equality against the resident
    reference is the paper's load-bearing backward gate — a healthy loss with
    wrong gradients passes everything else (§4.3: the comparison against the
    resident reference, 'and never the loss curve, is the gate').
    """
    import torch

    model.train()
    model.zero_grad(set_to_none=True)
    loss = model(**batch).loss
    if loss is None or not torch.isfinite(loss):
        raise SystemExit(f"probe loss is not finite: {loss}")
    loss.backward()
    grads: dict = {}
    for name, param in model.named_parameters():
        clean = de_inner(name)
        if "lora_" not in clean or not param.requires_grad:
            continue
        grads[clean] = (
            param.grad.detach().float().cpu().clone()
            if param.grad is not None
            else torch.zeros(1)
        )
    return grads


def liveness_dead(grad_tensors) -> list:
    """Names whose grad is a zero-shaped/zero tensor, via dead_lora_grads."""
    return gate_dead_lora_grads(
        {
            name: (0.0 if g.numel() == 0 else float(g.norm()))
            for name, g in grad_tensors.items()
        }
    )


def worst_grad_diff(streamed: dict, resident: dict) -> tuple:
    """Worst per-tensor grad difference and its name. Key sets must match."""
    missing = sorted(set(streamed) ^ set(resident))
    if missing:
        raise SystemExit(f"grad tensors present on one arm only: {missing[:4]}")
    worst, at = 0.0, ""
    for name, s in streamed.items():
        r = resident[name]
        if tuple(s.shape) != tuple(r.shape):
            raise SystemExit(f"grad shape mismatch on {name}")
        if s.numel() == 0:
            continue
        diff = float((s - r).abs().max())
        if diff > worst:
            worst, at = diff, name
    return worst, at


def _base_on_meta(name: str) -> bool:
    """True for decoder-layer base params the residency gate must see on meta.

    Scope is the paper's 'decoder parameters': names under layers.N that are
    not adapter-side materialized state. Embeddings, norms, heads and the
    multimodal towers are materialized by design (only embeddings, the final
    norm and the LoRA parameters are materialised, §4).
    """
    clean = de_inner(name)
    if "lora_" in clean:
        return False
    if "embed" in clean or "norm" in clean or "head" in clean:
        return False
    if "visual" in clean or "vision" in clean or "audio" in clean:
        return False
    return ".layers." in f".{clean}."


def check_meta_residency(model) -> int:
    """Assert streamed decoder base params are on meta; return the count."""
    checked = 0
    for name, param in model.named_parameters():
        if not _base_on_meta(name):
            continue
        checked += 1
        if param.device.type != "meta":
            raise SystemExit(f"residency: {name} on {param.device.type}, expected meta")
    if checked == 0:
        raise SystemExit("residency: no decoder layer parameters matched")
    return checked


class _StepLossRecorder:
    """Record (global_step -> loss) from on_log events."""

    def __init__(self):
        from transformers import TrainerCallback

        class _CB(TrainerCallback):
            by_step: dict = {}

            def on_log(self, args, state, control, logs=None, **kwargs):
                if logs and "loss" in logs and state is not None:
                    self.by_step[int(state.global_step)] = float(logs["loss"])

        self._cb = _CB()

    @property
    def by_step(self) -> dict:
        return self._cb.by_step


def train_n_steps(wrapper, n: int) -> dict:
    """Train the probe arm for exactly n optimizer steps; return step -> loss."""
    trainer = wrapper.trainer
    previous = getattr(trainer.args, "max_steps", -1)
    trainer.args.max_steps = n
    recorder = _StepLossRecorder()
    trainer.add_callback(recorder._cb)
    try:
        trainer.train()
    finally:
        trainer.args.max_steps = previous
    if not recorder.by_step:
        raise SystemExit("loss-curve phase recorded no per-step losses")
    return recorder.by_step


def compare_curves(streamed: dict, resident: dict) -> dict:
    """Per-step relative difference; both arms must cover the same steps."""
    if set(streamed) != set(resident):
        raise SystemExit(
            f"loss curves cover different steps: {sorted(streamed)} vs {sorted(resident)}"
        )
    worst, at = 0.0, 0
    for step in sorted(streamed):
        s, r = streamed[step], resident[step]
        rel = abs(s - r) / max(abs(r), 1e-12)
        if rel > worst:
            worst, at = rel, step
    return {"max_rel_diff": worst, "step": at, "n_steps": len(streamed)}


def probe_arm_config(base_cfg, stream: bool, prompts: Path):
    """preflight_gate's arm config plus this gate's determinism overrides.

    Batch stays 1 (no dependence on the resident auto probe); dropout goes to
    0 so no gate depends on dropout RNG draws; logging_steps 1 keeps the
    loss-curve phase per-step. max_length drops to 256: the probe prompts are
    far shorter, the collator pads to the longest real row, and soup's
    stream-budget preflight prices activations at cfg.data.max_length
    (stream_setup.py:959) — inheriting the study's 2048 made the 32B/27B
    preflight refuse a step that actually runs ~50-token rows. Both arms get
    the identical override, so the comparison is unchanged. Raise this if a
    future preflight prompt exceeds 256 tokens. preflight_gate.py is
    untouched: the overrides are applied to the copied config here.
    """
    cfg = gate_arm_config(base_cfg, stream, prompts)
    cfg.training.lora.dropout = 0.0
    cfg.training.gradient_accumulation_steps = 1
    cfg.training.logging_steps = 1
    cfg.data.max_length = 256
    cfg.output = str(PROBE_OUTPUT)
    return cfg


def build_probe(cfg):
    """preflight_gate.build, but cleaning this script's throwaway output dir.

    A leftover adapter in the probe output must not be picked up as a
    resume, so the dir is removed before every build.
    """
    if PROBE_OUTPUT.exists():
        shutil.rmtree(PROBE_OUTPUT)
    with _skip_bulk_fp32_upcast():
        return _gate_build(cfg)


def _skip_bulk_fp32_upcast():
    """PEFT's k-bit prep upcasts every non-quantized bf16 param to fp32.

    On QLoRA loads those are embed_tokens + lm_head — 2.9 GiB extra on
    Qwen3-32B, 4.7 GiB on Qwen3.5-27B (248320-token vocab) — which OOMs a
    24 GB card during from_pretrained even though the final resident set
    would fit. The probe only needs LoRA grads, so base embed precision is
    irrelevant as long as BOTH arms get identical treatment (the gate's §4.1
    requirement). This patched prepare therefore ONLY freezes the base and
    keeps every dtype exactly as loaded: bf16 embeds/norms/lm_head flow into
    bf16 GEMMs — mixed (fp32 hidden vs bf16 lm_head) is what crashes
    ``F.linear``, so a partial upcast (norms only) is NOT an option. Soup's
    own training path runs bf16-mixed anyway, and gradient checkpointing is
    non-reentrant (soup_cli/utils/gradient_ckpt.py:89), so prepare's
    input-grads hack isn't needed either.
    """
    stock = _peft_other.prepare_model_for_kbit_training

    def probe_prepare(model, use_gradient_checkpointing=True, gradient_checkpointing_kwargs=None,
                      auto_clear_cache=True):
        for param in model.parameters():
            param.requires_grad = False
        return model

    # All three bindings soup's `from peft import prepare_...` can resolve:
    # peft.utils.other (definition module), peft.utils (re-export), peft
    # (package re-export). The call site imports lazily at call time, so the
    # package-level alias is the load-bearing one.
    import peft
    import peft.utils

    class _Patched:
        def __enter__(self):
            _peft_other.prepare_model_for_kbit_training = probe_prepare
            peft.utils.prepare_model_for_kbit_training = probe_prepare
            peft.prepare_model_for_kbit_training = probe_prepare

        def __exit__(self, *exc):
            _peft_other.prepare_model_for_kbit_training = stock
            peft.utils.prepare_model_for_kbit_training = stock
            peft.prepare_model_for_kbit_training = (
                __import__("peft.utils.other", fromlist=["prepare_model_for_kbit_training"])
                .prepare_model_for_kbit_training
            )
            peft.utils.prepare_model_for_kbit_training = peft.prepare_model_for_kbit_training
            return False

    return _Patched()


def capture_arm(wrapper, probe_rows: int, *, grads: bool):
    """Eval forward + optional train backward on the built arm's probe batch."""
    batch = gate_probe_batch(wrapper, probe_rows)
    logits = gate_forward_logits(wrapper.model, batch)
    grad_tensors = backward_lora_grad_tensors(wrapper.model, batch) if grads else None
    return logits, grad_tensors


def run_gate(study: str | None, probe_rows: int, steps: int, max_logit_diff: float) -> dict:
    from load_config import load_config, soup_yaml

    config = load_config(study)
    study = config["name"]
    # ponytail: a preset CUDA_VISIBLE_DEVICES wins, so this can avoid a busy card.
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", str(config["gpu"]["device"]))

    import torch

    from soup_cli.config.loader import load_config_from_string

    prompts = ROOT / config["data"]["preflight_prompts"]
    if not torch.cuda.is_available():
        raise SystemExit("exactness gate needs CUDA")
    if not prompts.is_file():
        raise SystemExit(f"missing prompts: {prompts}")

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.chdir(ROOT)

    resident_cfg = load_config_from_string(soup_yaml(config, "resident"))
    streamed_cfg = load_config_from_string(soup_yaml(config, "streamed"))

    report: dict = {
        "study": study,
        "loss_curve_steps": steps,
        "max_logit_diff_allowed": max_logit_diff,
    }

    # --- Phase 1: resident reference arm ---------------------------------
    print("== resident reference build ==")
    wrapper = build_probe(probe_arm_config(resident_cfg, stream=False, prompts=prompts))
    try:
        snapshot = randomize_and_snapshot(wrapper.model)
        n_lora = len(snapshot)
        resident_logits, resident_grads = capture_arm(wrapper, probe_rows, grads=True)
    finally:
        gate_release(wrapper)
        wrapper = None  # release() can only del its own local name
    dead = liveness_dead(resident_grads)
    if dead:
        raise SystemExit(f"resident zero LoRA grad (liveness): {dead[:8]}")

    # --- Phase 2: streamed arm — vacuity copy + residency + gates --------
    print("== streamed build (adapter copy + residency) ==")
    wrapper = build_probe(probe_arm_config(streamed_cfg, stream=True, prompts=prompts))
    try:
        meta_count = check_meta_residency(wrapper.model)
        copied = copy_snapshot_into(wrapper.model, snapshot)
        if copied == 0:
            raise SystemExit("vacuity defence failed: no adapter tensors were copied")
        print(f"copied adapter tensors: {copied}/{n_lora}; meta params: {meta_count}")
        streamed_logits, streamed_grads = capture_arm(wrapper, probe_rows, grads=True)
    finally:
        gate_release(wrapper)
        wrapper = None  # release() can only del its own local name
    dead = liveness_dead(streamed_grads)
    if dead:
        raise SystemExit(f"streamed zero LoRA grad (liveness): {dead[:8]}")

    logit_diff = gate_max_abs(resident_logits, streamed_logits)
    equal = bool(torch.equal(resident_logits, streamed_logits))
    grad_diff, grad_name = worst_grad_diff(streamed_grads, resident_grads)

    # --- Phase 3: streamed repeatability (same-seed rebuild) -------------
    print("== streamed rebuild (repeatability) ==")
    wrapper = build_probe(probe_arm_config(streamed_cfg, stream=True, prompts=prompts))
    try:
        copy_snapshot_into(wrapper.model, snapshot)
        repeat_logits, _ = capture_arm(wrapper, probe_rows, grads=False)
    finally:
        gate_release(wrapper)
        wrapper = None  # release() can only del its own local name
    repeat_diff = gate_max_abs(streamed_logits, repeat_logits)

    # --- Phase 4: loss-curve parity ---------------------------------------
    print(f"== loss-curve phase ({steps} steps, streamed then resident) ==")
    wrapper = build_probe(probe_arm_config(streamed_cfg, stream=True, prompts=prompts))
    try:
        copy_snapshot_into(wrapper.model, snapshot)
        streamed_curve = train_n_steps(wrapper, steps)
    finally:
        gate_release(wrapper)
        wrapper = None  # release() can only del its own local name
    wrapper = build_probe(probe_arm_config(resident_cfg, stream=False, prompts=prompts))
    try:
        copy_snapshot_into(wrapper.model, snapshot)
        resident_curve = train_n_steps(wrapper, steps)
    finally:
        gate_release(wrapper)
        wrapper = None  # release() can only del its own local name
    curve = compare_curves(streamed_curve, resident_curve)

    report.update(
        copied_lora_b_count=copied,
        adapter_tensors_compared=n_lora,
        meta_resident_params=meta_count,
        gate_a={"torch_equal": equal, "max_abs": logit_diff},
        gate_b={
            "tensors_compared": len(streamed_grads),
            "worst_grad_diff": grad_diff,
            "worst_name": grad_name,
            "all_liveness_ok": True,
        },
        streamed_repeat={"max_abs": repeat_diff},
        loss_curve={
            "n_steps": curve["n_steps"],
            "max_rel_diff": curve["max_rel_diff"],
            "step": curve["step"],
            "streamed": streamed_curve,
            "resident": resident_curve,
        },
    )

    verdicts = {
        "vacuity": copied > 0,
        "residency": meta_count > 0,
        "gate_a": equal and logit_diff <= max_logit_diff,
        "gate_b": grad_diff == 0.0,
        "repeat": repeat_diff == 0.0,
        "loss_curve": curve["max_rel_diff"] == 0.0,
    }
    report["verdicts"] = {k: ("PASS" if v else "FAIL") for k, v in verdicts.items()}
    report["status"] = "PASS" if all(verdicts.values()) else "FAIL"

    out_dir = RESULTS / study
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "exactness.json"
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["verdicts"], indent=2))
    print(f"wrote {out}")

    if report["status"] != "PASS":
        failed = [k for k, v in verdicts.items() if not v]
        # ponytail: a FAIL is a recorded result, not a crash — a batch runner
        # must see exit 0 here, or its `|| echo` would mark the study as failed
        # work instead of a failed gate. Flip the exit when a PASS must gate CI.
        return report
    shutil.rmtree(PROBE_OUTPUT, ignore_errors=True)
    print("exactness gate PASS")
    return report


class _FakeLora:
    """Smallest object exposing .model with PEFT-like named_parameters."""

    def __init__(self, module):
        self.model = module


class _FakeHolder:
    def __init__(self, pairs):
        from types import SimpleNamespace

        self.model = SimpleNamespace(named_parameters=lambda: iter(pairs))


def self_check() -> int:
    """CPU-only assertions covering every comparator this script adds."""
    import torch

    torch.manual_seed(0)

    # vacuity: randomize-then-snapshot mutates only lora_B, leaves nonzero B,
    # and copies round-trip exactly into a fresh module.
    lin = torch.nn.Linear(4, 3, bias=False)
    lin.lora_A = torch.nn.Parameter(torch.zeros(2, 4))
    lin.lora_B = torch.nn.Parameter(torch.zeros(3, 2))
    snapshot = randomize_and_snapshot(_FakeLora(lin).model)
    b_val = lin.lora_B.detach()
    assert float(b_val.abs().max()) > 0.0
    lin2 = torch.nn.Linear(4, 3, bias=False)
    lin2.lora_A = torch.nn.Parameter(torch.zeros(2, 4))
    lin2.lora_B = torch.nn.Parameter(torch.zeros(3, 2))
    copied = copy_snapshot_into(_FakeLora(lin2).model, snapshot)
    assert copied == 2, copied
    for name, param in _lora_params(_FakeLora(lin2).model).items():
        assert torch.equal(param.detach().float().cpu(), snapshot[name])
    # missing names must fail the copy
    lin2.lora_C = torch.nn.Parameter(torch.zeros(2, 2))
    try:
        copy_snapshot_into(_FakeLora(lin2).model, snapshot)
        raise AssertionError("missing snapshot name accepted")
    except SystemExit:
        pass
    del lin2.lora_C

    # grad comparator: exact zero, the inexact case, key-set and shape guards
    same = {"g": torch.zeros(2, 2)}
    worst, at = worst_grad_diff(same, {"g": torch.zeros(2, 2)})
    assert worst == 0.0 and at == ""
    off = {"g": torch.zeros(2, 2)}
    off["g"][0, 0] = 1e-4
    worst, at = worst_grad_diff(off, {"g": torch.zeros(2, 2)})
    assert worst == float(torch.tensor(1e-4).abs()), worst
    assert at == "g"
    for left, right in (
        ({"g": torch.zeros(2, 2)}, {"h": torch.zeros(2, 2)}),
        ({"g": torch.zeros(2, 2)}, {"g": torch.zeros(3, 2)}),
    ):
        try:
            worst_grad_diff(left, right)
            raise AssertionError("mismatched grad tensors accepted")
        except SystemExit:
            pass

    # liveness mapping through dead_lora_grads
    assert liveness_dead({"a": torch.ones(2), "b": torch.zeros(2)}) == ["b"]
    assert liveness_dead({"a": torch.zeros(0)}) == ["a"]

    # residency classifier: base layers must be meta; adapters/norms/heads/visual exempt
    assert _base_on_meta("model.layers.0.self_attn.q_proj.weight")
    assert not _base_on_meta("model.layers.0.self_attn.q_proj.lora_A.default.weight")
    assert not _base_on_meta("model.embed_tokens.weight")
    assert not _base_on_meta("model.layers.0.self_attn.q_norm.weight")
    assert not _base_on_meta("lm_head.weight")
    assert not _base_on_meta("model.visual.blocks.0.attn.qkv.weight")
    on_meta = torch.nn.Parameter(torch.zeros(2, 2), requires_grad=False).to("meta")
    on_cpu = torch.nn.Parameter(torch.zeros(2, 2), requires_grad=False)
    assert check_meta_residency(
        _FakeHolder([("model.layers.0.self_attn.q_proj.weight", on_meta)]).model
    ) == 1
    meta_count = check_meta_residency(
        _FakeHolder(
            [
                ("model.layers.0.self_attn.q_proj.weight", on_meta),
                ("model.embed_tokens.weight", on_cpu),
            ]
        ).model
    )
    assert meta_count == 1, meta_count
    try:
        check_meta_residency(
            _FakeHolder([("model.layers.0.self_attn.q_proj.weight", on_cpu)]).model
        )
        raise AssertionError("non-meta base param accepted")
    except SystemExit:
        pass

    # curve comparator: exact, inexact, and step-set mismatch
    curve = compare_curves({1: 2.0, 2: 1.0}, {1: 2.0, 2: 1.0})
    assert curve["max_rel_diff"] == 0.0
    curve = compare_curves({1: 2.0}, {1: 1.0})
    assert curve["max_rel_diff"] == 1.0 and curve["step"] == 1
    try:
        compare_curves({1: 1.0}, {2: 1.0})
        raise AssertionError("mismatched curve steps accepted")
    except SystemExit:
        pass

    # patched prepare: freezes base, leaves every dtype as loaded (a
    # partial fp32 upcast mixes fp32 hidden states with bf16 lm_head and
    # crashes F.linear); stock prepare is restored afterwards.
    class _Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = torch.nn.Embedding(4, 3)
            self.norm = torch.nn.RMSNorm(3)
            self.body = torch.nn.Linear(3, 3)

    tiny = _Tiny()
    tiny.get_input_embeddings = lambda: tiny.embed
    stock = _peft_other.prepare_model_for_kbit_training
    tiny.embed.weight = torch.nn.Parameter(tiny.embed.weight.to(torch.bfloat16))
    with _skip_bulk_fp32_upcast():
        out = _peft_other.prepare_model_for_kbit_training(tiny)
        assert out is tiny
        assert not tiny.embed.weight.requires_grad  # base frozen
        assert tiny.body.weight.requires_grad is False
        assert tiny.embed.weight.dtype == torch.bfloat16  # bulk cast skipped
        # the package alias soup's call site resolves must be patched too
        import peft
        assert peft.prepare_model_for_kbit_training is not stock
    assert _peft_other.prepare_model_for_kbit_training is stock  # restored
    import peft
    peft.utils.prepare_model_for_kbit_training = peft.prepare_model_for_kbit_training
    assert peft.prepare_model_for_kbit_training is stock

    # probe_arm_config determinism overrides
    soup_yaml = (
        "base: test/base\ntask: sft\n"
        "data: {train: t.jsonl, format: alpaca, max_length: 256}\n"
        "training: {seed: 1, epochs: 1, batch_size: 2, quantization: 4bit, "
        "gradient_checkpointing: true, stream_layers: false, "
        "gradient_accumulation_steps: 4, lora: {r: 8, alpha: 16, dropout: 0.7}}\n"
        "output: ./output/x\n"
    )
    from soup_cli.config.loader import load_config_from_string
    probe_cfg = probe_arm_config(
        load_config_from_string(soup_yaml), stream=False, prompts=Path("x/prompts.jsonl"),
    )
    assert probe_cfg.training.lora.dropout == 0.0
    assert probe_cfg.training.gradient_accumulation_steps == 1
    assert probe_cfg.training.logging_steps == 1
    assert probe_cfg.training.batch_size == 1  # arm_config's own override
    assert probe_cfg.data.max_length == 256  # stream-budget pin (both arms)

    print("exactness self-check ok")
    return 0


def main(argv: list | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--study", default=None, help="study id (else SOUP_STUDY)")
    parser.add_argument("--probe-steps", type=int, default=5, help="probe batch rows")
    parser.add_argument("--steps", type=int, default=5, help="loss-curve optimizer steps")
    parser.add_argument(
        "--max-logit-diff",
        type=float,
        default=0.0,
        help="diagnostic escape hatch; default is bit-exactness (0.0)",
    )
    parser.add_argument("--self-check", action="store_true")
    args = parser.parse_args(argv)
    if args.steps < 1 or args.probe_steps < 1:
        raise SystemExit("--steps and --probe-steps must be >= 1")
    if args.max_logit_diff:
        print(
            f"WARNING: --max-logit-diff {args.max_logit_diff} loosens Gate A; "
            "a non-zero pass is diagnostic, not a pass"
        )
    if args.self_check:
        return self_check()
    run_gate(args.study, args.probe_steps, args.steps, args.max_logit_diff)
    return 0


if __name__ == "__main__":
    sys.exit(main())