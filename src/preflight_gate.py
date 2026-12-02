from __future__ import annotations

import limit_threads  # noqa: F401  — before numpy/torch

import argparse
import gc
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOLERANCE_LOGITS = 1e-3
PROBE_OUTPUT = ROOT / "output" / "_preflight"


def max_abs(a, b) -> float:
    """Largest absolute entrywise difference between two logit tensors.

    Shapes must match. A mismatch is a failed gate, not a number to compare:
    the two arms tokenized different sequences or the batch was padded
    differently. Returns a Python float so callers can print and threshold it
    without holding the tensor.
    """
    if tuple(a.shape) != tuple(b.shape):
        raise SystemExit(f"logit shape {tuple(a.shape)} vs {tuple(b.shape)}")
    return float((a - b).abs().max().item())


def dead_lora_grads(norms: dict[str, float]) -> list[str]:
    """Names of LoRA parameters that did not receive a gradient.

    An empty map is a failure too: it means the backward found no ``lora_``
    parameters, which is what happens if PEFT never attached an adapter.
    The sentinel ``<no LoRA parameters>`` keeps that case distinct from a
    single tensor that happened to be named that way. A non-empty return
    value is the list of parameters whose grad norm was exactly zero.
    """
    if not norms:
        return ["<no LoRA parameters>"]
    return [name for name, value in norms.items() if value == 0.0]


def self_check() -> int:
    """Assert the compare helpers on CPU tensors. Does not load a model.

    Covers identical logits, a known 1e-4 difference, a healthy grad map,
    one zero grad, and an empty grad map. Returns 0 on success.
    """
    import torch

    same = torch.zeros(2, 3)
    assert max_abs(same, same) == 0.0
    off = torch.zeros(2, 3)
    off[0, 0] = 1e-4
    got = max_abs(same, off)
    # fp32 cannot hold 1e-4 exactly; compare against the fp32-rounded value
    if abs(got - float(torch.tensor(1e-4).abs())) > 1e-12:
        raise SystemExit(f"max_abs self-check got {got}")
    if dead_lora_grads({"lora_A": 0.2, "lora_B": 1.0}):
        raise SystemExit("nonzero grads reported dead")
    if dead_lora_grads({"lora_A": 0.0}) != ["lora_A"]:
        raise SystemExit("zero grad was not reported")
    if dead_lora_grads({}) != ["<no LoRA parameters>"]:
        raise SystemExit("empty grad map was accepted")

    # release() must neutralise the stream runtime and every held reference
    # (the 32B phase-4 resident build OOM'd while a stale wrapper retained
    # the CUDA buffer pools). CPU fakes; no model is loaded.
    class _FakeStreamWrapper:
        _stream_runtime = "runtime-object"
        model = "model-object"
        trainer = "trainer-object"

        def _close_stream_runtime(self):
            self.closed = True

    fake = _FakeStreamWrapper()
    release(fake)
    assert fake.closed
    assert fake._stream_runtime is None and fake.model is None and fake.trainer is None

    print("preflight self-check ok")
    return 0


def _cuda_batch(batch: dict) -> dict:
    """Move tensor fields of a collator batch onto CUDA and drop the rest.

    The collator also returns length bookkeeping that is not a tensor.
    The model forward only needs the tensor fields. Missing ``input_ids``
    means the collator did not see Soup's pre-tokenized rows.
    """
    import torch

    out = {}
    for key, value in batch.items():
        if torch.is_tensor(value):
            out[key] = value.to("cuda")
    if "input_ids" not in out:
        raise SystemExit(f"probe batch has no input_ids (keys={list(batch)})")
    return out


def _probe_batch(wrapper, n: int) -> dict:
    """Collate the first ``n`` trainer rows into one CUDA batch.

    Rows come from the dataset ``setup`` already tokenized with Soup's
    alpaca formatter and loss mask, so both arms see the same tokens the
    real trainer would. ``n`` is capped at the dataset length. Fewer prompts
    than ``--probe-steps`` is not an error; an empty dataset is.
    """
    dataset = wrapper.trainer.train_dataset
    if len(dataset) < 1:
        raise SystemExit("preflight dataset is empty")
    take = min(n, len(dataset))
    rows = [dataset[i] for i in range(take)]
    return _cuda_batch(wrapper.trainer.data_collator(rows))


def forward_logits(model, batch):
    """Eval-mode forward. Returns logits as float32 on CPU.

    ``eval`` disables LoRA dropout (the config default is 0.05). Leaving
    dropout on would make the streamed-vs-resident gap a noise measurement.
    The copy is detached and moved off the GPU before the next arm is built,
    because the 8B activation cannot stay resident across both loads.
    """
    import torch

    model.eval()
    with torch.no_grad():
        logits = model(**batch).logits
    return logits.detach().float().cpu()


def backward_lora_grads(model, batch) -> dict[str, float]:
    """One train-mode backward. Returns ``lora_`` parameter name to grad L2.

    Train mode is required so dropout and the loss path match a real step.
    The logits from this pass are discarded; the gate's logit compare uses
    the eval-mode forward. A missing or non-finite loss means the labels
    never reached the model. Parameters without ``lora_`` in the name are
    the frozen base and are ignored. A ``None`` grad is recorded as 0 so
    ``dead_lora_grads`` can report it.
    """
    import torch

    model.train()
    model.zero_grad(set_to_none=True)
    loss = model(**batch).loss
    if loss is None or not torch.isfinite(loss):
        raise SystemExit(f"probe loss is not finite: {loss}")
    loss.backward()
    norms: dict[str, float] = {}
    for name, param in model.named_parameters():
        if not param.requires_grad or "lora_" not in name:
            continue
        if param.grad is None:
            norms[name] = 0.0
        else:
            norms[name] = float(param.grad.detach().float().norm().item())
    return norms


def release(wrapper) -> None:
    """Drop the trainer, close the streaming weight store, and free CUDA.

    The streamed arm holds a layer-buffer pool and a RAM or disk source
    opened by ``_setup_streaming_transformers``. Deleting the Python wrapper
    does not return that VRAM. ``_close_stream_runtime`` does — but it only
    closes shard handles: the runtime object itself still references the
    pre-allocated CUDA buffer pools, so it must be unbound too. Both arms
    must be gone before the next ``setup`` or the second load OOMs.
    Callers must drop their own ``wrapper`` binding as well: ``del wrapper``
    here only unbinds this function's local name (see exactness_gate).
    """
    import torch

    close = getattr(wrapper, "_close_stream_runtime", None)
    if close is not None:
        close()
    # The StreamRuntime holds pool + large_pool CUDA tensors; dropping only
    # the wrapper left tens of GB of VRAM reserved after the streamed arm,
    # and the next resident ``device_map=auto`` load spilled to CPU.
    wrapper._stream_runtime = None
    wrapper.model = None
    wrapper.trainer = None
    del wrapper
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        leaked = torch.cuda.memory_allocated()
        # Only enforce when no exception is already propagating: a raise in
        # this finally block would replace the arm's own failure cause. The
        # 128 MiB bar clears bitsandbytes/cuBLAS persistent GEMM workspaces
        # (~20 MiB, held at library scope for the process lifetime, not per
        # arm); the actual leaks this guards against are GiB-scale pools.
        if leaked > 2**27 and sys.exc_info()[0] is None:
            raise SystemExit(
                f"release() left {leaked / 2**30:.2f} GiB allocated on GPU; "
                "some arm object is still referenced — refusing to build the "
                "next arm on a dirty card"
            )


def arm_config(base, stream: bool, prompts: Path):
    """Copy ``base`` into one probe arm without touching the study's YAML file.

    ``stream_layers`` is the only experimental difference. The batch size is
    forced to 1 so the gate does not depend on the resident ``auto`` probe,
    which sizes a model the streamed path never loads. The data file is the
    short preflight prompts, not Dolly, and the validation split is 0 so
    every prompt stays in the train rows the probe reads. Output goes to
    ``output/_preflight``, which is deleted between arms, so a leftover
    adapter cannot be picked up as a resume.
    """
    cfg = base.model_copy(deep=True)
    cfg.training.stream_layers = stream
    cfg.training.batch_size = 1
    cfg.data.train = str(prompts)
    cfg.data.val_split = 0.0
    cfg.output = str(PROBE_OUTPUT)
    return cfg


def build(cfg):
    """Load the dataset and run Soup's SFT setup. Does not call ``train``.

    ``setup`` applies the training seed, builds the 4-bit model (resident
    or streamed), attaches LoRA, and tokenizes. Stopping there is what
    makes the gate one forward and one backward instead of three epochs.
    ``report_to`` is ``none`` so the probe does not open an MLflow run.
    """
    from soup_cli.data.loader import load_dataset
    from soup_cli.trainer.sft import SFTTrainerWrapper

    if PROBE_OUTPUT.exists():
        shutil.rmtree(PROBE_OUTPUT)
    wrapper = SFTTrainerWrapper(cfg, device="cuda", report_to="none")
    wrapper.setup(load_dataset(cfg.data))
    return wrapper


def run_arm(cfg, probe_steps: int, *, check_grads: bool):
    """Build one arm, capture logits, optionally run the backward, then free it.

    ``check_grads`` is false for the second streamed build. That build only
    exists to repeat the eval-mode forward under the same seed. The backward
    is not part of the repeatability claim, and skipping it keeps the third
    load to a forward.
    """
    wrapper = build(cfg)
    try:
        batch = _probe_batch(wrapper, probe_steps)
        logits = forward_logits(wrapper.model, batch)
        grads = backward_lora_grads(wrapper.model, batch) if check_grads else {}
    finally:
        release(wrapper)
        wrapper = None  # release() can only del its own local name
    return logits, grads


def run_gate(probe_steps: int, study: str | None = None) -> int:
    """Run resident, streamed, then streamed again. Return 0 only if all three pass.

    Model, LoRA, quantization, seed, and GPU index come from ``configs/<study>.yaml``
    (``study``, else ``SOUP_STUDY``). ``gpu.device`` is written to
    ``CUDA_VISIBLE_DEVICES`` before torch is imported, which is the only moment
    that variable still selects the card. ``arm_config`` overwrites the fields
    that must stay small for the probe. Working directory is forced to the
    repo root so Soup's path checks accept the prompt file.

    cuDNN deterministic mode is on, and the benchmark picker is off, so the
    second streamed forward is not free to pick a different kernel. Exits
    logits must match the first streamed forward exactly.
    """
    from load_config import load_config, soup_yaml

    config = load_config(study)
    os.environ["CUDA_VISIBLE_DEVICES"] = str(config["gpu"]["device"])

    import torch

    from soup_cli.config.loader import load_config_from_string

    prompts = ROOT / config["data"]["preflight_prompts"]
    if not torch.cuda.is_available():
        raise SystemExit("preflight gate needs CUDA")
    if not prompts.is_file():
        raise SystemExit(f"missing prompts: {prompts}")

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    os.chdir(ROOT)
    resident = load_config_from_string(soup_yaml(config, "resident"))
    streamed = load_config_from_string(soup_yaml(config, "streamed"))
    print("== resident probe ==")
    resident_logits, resident_grads = run_arm(
        arm_config(resident, stream=False, prompts=prompts),
        probe_steps,
        check_grads=True,
    )
    dead = dead_lora_grads(resident_grads)
    if dead:
        raise SystemExit(f"resident zero LoRA grad: {dead[:8]}")

    print("== streamed probe ==")
    streamed_logits, streamed_grads = run_arm(
        arm_config(streamed, stream=True, prompts=prompts),
        probe_steps,
        check_grads=True,
    )
    dead = dead_lora_grads(streamed_grads)
    if dead:
        raise SystemExit(f"streamed zero LoRA grad: {dead[:8]}")
    logit_diff = max_abs(resident_logits, streamed_logits)
    print(f"resident vs streamed max abs logit diff: {logit_diff:.6e}")
    if logit_diff > TOLERANCE_LOGITS:
        raise SystemExit(
            f"logit diff {logit_diff:.6e} exceeds {TOLERANCE_LOGITS:.0e}"
        )

    print("== streamed probe, second seed-matched build ==")
    again_logits, _again_grads = run_arm(
        arm_config(streamed, stream=True, prompts=prompts),
        probe_steps,
        check_grads=False,
    )
    repeat = max_abs(streamed_logits, again_logits)
    print(f"streamed vs streamed max abs logit diff: {repeat:.6e}")
    if repeat != 0.0:
        raise SystemExit(f"same-seed streamed logits differ by {repeat:.6e}")

    if PROBE_OUTPUT.exists():
        shutil.rmtree(PROBE_OUTPUT)
    print("preflight gate PASS")
    return 0


def main(argv: list[str] | None = None) -> int:
    """CLI entry. ``--self-check`` skips the model; otherwise run the gate.

    Settings come from ``configs/<study>.yaml`` (``--study``, else
    ``SOUP_STUDY``), including which GPU to use. ``--probe-steps`` is how
    many preflight rows go into the single probe batch, not how many
    optimizer steps to take.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--probe-steps", type=int, default=5)
    parser.add_argument("--study")
    parser.add_argument("--self-check", action="store_true")
    args = parser.parse_args(argv)
    if args.probe_steps < 1:
        raise SystemExit("--probe-steps must be >= 1")
    if args.self_check:
        return self_check()
    return run_gate(args.probe_steps, args.study)


if __name__ == "__main__":
    sys.exit(main())
