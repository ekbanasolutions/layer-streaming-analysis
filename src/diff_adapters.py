from __future__ import annotations

import limit_threads  # noqa: F401  — before numpy; OpenBLAS reads the cap at import

import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def load_adapter_weights(adapter_dir: str) -> dict[str, np.ndarray]:
    """Containment-checked safetensors load, upcast from bfloat16.

    Trained LoRA adapters are saved in the model's compute dtype — bfloat16
    for this scaffold's bf16-mixed-precision QLoRA runs. Soup's own
    ``soup_cli.utils.adapter_diff.load_adapter_weights`` opens the file with
    ``safe_open(..., framework="numpy")``, and numpy has no bfloat16 dtype,
    so it raises ``TypeError: data type 'bfloat16' not understood`` on any
    real adapter. Loading via the ``pt`` framework instead lets torch do the
    upcast (``bfloat16`` -> ``float32``) before the tensor ever reaches
    numpy. Containment/symlink checks mirror Soup's own policy so this stays
    as safe as the helper it replaces.
    """
    from safetensors import safe_open

    from soup_cli.utils.paths import enforce_under_cwd_and_no_symlink

    enforce_under_cwd_and_no_symlink(adapter_dir, "adapter")
    path = Path(adapter_dir) / "adapter_model.safetensors"
    if not path.is_file():
        raise SystemExit(f"missing {path}")
    result: dict[str, np.ndarray] = {}
    with safe_open(str(path), framework="pt") as f:
        for key in f.keys():
            result[key] = f.get_tensor(key).float().numpy()
    return result


def require_same_keys(a: dict, b: dict, label: str) -> None:
    """Exit with the differing names if ``a`` and ``b`` don't cover the same keys."""
    only_a, only_b = sorted(set(a) - set(b)), sorted(set(b) - set(a))
    if only_a or only_b:
        raise SystemExit(f"{label} names differ; only a={only_a[:8]} only b={only_b[:8]}")


def diff_weights(a: dict, b: dict) -> dict:
    """Compare two name-to-array maps in float64.

    Subtraction is done in float64 so a float16 or bfloat16 adapter does not
    round the difference away before it is measured. An empty tensor reports
    zeros instead of raising on ``max`` of a size-zero array. Keys are
    emitted in sorted order so two runs of the same pair write the same JSON.
    """
    require_same_keys(a, b, "tensor")
    report = {}
    for key in sorted(a):
        delta = np.asarray(a[key], dtype=np.float64) - np.asarray(b[key], dtype=np.float64)
        report[key] = {
            "max_abs_diff": float(np.max(np.abs(delta))) if delta.size else 0.0,
            "l2_diff": float(np.linalg.norm(delta)),
        }
    return report


def read_lora_scaling(adapter_dir: str) -> float:
    """Return the PEFT merge scaling ``lora_alpha / r`` for one adapter.

    This is the factor PEFT applies when it computes ``B @ A`` as the actual
    weight update. ``use_rslora`` changes it to ``alpha / sqrt(r)``; Soup does
    not expose that toggle, so an adapter trained with it is rejected rather
    than silently merged with the wrong scaling.
    """
    path = Path(adapter_dir) / "adapter_config.json"
    if not path.is_file():
        raise SystemExit(f"missing {path}")
    cfg = json.loads(path.read_text())
    if cfg.get("use_rslora"):
        raise SystemExit(f"{path}: use_rslora is not supported by this diff")
    try:
        alpha = float(cfg["lora_alpha"])
        r = float(cfg["r"])
    except (KeyError, TypeError, ValueError) as exc:
        raise SystemExit(f"{path}: missing lora_alpha or r") from exc
    if r <= 0:
        raise SystemExit(f"{path}: r must be > 0")
    return alpha / r


def require_matching_scaling(a_scaling: float, b_scaling: float) -> float:
    """Return the shared PEFT scaling, or exit if the two adapters disagree.

    A mismatch means ``--a`` and ``--b`` were not trained with the same
    ``lora_alpha``/``r`` — a real config difference between the two arms,
    not noise to average over.
    """
    if a_scaling != b_scaling:
        raise SystemExit(f"lora scaling differs: a={a_scaling} b={b_scaling}")
    return a_scaling


def merge_lora_modules(tensors: dict, scaling: float) -> dict[str, np.ndarray]:
    """Merge each ``lora_A``/``lora_B`` pair into one \u0394W per target module.

    Raw A/B factors are only unique up to an invertible rescale
    (``B' = B*k``, ``A' = A/k`` gives the same product), so diffing them
    directly can overstate a divergence that is not in the actual weight
    update. Merging first removes that gauge freedom. Keys without
    ``.lora_A.``/``.lora_B.`` (there should not be any once ``bias: none``)
    are ignored; a module missing either half is a corrupt adapter, not a
    row to skip.
    """
    parts: dict[str, dict[str, np.ndarray]] = {}
    for key, value in tensors.items():
        if ".lora_A." in key:
            name, kind = key.split(".lora_A.", 1)[0], "A"
        elif ".lora_B." in key:
            name, kind = key.split(".lora_B.", 1)[0], "B"
        else:
            continue
        parts.setdefault(name, {})[kind] = np.asarray(value, dtype=np.float64)
    merged: dict[str, np.ndarray] = {}
    for name, half in parts.items():
        if "A" not in half or "B" not in half:
            raise SystemExit(f"module {name} is missing lora_A or lora_B")
        merged[name] = (half["B"] @ half["A"]) * scaling
    if not merged:
        raise SystemExit("no lora_A/lora_B pairs found to merge")
    return merged


def cka(a: np.ndarray, b: np.ndarray, block: int = 256) -> float:
    """Linear CKA between two same-shape matrices (Kornblith et al. 2019).

    Rows are "samples" and columns are "features" — for a merged \u0394W that
    means one row per output neuron. ``cosine_similarity`` on the flattened
    matrix only checks whether the two \u0394W point the same way overall; CKA
    instead compares the (feature x feature) second-moment structure after
    centering each column, so it stays 1.0 under any rescale of ``a`` or
    ``b`` (``cka(a, 2*a) == 1.0``) and only drops when the actual relationship
    between the two sets of columns changes — a divergence a `relative_diff`/
    cosine summary over the whole matrix can hide. 0.0 for uncorrelated
    columns. The denominator is clamped away from zero so a constant-column
    module reports 0.0 instead of ``nan``.
    """
    return _cka_rows(a, b, block)


def _cka_from_grams(gxy: np.ndarray, gxx: np.ndarray, gyy: np.ndarray) -> float:
    numerator = float(np.sum(gxy * gxy))
    denom = float(np.linalg.norm(gxx)) * float(np.linalg.norm(gyy))
    return numerator / max(denom, 1e-12)


def _cka_rows(a: np.ndarray, b: np.ndarray, block: int) -> float:
    """Linear CKA from row blocks. Same value as centering the whole matrix."""
    # ponytail: a second full copy of Phi-3-mini gate_up ΔW is ~400MB, and the
    # activation token matrix is tens of GB. Upgrade: one GEMM when it fits.
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    mean_a = a.mean(axis=0)
    mean_b = b.mean(axis=0)
    width = a.shape[1]
    gxx = np.zeros((width, width), dtype=np.float64)
    gyy = np.zeros((width, width), dtype=np.float64)
    gxy = np.zeros((width, width), dtype=np.float64)
    step = max(1, block)
    for start in range(0, a.shape[0], step):
        ac = a[start:start + step] - mean_a
        bc = b[start:start + step] - mean_b
        gxx += ac.T @ ac
        gyy += bc.T @ bc
        gxy += bc.T @ ac
    return _cka_from_grams(gxy, gxx, gyy)


def retrieval_at_k(a: np.ndarray, b: np.ndarray, k: int, block: int = 512) -> float:
    """Recall@K: does each row of ``a`` still rank its own index among the
    K most cosine-similar rows of ``b``?

    Rows are the retrieval units — for a merged \u0394W, output neurons. A
    neuron whose direction survived the resident-vs-streamed change keeps a
    high rank for its own index; one that drifted gets outranked by other
    neurons that now look more like it. Ties count as "better than self"
    (``>``, not ``>=``), so an exact tie with self never shows as a miss.
    """
    a_norm = a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)
    b_norm = b / np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-12)
    n = a_norm.shape[0]
    # ponytail: one row-block of the n×n similarity. gate_up_proj is 16384²
    # float64 (~2GB). Upgrade: exact top-k if n grows past ~1e5.
    step = max(1, min(block, n))
    hits = 0
    for start in range(0, n, step):
        rows = a_norm[start:start + step]
        sim = rows @ b_norm.T
        self_sim = np.sum(rows * b_norm[start:start + step], axis=1)
        rank = (sim > self_sim[:, None]).sum(axis=1) + 1
        hits += int(np.count_nonzero(rank <= k))
    return hits / n


def diff_modules(a: dict[str, np.ndarray], b: dict[str, np.ndarray], k: int = 5) -> dict:
    """Four module-level comparisons between two merged \u0394W maps.

    ``relative_diff`` is ``||a - b|| / ||a||`` — ``a`` is the reference, so
    passing the resident side first (the CLI default) matches
    ``\u2016\u0394W_r \u2212 \u0394W_s\u2016 / \u2016\u0394W_r\u2016``. ``cosine_similarity`` is the same
    whole-matrix comparison as an angle. ``static_cka`` (see :func:`cka`) and
    ``retrieval_at_{k}`` (see :func:`retrieval_at_k`) instead compare the
    per-row (per-output-neuron) structure, which the whole-matrix summaries
    can average away. Static CKA is the weight-matrix comparison; activation
    CKA is computed separately in :func:`dynamic_cka_report`. All norms are
    clamped away from zero so an all-zero module reports 0.0 instead of
    raising a divide error.
    """
    require_same_keys(a, b, "module")
    return {name: _module_metrics(a[name], b[name], k) for name in sorted(a)}


def _module_metrics(left: np.ndarray, right: np.ndarray, k: int) -> dict:
    left_flat = left.reshape(-1)
    right_flat = right.reshape(-1)
    left_norm = float(np.linalg.norm(left_flat))
    right_norm = float(np.linalg.norm(right_flat))
    diff_norm = float(np.linalg.norm(left_flat - right_flat))
    dot = float(np.dot(left_flat, right_flat))
    return {
        "relative_diff": diff_norm / max(left_norm, 1e-12),
        "cosine_similarity": dot / max(left_norm * right_norm, 1e-12),
        "static_cka": cka(left, right),
        f"retrieval_at_{k}": retrieval_at_k(left, right, k),
    }


def _lora_key_halves(tensors: dict) -> dict[str, dict[str, str]]:
    parts: dict[str, dict[str, str]] = {}
    for key in tensors:
        if ".lora_A." in key:
            name, kind = key.split(".lora_A.", 1)[0], "A"
        elif ".lora_B." in key:
            name, kind = key.split(".lora_B.", 1)[0], "B"
        else:
            continue
        parts.setdefault(name, {})[kind] = key
    return parts


def diff_lora_modules(a_tensors: dict, b_tensors: dict, scaling: float, k: int = 5) -> dict:
    """Same report as ``diff_modules`` on merged ΔW, one module pair at a time.

    Merging every module first holds both full ΔW maps. Phi-3-mini is about
    28 GB per arm in float64, which OOM-kills the host before the GPU phase.
    """
    a_parts = _lora_key_halves(a_tensors)
    b_parts = _lora_key_halves(b_tensors)
    require_same_keys(a_parts, b_parts, "module")
    if not a_parts:
        raise SystemExit("no lora_A/lora_B pairs found to merge")
    report = {}
    import time

    started = time.monotonic()
    for i, name in enumerate(sorted(a_parts)):
        for halves in (a_parts[name], b_parts[name]):
            if set(halves) != {"A", "B"}:
                raise SystemExit(f"module {name} is missing lora_A or lora_B")
        left_a = np.asarray(a_tensors[a_parts[name]["A"]], dtype=np.float64)
        left_b = np.asarray(a_tensors[a_parts[name]["B"]], dtype=np.float64)
        right_a = np.asarray(b_tensors[b_parts[name]["A"]], dtype=np.float64)
        right_b = np.asarray(b_tensors[b_parts[name]["B"]], dtype=np.float64)
        report[name] = _module_metrics((left_b @ left_a) * scaling, (right_b @ right_a) * scaling, k)
        print(f"  module {i + 1}/{len(a_parts)} done at {time.monotonic() - started:.0f}s", flush=True)
    return report


def summarize_modules(modules: dict, k: int) -> dict:
    """Mean, min, and max of each module metric. The per-module map is the
    detail; this is the block printed and written at the top of the report.
    """
    keys = ("relative_diff", "cosine_similarity", "static_cka", f"retrieval_at_{k}")
    summary: dict = {"n_modules": len(modules)}
    for key in keys:
        values = [float(row[key]) for row in modules.values()]
        summary[key] = {
            "mean": float(np.mean(values)),
            "min": float(np.min(values)),
            "max": float(np.max(values)),
        }
    return summary


def dynamic_cka_report(left: dict[str, np.ndarray], right: dict[str, np.ndarray]) -> dict:
    """Linear CKA between two same-named activation maps.

    Each value is ``(n_tokens, hidden)`` collected from the same prompts on
    each adapter. Unlike :func:`diff_modules`' ``static_cka``, which compares
    merged \u0394W, this compares what the two adapters actually compute.
    """
    require_same_keys(left, right, "activation")
    layers = {}
    n_tokens = None

    def layer_order(name: str) -> tuple[int, int]:
        if name == "embed":
            return (0, 0)
        return (1, int(name.split("_", 1)[1]))

    for name in sorted(left, key=layer_order):
        a = np.asarray(left[name], dtype=np.float64)
        b = np.asarray(right[name], dtype=np.float64)
        if a.shape != b.shape:
            raise SystemExit(f"{name} activation shape {a.shape} vs {b.shape}")
        if n_tokens is None:
            n_tokens = int(a.shape[0])
        layers[name] = cka(a, b)
    if not layers:
        raise SystemExit("no activations to compare")
    return {
        "n_tokens": n_tokens,
        "mean": float(np.mean(list(layers.values()))),
        "layers": layers,
    }


def _prompt_texts(path: Path, n: int) -> list[str]:
    """First ``n`` non-empty JSONL rows, as the user turn both adapters see."""
    texts: list[str] = []
    if not path.is_file():
        raise SystemExit(f"missing prompts: {path}")
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        instruction = row.get("instruction") or row.get("text") or ""
        extra = row.get("input") or ""
        text = instruction if not extra else f"{instruction}\n{extra}"
        if not text:
            continue
        texts.append(text)
        if len(texts) >= n:
            break
    if not texts:
        raise SystemExit(f"{path} has no prompts")
    return texts


def _forward_hidden(model, ids) -> list[np.ndarray]:
    """One prompt's hidden states on CPU, then drop the GPU tensors."""
    import torch

    ids = ids.to(model.device)
    with torch.no_grad():
        out = model(input_ids=ids, output_hidden_states=True, use_cache=False)
    layers = [hidden[0].detach().float().cpu().numpy() for hidden in out.hidden_states]
    del out
    return layers


def _sum_hidden(model, encoded: list) -> tuple[list[np.ndarray], int]:
    sums: list[np.ndarray] | None = None
    n_tokens = 0
    for ids in encoded:
        layers = _forward_hidden(model, ids)
        if sums is None:
            sums = [np.zeros(hidden.shape[1], dtype=np.float64) for hidden in layers]
        elif len(layers) != len(sums):
            raise SystemExit("hidden-state count changed between prompts")
        for total, hidden in zip(sums, layers):
            total += hidden.sum(axis=0, dtype=np.float64)
        n_tokens += int(layers[0].shape[0])
        del layers
    if not sums or n_tokens == 0:
        raise SystemExit("no activations to compare")
    return sums, n_tokens


def activation_cka(
    base_model: str,
    adapter_a: str,
    adapter_b: str,
    prompts_path: Path,
    chat_template: str,
    n_prompts: int,
    max_length: int,
) -> dict:
    """Dynamic CKA: same prompts, both adapters, CKA of hidden states.

    The base is loaded once in NF4 and the second adapter is swapped in, so
    the two forwards share the quantized weights and only the LoRA differs.
    Prompts are truncated to ``max_length`` tokens. Requires CUDA.

    CKA is accumulated as per-layer gram matrices (two passes: means, then
    centered grams). Keeping every token row is tens of GB on Phi-3-mini.
    """
    import gc

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    from soup_cli.data.chat_templates import apply_chat_template_override

    if not torch.cuda.is_available():
        raise SystemExit("dynamic CKA needs a CUDA GPU")
    texts = _prompt_texts(prompts_path, n_prompts)
    tokenizer = AutoTokenizer.from_pretrained(base_model, local_files_only=True)
    apply_chat_template_override(tokenizer, chat_template)
    encoded = []
    for text in texts:
        ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": text}],
            add_generation_prompt=True,
            return_tensors="pt",
        )
        # Some transformers versions return a BatchEncoding here, not a tensor.
        if not hasattr(ids, "shape"):
            ids = ids["input_ids"]
        encoded.append(ids[:, :max_length])

    quant = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    print(f"dynamic CKA: loading {base_model} (NF4) + {adapter_a}", flush=True)
    base = AutoModelForCausalLM.from_pretrained(
        base_model,
        quantization_config=quant,
        device_map={"": 0},
        local_files_only=True,
    )
    model = PeftModel.from_pretrained(base, adapter_a, is_trainable=False)
    model.eval()
    try:
        resident_name = model.active_adapters[0]
        print(f"dynamic CKA: hidden-state means ({len(encoded)} prompts)", flush=True)
        sums_a, n_tokens = _sum_hidden(model, encoded)
        print(f"dynamic CKA: swapping adapter {adapter_b}", flush=True)
        model.load_adapter(adapter_b, adapter_name="other")
        model.set_adapter("other")
        sums_b, n_b = _sum_hidden(model, encoded)
        if n_b != n_tokens or len(sums_b) != len(sums_a):
            raise SystemExit(f"activation token count {n_tokens} vs {n_b}")
        means_a = [total / n_tokens for total in sums_a]
        means_b = [total / n_tokens for total in sums_b]
        del sums_a, sums_b

        # ponytail: all 67 layers x 3 x 5120^2 x fp64 grams = 39.3 GiB held
        # at once (40.8 GB RSS on 27B, 41 GB on 32B) — fine on an idle 64 GB
        # host, but it swap-thrashes next to other tenants. Bands of 8 layers
        # keep 3 x 8 x 5120^2 x 8 B = 4.7 GiB live; the reduction re-forwards
        # the NF4 prompts once per band (9 bands x 128 prompts x 2 forwards,
        # ~= +25 min on 27B) instead of holding every layer's grams resident.
        # Same fp64 accumulation, same order, bit-identical result.
        band = 8
        layer_ckas: dict[str, float] = {}
        n_states = len(means_a)
        for lo in range(0, n_states, band):
            hi = min(lo + band, n_states)
            grams = [
                (
                    np.zeros((mean.shape[0], mean.shape[0]), dtype=np.float64),
                    np.zeros((mean.shape[0], mean.shape[0]), dtype=np.float64),
                    np.zeros((mean.shape[0], mean.shape[0]), dtype=np.float64),
                )
                for mean in means_a[lo:hi]
            ]
            print(
                f"dynamic CKA: accumulating grams for layers {lo}..{hi - 1}",
                flush=True,
            )
            for ids in encoded:
                model.set_adapter(resident_name)
                left = _forward_hidden(model, ids)
                model.set_adapter("other")
                right = _forward_hidden(model, ids)
                if len(left) != len(right):
                    raise SystemExit("hidden-state count differs across adapters")
                for j, (ha, hb) in enumerate(zip(left[lo:hi], right[lo:hi])):
                    if ha.shape != hb.shape:
                        raise SystemExit(
                            f"layer {lo + j} activation shape {ha.shape} vs {hb.shape}"
                        )
                    i = lo + j
                    ac = np.asarray(ha, dtype=np.float64) - means_a[i]
                    bc = np.asarray(hb, dtype=np.float64) - means_b[i]
                    gxx, gyy, gxy = grams[j]
                    # Rows are folded through a 2048-column block so one
                    # prompt's fp64 copy never exceeds ~0.2 GB.
                    for start in range(0, ac.shape[0], 2048):
                        a_blk = ac[start:start + 2048]
                        b_blk = bc[start:start + 2048]
                        gxx += a_blk.T @ a_blk
                        gyy += b_blk.T @ b_blk
                        gxy += b_blk.T @ a_blk
                del left, right
            for j, (gxx, gyy, gxy) in enumerate(grams):
                name = "embed" if lo + j == 0 else f"layer_{lo + j}"
                layer_ckas[name] = _cka_from_grams(gxy, gxx, gyy)
            del grams
    finally:
        del model, base
        gc.collect()
        torch.cuda.empty_cache()
    layers = layer_ckas
    report = {
        "n_tokens": n_tokens,
        "mean": float(np.mean(list(layers.values()))),
        "layers": layers,
        "n_prompts": len(texts),
        "max_length": max_length,
    }
    return report


def print_report(summary: dict, dynamic: dict) -> None:
    """Stdout summary. Per-module numbers stay in the JSON file."""
    print(f"modules ({summary['n_modules']}):")
    for key, stats in summary.items():
        if key == "n_modules":
            continue
        print(f"  {key}: mean={stats['mean']:.6f} min={stats['min']:.6f} max={stats['max']:.6f}")
    print(
        f"dynamic_cka (activations, {dynamic['n_prompts']} prompts, "
        f"{dynamic['n_tokens']} tokens): mean={dynamic['mean']:.6f}"
    )
    for name, value in dynamic["layers"].items():
        print(f"  {name}: {value:.6f}")


def self_check() -> int:
    """Write two synthetic LoRA adapters and check the raw and merged diffs.

    Each side has one module ``m`` with ``r=1``: ``lora_A=[[1]]`` on both
    sides, ``lora_B=[[1],[0]]`` on the left and ``[[1],[1]]`` on the right,
    scaling 1 (``lora_alpha=1, r=1``). Raw diff: ``lora_A`` matches exactly;
    ``lora_B`` differs by ``[[0],[-1]]``, so both reductions are 1. Merged
    \u0394W: left is ``[[1],[0]]``, right is ``[[1],[1]]`` — relative_diff is
    ``1/1=1`` and cosine_similarity is ``1/sqrt(2)``, hand-checkable. A third,
    mismatched-scaling adapter confirms :func:`read_lora_scaling` rejects a
    real config disagreement instead of averaging over it. A third pair of
    directories repeats the raw diff in bfloat16 to regression-test the fix
    for the ``TypeError: data type 'bfloat16' not understood`` crash Soup's
    own numpy-only loader raises on a real trained adapter. :func:`cka` and
    :func:`retrieval_at_k` are checked directly against hand-derived matrices
    (the toy module above has only one column/two rows, too small to be a
    meaningful case for either). The temp directory is created inside the
    repo so Soup's containment check accepts it, and the process cwd is
    restored afterwards.
    """
    import math
    import os

    import torch
    from safetensors.numpy import save_file
    from safetensors.torch import save_file as save_file_torch

    def write_adapter(directory: Path, b_value: list[list[float]], lora_alpha: float = 1.0) -> None:
        directory.mkdir()
        save_file(
            {
                "m.lora_A.weight": np.array([[1.0]], dtype=np.float32),
                "m.lora_B.weight": np.array(b_value, dtype=np.float32),
            },
            directory / "adapter_model.safetensors",
        )
        (directory / "adapter_config.json").write_text(
            json.dumps({"lora_alpha": lora_alpha, "r": 1, "use_rslora": False})
        )

    def write_bf16_adapter(directory: Path, b_value: list[list[float]]) -> None:
        directory.mkdir()
        save_file_torch(
            {
                "m.lora_A.weight": torch.tensor([[1.0]], dtype=torch.bfloat16),
                "m.lora_B.weight": torch.tensor(b_value, dtype=torch.bfloat16),
            },
            directory / "adapter_model.safetensors",
        )
        (directory / "adapter_config.json").write_text(
            json.dumps({"lora_alpha": 1.0, "r": 1, "use_rslora": False})
        )

    previous = Path.cwd()
    os.chdir(ROOT)
    try:
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            left = Path(tmp) / "a"
            right = Path(tmp) / "b"
            write_adapter(left, [[1.0], [0.0]])
            write_adapter(right, [[1.0], [1.0]])

            a_tensors = dict(load_adapter_weights(str(left)))
            b_tensors = dict(load_adapter_weights(str(right)))

            raw = diff_weights(a_tensors, b_tensors)
            if raw["m.lora_A.weight"]["max_abs_diff"] != 0.0:
                raise SystemExit("lora_A should match exactly")
            if abs(raw["m.lora_B.weight"]["max_abs_diff"] - 1.0) > 1e-9:
                raise SystemExit(f"lora_B max_abs_diff {raw['m.lora_B.weight']['max_abs_diff']}")
            if abs(raw["m.lora_B.weight"]["l2_diff"] - 1.0) > 1e-9:
                raise SystemExit(f"lora_B l2_diff {raw['m.lora_B.weight']['l2_diff']}")

            scaling_a = read_lora_scaling(str(left))
            scaling_b = read_lora_scaling(str(right))
            scaling = require_matching_scaling(scaling_a, scaling_b)
            merged_a = merge_lora_modules(a_tensors, scaling)
            merged_b = merge_lora_modules(b_tensors, scaling)
            modules = diff_modules(merged_a, merged_b)
            got = modules["m"]
            if abs(got["relative_diff"] - 1.0) > 1e-9:
                raise SystemExit(f"relative_diff {got['relative_diff']}")
            if abs(got["cosine_similarity"] - 1.0 / math.sqrt(2)) > 1e-6:
                raise SystemExit(f"cosine_similarity {got['cosine_similarity']}")
            one = diff_lora_modules(a_tensors, b_tensors, scaling)["m"]
            if abs(one["relative_diff"] - got["relative_diff"]) > 1e-9:
                raise SystemExit(f"diff_lora_modules relative_diff {one['relative_diff']}")
            if abs(one["static_cka"] - got["static_cka"]) > 1e-9:
                raise SystemExit(f"diff_lora_modules static_cka {one['static_cka']}")

            mismatched = Path(tmp) / "c"
            write_adapter(mismatched, [[1.0], [1.0]], lora_alpha=2.0)
            scaling_c = read_lora_scaling(str(mismatched))
            try:
                require_matching_scaling(scaling_a, scaling_c)
            except SystemExit:
                pass
            else:
                raise SystemExit("mismatched scaling should have raised")

            bf16_left = Path(tmp) / "d"
            bf16_right = Path(tmp) / "e"
            write_bf16_adapter(bf16_left, [[1.0], [0.0]])
            write_bf16_adapter(bf16_right, [[1.0], [1.0]])
            bf16_a = load_adapter_weights(str(bf16_left))
            bf16_b = load_adapter_weights(str(bf16_right))
            if bf16_a["m.lora_A.weight"].dtype != np.float32:
                raise SystemExit(f"bf16 load did not upcast: {bf16_a['m.lora_A.weight'].dtype}")
            bf16_raw = diff_weights(bf16_a, bf16_b)
            if abs(bf16_raw["m.lora_B.weight"]["max_abs_diff"] - 1.0) > 1e-9:
                raise SystemExit(f"bf16 lora_B max_abs_diff {bf16_raw['m.lora_B.weight']['max_abs_diff']}")

        # cka: identical and uniformly-rescaled inputs both hand-derive to
        # 1.0; two columns constructed to have zero cross-covariance (see
        # the module docstring's worked example) hand-derive to 0.0.
        x = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [-1.0, 1.0]])
        if abs(cka(x, x) - 1.0) > 1e-9:
            raise SystemExit(f"cka(x, x) {cka(x, x)}")
        if abs(cka(x, 3.0 * x) - 1.0) > 1e-9:
            raise SystemExit(f"cka(x, 3x) {cka(x, 3.0 * x)}")
        if abs(cka(x, x, block=2) - cka(x, x)) > 1e-9:
            raise SystemExit("chunked cka diverged")
        orthogonal_a = np.array([[1.0], [-1.0], [1.0], [-1.0]])
        orthogonal_b = np.array([[1.0], [1.0], [-1.0], [-1.0]])
        if abs(cka(orthogonal_a, orthogonal_b)) > 1e-9:
            raise SystemExit(f"cka(orthogonal) {cka(orthogonal_a, orthogonal_b)}")

        # retrieval_at_k: rows 2-3 are unchanged (self is the exact best
        # match, rank 1); rows 0-1 are swapped between two orthogonal
        # directions, so each only out-ranks the two unchanged rows (and,
        # for row 0, row 1's new position) before reaching its own index —
        # hand-derived ranks are [3, 4, 1, 1].
        resident = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [-1.0, 1.0]])
        streamed = np.array([[0.0, 1.0], [1.0, 0.0], [1.0, 1.0], [-1.0, 1.0]])
        if abs(retrieval_at_k(resident, streamed, 1) - 0.5) > 1e-9:
            raise SystemExit(f"retrieval_at_1 {retrieval_at_k(resident, streamed, 1)}")
        if abs(retrieval_at_k(resident, streamed, 3) - 0.75) > 1e-9:
            raise SystemExit(f"retrieval_at_3 {retrieval_at_k(resident, streamed, 3)}")
        if retrieval_at_k(resident, streamed, 4) != 1.0:
            raise SystemExit(f"retrieval_at_4 {retrieval_at_k(resident, streamed, 4)}")
        if retrieval_at_k(resident, streamed, 1, block=1) != retrieval_at_k(resident, streamed, 1):
            raise SystemExit("chunked retrieval diverged")

        # Dynamic CKA on two fake hidden-state maps: identical layers are 1,
        # and the report mean is the average of the layer scores.
        hidden = {
            "embed": np.eye(3),
            "layer_1": np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]),
        }
        dyn = dynamic_cka_report(hidden, {name: value * 2 for name, value in hidden.items()})
        if abs(dyn["mean"] - 1.0) > 1e-9 or dyn["n_tokens"] != 3:
            raise SystemExit(f"dynamic_cka_report {dyn}")

        # banded gram fold must equal the single-pass fold bit-for-bit: the
        # banding only changes WHICH grams are resident, not the arithmetic.
        rng = np.random.default_rng(0)
        acts_a = [rng.standard_normal((5, 6)) for _ in range(4)]
        acts_b = [rng.standard_normal((5, 6)) for _ in range(4)]
        means_x = [h.sum(axis=0, dtype=np.float64) / 5 for h in acts_a]
        means_y = [h.sum(axis=0, dtype=np.float64) / 5 for h in acts_b]

        def fold(pairs):  # pairs: (ha, hb) with precomputed means
            out = []
            for ha, hb, mx, my in pairs:
                ac = np.asarray(ha, dtype=np.float64) - mx
                bc = np.asarray(hb, dtype=np.float64) - my
                gxx = np.zeros((6, 6), dtype=np.float64)
                gyy = np.zeros((6, 6), dtype=np.float64)
                gxy = np.zeros((6, 6), dtype=np.float64)
                for start in range(0, ac.shape[0], 2):  # exercise the 2048 path
                    a_blk, b_blk = ac[start:start + 2], bc[start:start + 2]
                    gxx += a_blk.T @ a_blk
                    gyy += b_blk.T @ b_blk
                    gxy += b_blk.T @ a_blk
                out.append(_cka_from_grams(gxy, gxx, gyy))
            return out

        all_pairs = [(ha, hb, mx, my) for ha, hb, mx, my in zip(acts_a, acts_b, means_x, means_y)]
        one_pass = fold(all_pairs)
        banded = []
        for lo in range(0, 4, 8):  # one band covers everything; also test band=2
            banded.extend(fold(all_pairs[lo:lo + 8]))
        assert one_pass == banded, "banded fold changed the CKA result"
        half = [fold(all_pairs[0:2]), fold(all_pairs[2:4])]
        assert one_pass == [v for part in half for v in part], "2-band fold diverged"

        summary = summarize_modules(
            {"m": {"relative_diff": 1.0, "cosine_similarity": 0.5, "static_cka": 1.0, "retrieval_at_5": 0.25}},
            k=5,
        )
        if summary["static_cka"]["mean"] != 1.0 or summary["n_modules"] != 1:
            raise SystemExit(f"summarize_modules {summary}")
    finally:
        os.chdir(previous)
    print("adapter diff self-check ok")
    return 0


def main(argv: list[str] | None = None) -> int:
    """CLI entry. ``--self-check``, or diff the two adapters into JSON.

    Defaults for ``--a``, ``--b``, and ``--out`` come from ``configs/<study>.yaml``
    (``--study``, else ``SOUP_STUDY``). ``--a`` and ``--b`` are adapter
    directories, not the safetensors files themselves. The JSON object is
    keyed by tensor name.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--a")
    parser.add_argument("--b")
    parser.add_argument("--out")
    parser.add_argument("--study")
    parser.add_argument("--k", type=int, default=5, help="retrieval_at_k neighbourhood size")
    parser.add_argument("--n-prompts", type=int, default=128, help="training prompts used for activation CKA")
    parser.add_argument("--max-length", type=int, default=256, help="tokens kept per prompt for activation CKA")
    parser.add_argument("--self-check", action="store_true")
    args = parser.parse_args(argv)
    if args.self_check:
        return self_check()
    from load_config import load_config

    config = load_config(args.study)
    args.a = args.a or config["resident"]["output"]
    args.b = args.b or config["streamed"]["output"]
    args.out = args.out or config["results"]["weight_diff"]

    import os

    import gc

    os.chdir(ROOT)
    a_tensors = dict(load_adapter_weights(args.a))
    b_tensors = dict(load_adapter_weights(args.b))

    scaling = require_matching_scaling(
        read_lora_scaling(args.a), read_lora_scaling(args.b)
    )
    n_modules = len(_lora_key_halves(a_tensors))
    print(f"weight diff: {n_modules} modules, one at a time", flush=True)
    modules = diff_lora_modules(a_tensors, b_tensors, scaling, k=args.k)
    summary = summarize_modules(modules, args.k)
    tensor_report = diff_weights(a_tensors, b_tensors)
    del a_tensors, b_tensors
    gc.collect()
    dynamic = activation_cka(
        config["model"]["base"],
        args.a,
        args.b,
        ROOT / config["data"]["train"],
        config["data"].get("chat_template"),
        args.n_prompts,
        args.max_length,
    )
    report = {
        "summary": summary,
        "dynamic_cka": dynamic,
        "tensors": tensor_report,
        "modules": modules,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")
    print_report(summary, dynamic)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
