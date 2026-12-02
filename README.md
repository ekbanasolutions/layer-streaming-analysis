# Layer Streaming vs. Resident QLoRA

Same LoRA config, same data, same seed. The only variable is `training.stream_layers`. Each model and dataset pair is a study named by its file under `configs/`. Run both arms of a study on the same GPU so wall-clock comparisons stay comparable. Previous result files are not in git.

## Clone
```bash
git clone https://github.com/ekbanasolutions/layer-streaming-analysis.git
cd layer-streaming-analysis
```

If `main` has moved since the clone:

```bash
git pull
```

## Setup

```bash
uv sync
cp .env.example .env
```

Put a Hugging Face token in `.env` as `HF_TOKEN=`. The train scripts refuse to start without it. Gated bases also need that token to have accepted the model license.

Set `gpu.device: 0` in the study file. That index becomes `CUDA_VISIBLE_DEVICES`.

## Studies

| Study | Base |
| --- | --- |
| `8b_dolly` | `meta-llama/Llama-3.1-8B` |
| `qwen3_0_6b_dolly` | `Qwen/Qwen3-0.6B` |
| `qwen3_1_7b_dolly` | `Qwen/Qwen3-1.7B` |
| `qwen3_4b_dolly` | `Qwen/Qwen3-4B` |
| `qwen3_8b_dolly` | `Qwen/Qwen3-8B` |
| `qwen3_14b_dolly` | `Qwen/Qwen3-14B` |
| `qwen3_32b_dolly` | `Qwen/Qwen3-32B` |
| `qwen35_2b_dolly` | `Qwen/Qwen3.5-2B` |
| `qwen35_4b_dolly` | `Qwen/Qwen3.5-4B` |
| `qwen35_9b_dolly` | `Qwen/Qwen3.5-9B` |
| `qwen35_27b_dolly` | `Qwen/Qwen3.5-27B` |
| `qwen35_2b_dolly_s42` | same 2B weights, `training.seed: 42` |
| `qwen35_4b_dolly_s42` | same 4B weights, `training.seed: 42` |
| `qwen35_9b_dolly_s42` | same 9B weights, `training.seed: 42` |
| `phi3_mini_dolly` | `microsoft/Phi-3-mini-4k-instruct` |
| `phi3_medium_dolly` | `microsoft/Phi-3-medium-4k-instruct` |

A `*_s42` study reuses the unsuffixed study's data files and its `<study>_base` benchmark row. Its own run ids stay separate.

## Where to change a configuration

Edit `configs/<study>.yaml`. These fields are the ones that vary:

- `gpu.device`: CUDA index.
- `model.base`: Hugging Face id. `model.trust_remote_code: true` makes the train scripts pass `--trust-remote-code`. Soup's own YAML has no such field and rejects unknown keys.
- `data`: dataset id, train and raw paths, `format`, `chat_template`, `val_split`, `max_length`.
- `training`: `seed`, `epochs`, `lr`, `gradient_accumulation_steps`, `gradient_checkpointing`, `quantization` (`4bit` is NF4), and `lora.r` / `lora.alpha`.
- `resident` and `streamed`: `batch_size` and `stream_layers`. Streamed also has `stream_source` and `stream_buffers`.
- `eval.benchmarks`: comma-separated lm-eval task names. The studies use `mmlu,gsm8k`.

`src/load_config.py` derives the rest from the filename so two studies cannot collide:

- Tracker run ids `<study>_resident` and `<study>_streamed`.
- Adapters at `output/<study>_resident` and `output/<study>_streamed`.
- Logs and comparison JSON under `results/<study>/`.

To add a study, copy `configs/8b_dolly.yaml` to a new filename and edit the fields above. The filename stem is the study id.

## Finetune

Run the resident arm first, then the streamed arm, on the same GPU.

```bash
bash scripts/run_resident.sh <study>
bash scripts/run_streamed.sh <study>
```

Each script loads `.env`, caps BLAS and tokenizer threads at 2, prepares `data/<study>.jsonl` (`ensure-data`, then `drop-overlong`, which downloads a missing tokenizer), runs `soup doctor`, trains, and then scores that arm with `src/eval_benchmark.py`. A missing base model is downloaded by the tokenizer step and by `soup train`.

Training logs `val_loss` once per epoch when the study has a validation split. Effective batch size is `batch_size` times `gradient_accumulation_steps` (4 in the shipped configs). `resident.batch_size` is a concrete integer. Soup's `auto` probe runs before gradient checkpointing and will fill the card even when checkpointing is on. If a resident log contains `Auto batch size: N`, the streamed script can write that integer into `streamed.batch_size`.

> **Faster training:** set `resident.batch_size` and `streamed.batch_size` to the same integer above the shipped `1`. A larger batch runs fewer steps and uses more VRAM. Use the largest integer that fits, and keep the two arms equal.

Use `tmux` or `nohup`. Detach and reattach. The script tees the train log to `results/<study>/resident.log` or `streamed.log`.

## Downstream eval

The train script already writes that arm's MMLU and GSM8K scores into `~/.soup/experiments.db` and copies a snapshot to `output/<study>_<arm>/soup_run.json`.

Score the pretrained checkpoint once per study, with no adapter. The run id is `<study>_base`. A `*_s42` study reuses the unsuffixed base row, so do not score it again.

```bash
uv run python src/eval_benchmark.py --study <study> --base
```
To rescore one trained arm without training again:

```bash
uv run python src/eval_benchmark.py --study <study> --arm resident
uv run python src/eval_benchmark.py --study <study> --arm streamed
```

## What to copy off the training machine

Per study, copy only the run directories:

- `output/<study>_resident/`
- `output/<study>_streamed/`
- `output/<study>_base/soup_run.json`

Each arm directory holds the adapter, the `checkpoint-*` dirs, `soup_run.json`, and the train log. `soup_run.json` is every tracker row for that run id (`runs`, `metrics`, `eval_results`, and any other `run_id` table), with `details_json` kept raw.

Do not copy `~/.soup/spectrum`, `~/.soup/layer-stream`, or the whole `~/.soup/experiments.db`. Those are either caches or every other study on that machine.

On the machine that builds the comparison, ingest each snapshot. A replay of the same file is a no-op. A later score for a base snapshot is inserted beside the old one, and the comparison scripts use the newest row.

```bash
uv run python src/ingest_soup_run.py output/<study>_resident/soup_run.json
uv run python src/ingest_soup_run.py output/<study>_streamed/soup_run.json
uv run python src/ingest_soup_run.py output/<study>_base/soup_run.json
```

The first ingest writes a one-time sqlite backup next to `~/.soup/experiments.db`.

## After finetuning: build `results/metrics_summary.md`

Repeat this block for every study once both arms are in the local tracker. The arm benchmark rows are already there from training. This block adds the base row and the four JSON files the summary reads.

```bash
uv run python src/eval_benchmark.py --study <study> --base
uv run python src/diff_loss_curves.py --study <study>
uv run python src/diff_adapters.py --study <study>
uv run python src/exactness_gate.py --study <study>
uv run python src/checkpoint_exactness.py --study <study>
```

- `diff_loss_curves.py` writes `results/<study>/loss_diff.json` from the logged `val_loss`. Add `--final-eval` only when a run has no logged `val_loss`. `--final-eval --resident-only` scores only the resident checkpoint and pairs it with the streamed arm's logged value at the same step.
- `diff_adapters.py` writes `weight_diff.json`: merged-ΔW cosine, static CKA, dynamic CKA on 128 training prompts, and retrieval@5.
- `exactness_gate.py` writes `exactness.json`. It builds fresh NF4 arms with a randomized adapter and does not read the trained checkpoints. Forward logits, LoRA grads, meta-param check, and a 5-step loss curve.
- `checkpoint_exactness.py` writes `checkpoint_exactness.json` from the real `checkpoint-*` adapters present in both arms.

`diff_benchmarks.py` writes `results/<study>/eval_diff.json` from the tracker. The summary does not read that file. It reads `eval_results` itself. `soup eval compare` still prints GSM8K's `sample_len`. Use `diff_benchmarks.py` when you want the per-study JSON.

When every study has those files and its `<study>_base` row:

```bash
uv run python src/consolidate_results.py
uv run python src/render_metrics_md.py
```

That writes `results/metrics_summary.json`, then `results/metrics_summary.md`. Re-run consolidate before render whenever a study JSON or a tracker row changes. The markdown tables keep studies that finished both arms. Seed-42 reruns appear only in the replication table.

`results/` is gitignored. The summary stays on the machine that built it.

## Optional checks

```bash
uv run python src/preflight_gate.py --study <study>
uv run python src/eval_benchmark.py --self-check
uv run python src/ingest_soup_run.py --self-check
uv run python src/diff_loss_curves.py --self-check
uv run python src/diff_adapters.py --self-check
uv run python src/diff_benchmarks.py --self-check
uv run python src/exactness_gate.py --self-check
uv run python src/checkpoint_exactness.py --self-check
uv run python src/consolidate_results.py --self-check
uv run python src/render_metrics_md.py --self-check
```

`preflight_gate.py` is a short probe before either train. The `--self-check` commands do not load a study model.

## Software

- Soup 0.75.1, pinned in `uv.lock`, extra `eval,train,ui`.
- Python `>=3.10,<3.13`.
- lm-eval is the `lm-eval` pin in `uv.lock`.
