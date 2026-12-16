# Supervised fine-tuning on repository repairs

[中文说明](../docs/TRAINING.md#中文说明) · [Example record](examples/robotics.json) · [Training data card](DATA_CARD.md) · [Run](run.json) · [Reload check](reload.json)

Start with two public, scripted examples. Inspect a task and its source excerpts,
predict the next read or patch, and train a small adapter. The same format accepts
reviewed completions from a teacher model. Private customer sessions stay outside
this repository.

| Public reference replay | Source reads | Final patch | Docker verification | Export rows |
| --- | ---: | ---: | ---: | ---: |
| [python-control](examples/robotics.json) | 3 | 1 | 38/38 | 4 |
| [build123d](examples/cad.json) | 4 | 1 | 9/9 | 5 |

Each replay has the solution location in advance. Its final action is the released
reference patch. The scores belong to those patches, not to the student or a teacher.
These nine overlapping prefixes constitute **two** tasks. They cannot serve as an
independent evaluation split.

## 1. Inspect and export offline

Run from the root of the GitHub checkout with Python 3.12+. No task archives,
network, model or GPU are required for this step.

```bash
python3 -m unittest -v sft.test_pipeline
python3 -m sft.prepare
```

The exporter reads only the two named JSON records. It creates a fresh
`local-data/sft/` directory with `data/train.jsonl`, LLaMA-Factory's
`dataset_info.json`, the data card, licenses and a manifest of task IDs, example
hashes, patch hashes, row offsets and the digest of the training data.
Use `--out PATH` for a different destination. Existing outputs are protected.

| Message in the record | Wire representation | Supervision |
| --- | --- | --- |
| System and task | System and human | Masked |
| Assistant source request | `READ {"path":"control/xferfcn.py","start":1228,"end":1256}` | One target when `loss_weight=1` |
| Matched tool response | Human turn prefixed with `OBSERVATION` | Masked |
| Assistant submission | `PATCH` followed by the unified diff | One target |

One row ends at each trainable action. For the second read, the first read and its
observation remain in the prompt. Only the second read and its end-of-turn token
receive labels. Actions marked with zero weight are retained as context. The
verification metadata never enters the prompt. The exporter checks call IDs,
ordering, task and revision, content, patch and record hashes, and verifier status.
A digest detects edits. It cannot establish trust in an unaudited record.

## 2. Train and reload a LoRA adapter

Use a fresh Python environment. The first model run downloads the pinned
Qwen2.5-Coder-0.5B-Instruct snapshot. For offline use, add
`--local-model PATH` pointing to that snapshot to each model command.
Select `cpu`, `mps` or `cuda`. The latter two use bfloat16.

```bash
python3 -m pip install -r sft/requirements.txt
python3 -m sft.train --check-only
python3 -m sft.train --device cpu
python3 -m sft.check_adapter --device cpu
```

The standalone PEFT trainer uses a single pass in export order, batch size 1,
rank 8, alpha 16, q/v projections, AdamW at 1e-4 and gradient clipping at 1.0.
It checks the tokenized prompt prefix and round-trips the target. It rejects
overlong sequences instead of truncating an action. Each step uses the logits
one position before the labelled suffix. A zero gradient or unchanged adapter
fails the run. Outputs stay under `local-data/adapter/`. To train another adapter,
select a new `--output` and pass the same path to `check_adapter --adapter`.

### Recorded run

On Apple Silicon with MPS and bfloat16, the [nine updates](run.json)
supervised 2,703 tokens and masked 8,174. All 96 LoRA parameter tensors changed.
After [reloading the adapter](reload.json), token-weighted negative log likelihood
on these same targets was 0.964679 nats/token, compared with 0.977742 with the
adapter disabled. This verifies serialization and an effect on the training
examples. It does not measure new-task performance. The per-step losses concern
different examples and are unsuitable for a convergence claim.

### Optional CUDA recipe

In a separate LLaMA-Factory environment with
bitsandbytes and bf16 support, run `llamafactory-cli train sft/qlora.yaml` from
the repository root. Keep `mask_history: true`, `train_on_prompt: false` and
packing disabled. The 4-bit NF4 recipe has not been run here. All recorded
metrics above use the standalone unquantized base with LoRA.

## 3. Recreate the public records

Install Git, Docker and `huggingface_hub` for the following optional steps.
A matching local task-index checkout works offline as described in the
[runner guide](../harness/README.md). Docker may download build dependencies.

```bash
python3 -m pip install huggingface_hub
python3 harness/install_tasks.py --domain robotics
python3 -m sft.collect replay --domain robotics --out local-data/candidate.json
```

Inspect the proposed actions, source excerpts and diff. After reviewing the
candidate, run the following commands. Repeat with `cad` and fresh filenames
for the other example.

```bash
python3 -m sft.collect verify local-data/candidate.json --reviewed --out local-data/verified.json
python3 -m sft.prepare --record local-data/verified.json --out local-data/one-task
```

Verification re-reads every observation, applies the patch to a temporary source
copy and runs the existing Docker scorer. The full check set must pass without
infrastructure or candidate errors. Review on a dedicated, isolated worker
before executing any third-party submission. See [worker safety](../SECURITY.md).

## 4. Collect a new teacher candidate

After installing a task, use an authorized Chat Completions endpoint that supports
the text protocol above. This explicitly sends the public task and requested
excerpts to that endpoint. Run without credentials on a local endpoint or set
`TEACHER_API_KEY` only for the intended service. No teacher API is called during
export, replay, training or the offline tests.

```bash
python3 -m sft.collect teacher --domain robotics \
  --endpoint http://127.0.0.1:8000/v1/chat/completions \
  --model "${TEACHER_MODEL:?Set the served model name}" --out local-data/proposal.json
```

The teacher may request up to 16 read-only excerpts of at most 80 lines each.
It cannot issue shell commands through the collector. The final answer must
start with `PATCH` on its own line followed by a unified diff beginning with
`--- a/`. No Markdown fences. A truncated response, unknown action or common
credential, email or host-path pattern stops collection. Inspect remaining
content for identifiers, unsafe edits and redistribution rights. The filter is
a first pass. Exclude unsuitable reads from supervision by setting their
`loss_weight` to 0 before verification. Use the verify and prepare commands
above with the new paths. Repeat `--record` to merge approved examples.

Only public reference replays are bundled. The teacher client was tested with
mocked replies. For a real study, keep entire tasks and related variants out of
the training set, then run fresh student attempts on those held-out tasks.
