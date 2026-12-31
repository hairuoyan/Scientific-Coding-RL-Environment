---
license: other
license_name: mitnc-1.0
license_link: LICENSE
language:
- en
tags:
- code
- text-generation
- supervised-fine-tuning
size_categories:
- n<1K
configs:
- config_name: default
  data_files:
  - split: train
    path: data/train.jsonl
---

# Scientific repository repair · supervised examples

The default export contains two scripted replays of public reference repairs for
python-control and build123d. The scripts read selected lines of the pinned
workspaces and return a unified diff. They know the solution locations in advance.
The final patches passed the task-specific checks in separate Docker runs.
The source of each example, its base commit, its record and patch digests, the
check count and its zero-based row range are recorded in `manifest.json`.
If you provide other records, consult that manifest for the actual contents
and independently review each source and its redistribution terms.

Each line of `data/train.jsonl` contains a system prompt and alternating
human/gpt messages. READ requests a file excerpt. OBSERVATION supplies that
excerpt as context. PATCH gives the proposed change. **Supervise only the last
gpt turn of each row**. Earlier turns recur in later prefixes and must be masked,
as must the system prompt, task and all observations. Use `mask_history: true`
and `train_on_prompt: false` with the included LLaMA-Factory dataset registration.

This is a smoke-test training split. Rows from the same repair overlap.
Keep all variants of a task together. Do not report evaluation on either
training task as evidence of generalization.

[Pipeline and usage](https://github.com/hairuoyan/Scientific-Coding-RL-Environment/tree/main/sft)
· [Public task archives](https://huggingface.co/datasets/canxiusi/Scientific-Coding-RL-Environment)

Original packaging and documentation are licensed under MIT + NO CLAUDE (`MITNC-1.0`, see `LICENSE` and `NOTICE`). See `licenses/` and `NOTICE` for upstream terms on excerpts and patch content.
