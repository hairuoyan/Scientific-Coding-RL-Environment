"""One short LoRA pass over a Qwen2.5-Coder ShareGPT export."""

import argparse
import json
import platform
from pathlib import Path

from .data import SYSTEM, clean, require, sha

MODEL = "Qwen/Qwen2.5-Coder-0.5B-Instruct"
REVISION = "ea3f2471cf1b1f0db85067f1ef93848e38e88c25"


def encode(row, tokenizer, limit):
    """Use the actual chat template. Reject prefix drift or truncated targets."""
    require(row["system"] == SYSTEM, "unexpected system prompt")
    turns = row["conversations"]
    require(len(turns) >= 2 and len(turns) % 2 == 0, "expected assistant target")
    messages = [{"role": "system", "content": SYSTEM}]
    for i, turn in enumerate(turns):
        require(turn["from"] == ("gpt" if i % 2 else "human"), "roles must alternate")
        messages.append(dict(role="assistant" if i % 2 else "user", content=clean(turn["value"])))
    require(messages[-1]["content"].startswith(("READ ", "PATCH\n")), "unknown action")

    def ids(chat, generate):
        result = tokenizer.apply_chat_template(
            chat, tokenize=True, add_generation_prompt=generate, return_dict=False
        )
        return list(result)

    prefix = ids(messages[:-1], True)
    full = ids(messages, False)
    require(full[: len(prefix)] == prefix, "template prefix changed")
    target = full[len(prefix) :]
    eos = tokenizer.eos_token_id
    require(eos in target, "missing end of turn")
    target = target[: target.index(eos) + 1]
    require(len(target) > 1 and len(prefix) + len(target) <= limit, "empty or overlong target")
    require(tokenizer.decode(target[:-1]) == messages[-1]["content"], "target round-trip failed")
    return prefix + target, [-100] * len(prefix) + target


def load_rows(directory):
    manifest = json.loads((directory / "manifest.json").read_text())
    text = (directory / "data/train.jsonl").read_text()
    require(sha(text) == manifest["train_sha256"], "dataset changed")
    data = [json.loads(line) for line in text.splitlines()]
    require(len(data) == manifest["rows"] > 0, "incorrect row count")
    return data, manifest["train_sha256"]


def main():
    import peft
    import torch
    import transformers
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("local-data/sft"))
    parser.add_argument("--output", type=Path, default=Path("local-data/adapter"))
    parser.add_argument(
        "--local-model", type=Path, help="offline snapshot of the pinned Qwen model"
    )
    parser.add_argument("--device", choices=["cpu", "cuda", "mps"], default="cpu")
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument(
        "--check-only", action="store_true", help="check every mask, no weights loaded"
    )
    args = parser.parse_args()
    rows, digest = load_rows(args.data)
    model_path = args.local_model or MODEL
    options = {"local_files_only": True} if args.local_model else {"revision": REVISION}
    tokenizer = AutoTokenizer.from_pretrained(model_path, **options)
    encoded = [encode(row, tokenizer, args.max_length) for row in rows]
    lengths = [len(x) for x, _ in encoded]
    counts = [sum(i != -100 for i in y) for _, y in encoded]
    metrics = dict(
        model=MODEL,
        revision=REVISION,
        train_sha256=digest,
        rows=len(rows),
        sequence_lengths=lengths,
        target_tokens=counts,
        supervised=sum(counts),
        masked=sum(lengths) - sum(counts),
    )
    print(json.dumps(metrics), flush=True)
    if args.check_only:
        return
    require(not args.output.exists(), "use a new output directory")
    seed = 42
    torch.manual_seed(seed)
    dtype = torch.float32 if args.device == "cpu" else torch.bfloat16
    base = AutoModelForCausalLM.from_pretrained(model_path, dtype=dtype, **options)
    config = LoraConfig(
        r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM"
    )
    model = get_peft_model(base, config).to(args.device)
    model.train()
    params = {n: p for n, p in model.named_parameters() if p.requires_grad}
    require(params and all("lora_" in name for name in params), "unexpected trainable parameters")
    before = {n: p.detach().clone() for n, p in params.items()}
    lr = 1e-4
    optimizer = torch.optim.AdamW(params.values(), lr=lr, weight_decay=0.0)
    losses = []
    for step, ((ids, labels), n) in enumerate(zip(encoded, counts, strict=True), 1):
        optimizer.zero_grad(set_to_none=True)
        # All unmasked labels are one suffix. Only materialize the logits that
        # predict this suffix, shifting input positions by one for causal LM.
        x = torch.tensor([ids[:-1]], device=args.device)
        y = torch.tensor(labels[-n:], device=args.device)
        logits = model(input_ids=x, use_cache=False, logits_to_keep=n).logits
        loss = torch.nn.functional.cross_entropy(logits[0].float(), y)
        require(torch.isfinite(loss).item(), "nonfinite loss")
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(list(params.values()), 1.0, error_if_nonfinite=True)
        require(norm.item() > 0, "zero gradient")
        optimizer.step()
        losses.append(round(loss.item(), 6))
        print(f"step {step} loss {losses[-1]} supervised {n}", flush=True)
    changed = sum(not torch.equal(p.detach(), before[name]) for name, p in params.items())
    require(changed > 0, "no LoRA tensors changed")
    metrics.update(
        seed=seed,
        device=args.device,
        dtype=str(dtype),
        python=platform.python_version(),
        versions=dict(
            torch=torch.__version__, transformers=transformers.__version__, peft=peft.__version__
        ),
        rank=config.r,
        alpha=config.lora_alpha,
        lr=lr,
        training_losses=losses,
        steps=len(losses),
        trainable=sum(p.numel() for p in params.values()),
        trainable_tensors=len(params),
        changed_tensors=changed,
    )
    args.output.mkdir(parents=True, exist_ok=False)
    model.peft_config["default"].base_model_name_or_path = MODEL
    model.peft_config["default"].revision = REVISION
    model.save_pretrained(args.output, safe_serialization=True, save_embedding_layers=False)
    (args.output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
