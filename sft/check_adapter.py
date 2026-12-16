"""Reload a saved LoRA adapter and measure teacher-forced loss on its training rows."""

import argparse
import json
from pathlib import Path

from .data import require
from .train import MODEL, REVISION, encode, load_rows


def main():
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=Path("local-data/sft"))
    ap.add_argument("--adapter", type=Path, default=Path("local-data/adapter"))
    ap.add_argument("--local-model", type=Path)
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda", "mps"])
    args = ap.parse_args()
    rows, digest = load_rows(args.data)
    run = json.loads((args.adapter / "metrics.json").read_text())
    require(run["train_sha256"] == digest and run["revision"] == REVISION, "run mismatch")
    model_path = args.local_model or MODEL
    kwargs = {"local_files_only": True} if args.local_model else {"revision": REVISION}
    tokenizer = AutoTokenizer.from_pretrained(model_path, **kwargs)
    encoded = [encode(row, tokenizer, max(run["sequence_lengths"])) for row in rows]
    dtype = torch.float32 if args.device == "cpu" else torch.bfloat16
    base = AutoModelForCausalLM.from_pretrained(model_path, dtype=dtype, **kwargs)
    model = PeftModel.from_pretrained(base, args.adapter, local_files_only=True).to(args.device)
    model.eval()

    @torch.inference_mode()
    def nll():
        total = 0.0
        tokens = 0
        for ids, labels in encoded:
            n = sum(i != -100 for i in labels)
            x = torch.tensor([ids[:-1]], device=args.device)
            y = torch.tensor(labels[-n:], device=args.device)
            logits = model(input_ids=x, use_cache=False, logits_to_keep=n).logits
            loss = torch.nn.functional.cross_entropy(logits[0].float(), y, reduction="sum")
            require(torch.isfinite(loss).item(), "nonfinite NLL")
            total += loss.item()
            tokens += n
        require(tokens == run["supervised"], "label count changed")
        return round(total / tokens, 6)

    with model.disable_adapter():
        before = nll()
    after = nll()
    require(before != after, "no measurable adapter effect")
    print(
        json.dumps(
            dict(
                split="train",
                device=args.device,
                train_sha256=digest,
                tokens=run["supervised"],
                base_nll=before,
                reloaded_adapter_nll=after,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
