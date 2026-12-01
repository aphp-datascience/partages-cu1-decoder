"""Fine-tune the decoder (LoRA) on your own annotated reports.

    python -m scripts.finetune --train my_annotations/ --output models/my-model

Steps:
1. split the annotated reports into train / dev (or use --dev);
2. build the training examples (chunks of 1,500 characters → chunk copied with XML tags);
3. measure the starting model on dev;
4. train a LoRA adapter, saved after each epoch;
5. measure every epoch on dev, keep the best one (or the starting model if no epoch is better)
   and merge it into the weights.

Settings are read from configs/finetune.yml (or --config); any of them can be overridden on the
command line, e.g. --epochs 2. The output folder is a full model with the same layout as the
starting one: it works with scripts/predict.py, scripts/evaluate.py, and can be fine-tuned again.
Nothing leaves the machine; only aggregated metrics are written.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.data import describe, has_gold, load_documents, split
from src.metrics import headline, score, summary_line
from src.model import DEFAULT_MODEL, resolve_model
from src.train import log, train_lora

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "finetune.yml"
# setting name → keys in the config file
SETTINGS = {
    "dev_ratio": ("dev_ratio",),
    "seed": ("seed",),
    "device": ("device",),
    "lora_r": ("lora", "r"),
    "lora_alpha": ("lora", "alpha"),
    "lora_dropout": ("lora", "dropout"),
    "lora_target_modules": ("lora", "target_modules"),
    "epochs": ("epochs",),
    "batch_size": ("batch_size",),
    "gradient_accumulation": ("gradient_accumulation",),
    "lr": ("lr",),
    "warmup_ratio": ("warmup_ratio",),
    "gradient_checkpointing": ("gradient_checkpointing",),
    "eval_batch_size": ("eval_batch_size",),
}
CLI = {  # settings that can be overridden on the command line
    "dev_ratio": float,
    "seed": int,
    "device": str,
    "lora_r": int,
    "lora_alpha": int,
    "epochs": int,
    "batch_size": int,
    "gradient_accumulation": int,
    "lr": float,
    "eval_batch_size": int,
}


def load_settings(args):
    """Settings from the YAML config, overridden by the options given on the command line."""
    import yaml

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8")) or {}
    for name, keys in SETTINGS.items():
        if getattr(args, name, None) is not None:
            continue
        value = cfg
        for k in keys:
            value = value.get(k) if isinstance(value, dict) else None
        if value is None and name != "device":
            raise SystemExit(f"{args.config}: missing setting {'.'.join(keys)}")
        setattr(args, name, value)
    return args


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"starting model folder or Hugging Face repository id (default: {DEFAULT_MODEL})",
    )
    ap.add_argument("--train", required=True, help="annotated reports (CAS .json folder or .jsonl)")
    ap.add_argument("--dev", default=None, help="annotated dev reports (default: part of --train)")
    ap.add_argument("--output", required=True, help="output model folder (must not exist)")
    ap.add_argument("--config", default=str(DEFAULT_CONFIG), help="settings (YAML)")
    g = ap.add_argument_group("override a setting of the config file")
    for name, typ in CLI.items():
        g.add_argument("--" + name.replace("_", "-"), type=typ, dest=name)
    args = load_settings(ap.parse_args())

    import torch

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if device == "cpu":
        log("warning: no GPU, fine-tuning an 8B model on CPU is extremely slow")
    src, out = resolve_model(args.model), Path(args.output)
    if out.exists():
        raise SystemExit(f"{out} already exists: choose another --output")
    train_docs = load_documents(args.train)
    if not has_gold(train_docs):
        raise SystemExit("--train must contain annotations")
    if args.dev:
        dev_docs = load_documents(args.dev)
    else:
        train_docs, dev_docs = split(train_docs, args.dev_ratio, args.seed)
    log(f"device: {device}")
    log("settings: " + ", ".join(f"{k}={getattr(args, k)}" for k in SETTINGS))
    log(f"train: {json.dumps(describe(train_docs), ensure_ascii=False)}")
    log(f"dev:   {json.dumps(describe(dev_docs), ensure_ascii=False)}")
    if len(dev_docs) < 10:
        log("warning: fewer than 10 dev reports, the choice of the best epoch will be noisy")

    out.parent.mkdir(parents=True, exist_ok=True)
    info = {
        "started_from": str(src),
        "settings": {k: getattr(args, k) for k in SETTINGS},
        "train": describe(train_docs),
        "dev": describe(dev_docs),
    }
    info["training"], start_preds, best_preds = train_lora(
        src, out, train_docs, dev_docs, args, device
    )

    log("\n=== starting and fine-tuned models on dev")
    gold = [d["entities"] for d in dev_docs]
    before, after = score(gold, start_preds), score(gold, best_preds)
    for name in ("strict", "overlap"):
        log(f"\nmatching: {before[name]['matching']}")
        log(summary_line("starting model", before[name]))
        log(summary_line("fine-tuned model", after[name]))
    info["dev_metrics"] = {"starting": headline(before), "finetuned": headline(after)}
    (out / "finetune_report.json").write_text(
        json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    log(f"\nmodel → {out}  (report: {out / 'finetune_report.json'})")


if __name__ == "__main__":
    main()
