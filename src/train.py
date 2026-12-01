"""LoRA fine-tuning of the decoder, starting from an existing (merged) model.

Training examples are built exactly as for the released model: each report is split into
chunks (1,500 characters, 300 of overlap); one example = system prompt + chunk → the chunk
copied with XML tags around its entities. The loss is computed on the answer only.

After each epoch the LoRA adapter is saved; the starting model and every epoch are then
evaluated on dev with the full prediction pipeline (generation), and the best one is kept.
When an epoch is the best, its adapter is merged into the weights: the output folder is a full
model with the same layout as the starting one.

`cfg` holds the settings of configs/finetune.yml (see scripts/finetune.py).
"""

from __future__ import annotations

import collections
import json
import math
import shutil
import time
from pathlib import Path

from .metrics import evaluate
from .model import (
    MAX_NEW_TOKENS,
    MAX_SEQ_LENGTH,
    Decoder,
    _expand_segment_to_fit_input,
    chat_prompt,
    entities_to_xml,
    load_tokenizer,
    split_into_chunks_safe,
)
from .schema import FAMILY, LABELS

ANSWER_MARKER = "<|im_start|>assistant\n"


def log(msg):
    print(msg, flush=True)


# --------------------------------------------------------------------------- examples
def chunk_examples(doc, tokenizer):
    """Chunks of one annotated report → (chunk text, XML target) pairs."""
    text = doc["text"]
    out = []

    def n_tokens(t):
        return len(tokenizer.encode(chat_prompt(tokenizer, t), add_special_tokens=False))

    for s0, _, chunk in split_into_chunks_safe(text):
        for part in _expand_segment_to_fit_input(chunk, n_tokens, MAX_SEQ_LENGTH - MAX_NEW_TOKENS):
            if not part:
                continue
            p0 = s0 + max(chunk.find(part), 0)
            p1 = p0 + len(part)
            ents = []
            for e in doc["entities"]:
                if p0 <= e["start"] and e["end"] <= p1 and e["label"] in LABELS:
                    if not text[e["start"] : e["end"]].strip():
                        continue
                    local = {"start": e["start"] - p0, "end": e["end"] - p0, "label": e["label"]}
                    if e.get("role") and e["label"] in FAMILY:
                        local["role"] = e["role"]
                    ents.append(local)
            out.append((part, entities_to_xml(part, ents)))
    return out


def tokenize_example(tokenizer, chunk, target):
    """input_ids + labels, the prompt part masked (-100), as train_on_responses_only."""
    full = chat_prompt(tokenizer, chunk, answer=target)
    cut = full.rfind(ANSWER_MARKER)
    if cut < 0:
        raise ValueError("chat template: answer marker not found")
    cut += len(ANSWER_MARKER)
    enc = tokenizer(full, add_special_tokens=False, return_offsets_mapping=True)
    labels = [
        tok if start >= cut else -100
        for tok, (start, _) in zip(enc["input_ids"], enc["offset_mapping"])
    ]
    return {"input_ids": enc["input_ids"], "labels": labels}


def build_dataset(tokenizer, docs):
    examples, stats = [], collections.Counter()
    for d in docs:
        for chunk, target in chunk_examples(d, tokenizer):
            ex = tokenize_example(tokenizer, chunk, target)
            if len(ex["input_ids"]) > MAX_SEQ_LENGTH:
                stats["too long, skipped"] += 1
                continue
            examples.append(ex)
            stats["chunks"] += 1
    return examples, stats


class Collator:
    def __init__(self, pad_id):
        self.pad_id = pad_id

    def __call__(self, batch):
        import torch

        n = max(len(b["input_ids"]) for b in batch)
        ids = [b["input_ids"] + [self.pad_id] * (n - len(b["input_ids"])) for b in batch]
        lab = [b["labels"] + [-100] * (n - len(b["labels"])) for b in batch]
        att = [[1] * len(b["input_ids"]) + [0] * (n - len(b["input_ids"])) for b in batch]
        return {
            "input_ids": torch.tensor(ids),
            "labels": torch.tensor(lab),
            "attention_mask": torch.tensor(att),
        }


# --------------------------------------------------------------------------- evaluation
def dev_scores(decoder, dev_docs):
    preds = decoder.predict([d["text"] for d in dev_docs], progress=False)
    return evaluate([d["entities"] for d in dev_docs], preds, 1.0), preds


def _key(m):
    """Selection criterion: entity F1 (the ranking metric), then joint F1."""
    return (round(m["entity"]["f1"], 6), round(m["joint"]["f1"], 6))


# --------------------------------------------------------------------------- training
def train_lora(model_dir, out_dir, train_docs, dev_docs, cfg, device):
    import torch
    from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
    from safetensors.torch import load_file
    from transformers import Trainer, TrainingArguments

    from .model import load_model

    tokenizer = load_tokenizer(model_dir)
    tokenizer.padding_side = "right"
    train_set, tr_stats = build_dataset(tokenizer, train_docs)
    log(f"[train] {dict(tr_stats)} training examples from {len(train_docs)} reports")
    if not train_set:
        raise SystemExit("no training example")

    model = load_model(model_dir, device)
    model.config.use_cache = False
    model = get_peft_model(
        model,
        LoraConfig(
            r=cfg.lora_r,
            lora_alpha=cfg.lora_alpha,
            lora_dropout=cfg.lora_dropout,
            target_modules=list(cfg.lora_target_modules),
            task_type="CAUSAL_LM",
        ),
    )
    model.print_trainable_parameters()
    decoder = Decoder(model, load_tokenizer(model_dir), batch_size=cfg.eval_batch_size)

    def scores_now():
        model.config.use_cache = True
        m, preds = dev_scores(decoder, dev_docs)
        model.config.use_cache = False
        return m, preds

    t0 = time.perf_counter()
    with model.disable_adapter():
        start, start_preds = scores_now()
    log(
        f"[dev] starting model: entity F1 {start['entity']['f1']:.4f}, "
        f"joint F1 {start['joint']['f1']:.4f} ({time.perf_counter() - t0:.0f}s)"
    )

    work = Path(out_dir).parent / f"_{Path(out_dir).name}_training"
    use_cuda = device == "cuda"
    bf16 = use_cuda and torch.cuda.is_bf16_supported()
    steps = math.ceil(len(train_set) / (cfg.batch_size * cfg.gradient_accumulation)) * cfg.epochs
    warmup_steps = int(cfg.warmup_ratio * steps)
    args = TrainingArguments(
        output_dir=str(work),
        num_train_epochs=cfg.epochs,
        per_device_train_batch_size=cfg.batch_size,
        gradient_accumulation_steps=cfg.gradient_accumulation,
        learning_rate=cfg.lr,
        lr_scheduler_type="cosine",
        warmup_steps=warmup_steps,
        weight_decay=0.01,
        optim="adamw_torch",
        bf16=bf16,
        fp16=use_cuda and not bf16,
        gradient_checkpointing=cfg.gradient_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=10,
        save_strategy="epoch",
        save_only_model=True,
        report_to="none",
        remove_unused_columns=False,
        seed=cfg.seed,
        data_seed=cfg.seed,
        use_cpu=not use_cuda,
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_set,
        data_collator=Collator(tokenizer.pad_token_id),
    )
    t0 = time.perf_counter()
    trainer.train()
    log(f"[train] done in {time.perf_counter() - t0:.0f}s")
    del trainer  # frees the optimizer state before the evaluations
    if use_cuda:
        torch.cuda.empty_cache()
    if cfg.gradient_checkpointing:
        model.gradient_checkpointing_disable()  # generation needs the KV cache

    # choose the best of: starting model, every epoch
    ckpts = sorted(work.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
    best = {"name": "starting model", "scores": start, "ckpt": None, "preds": start_preds}
    history = [
        {
            "name": "starting model",
            "entity_f1": start["entity"]["f1"],
            "joint_f1": start["joint"]["f1"],
        }
    ]
    for i, ck in enumerate(ckpts, start=1):
        set_peft_model_state_dict(model, load_file(str(ck / "adapter_model.safetensors")))
        m, preds = scores_now()
        history.append(
            {"name": f"epoch {i}", "entity_f1": m["entity"]["f1"], "joint_f1": m["joint"]["f1"]}
        )
        log(f"[dev] epoch {i}: entity F1 {m['entity']['f1']:.4f}, joint F1 {m['joint']['f1']:.4f}")
        if _key(m) > _key(best["scores"]):
            best = {"name": f"epoch {i}", "scores": m, "ckpt": ck, "preds": preds}

    out_dir = Path(out_dir)
    if best["ckpt"] is None:
        log("[train] no epoch improves the starting model on dev: the starting model is kept")
        shutil.copytree(model_dir, out_dir, ignore=shutil.ignore_patterns(".git", ".cache"))
    else:
        log(f"[train] best: {best['name']}; merging the adapter into the weights …")
        set_peft_model_state_dict(model, load_file(str(best["ckpt"] / "adapter_model.safetensors")))
        model = model.merge_and_unload()
        model.config.use_cache = True
        model.save_pretrained(out_dir, safe_serialization=True, max_shard_size="5GB")
        load_tokenizer(model_dir).save_pretrained(out_dir)
    shutil.rmtree(work, ignore_errors=True)
    model = decoder = None  # frees the GPU memory
    if use_cuda:
        torch.cuda.empty_cache()
    (out_dir / "finetune_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    info = {"kept": best["name"], "history": history, "train_examples": dict(tr_stats)}
    return info, start_preds, best["preds"]
