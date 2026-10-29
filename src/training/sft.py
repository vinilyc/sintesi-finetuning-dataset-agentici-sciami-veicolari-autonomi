"""Supervised fine-tuning (LoRA) of the decision model with TRL.

Used for round 0 (Phase 2 dataset) and for every self-improvement round, which
continues from the adapter of the incumbent model.  The loss covers the
assistant answer only (prompt/completion format).
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import torch
from datasets import Dataset
from peft import LoraConfig, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

from src.training.config import LoraSettings, ModelSettings
from src.training.data import prompt_completion

ADAPTER = "adapter"
TRAIN_LOG = "train_log.json"


def fits(samples: list[dict[str, Any]], tokenizer, max_length: int) -> list[dict[str, Any]]:
    """Samples whose whole conversation fits in ``max_length`` tokens (TRL would truncate the answer)."""
    texts = [tokenizer.apply_chat_template(s["messages"], tokenize=False) for s in samples]
    lengths = [len(ids) for ids in tokenizer(texts, add_special_tokens=False)["input_ids"]]
    return [s for s, n in zip(samples, lengths) if n <= max_length]


def train(samples: list[dict[str, Any]], out_dir: Path, model: ModelSettings, lora: LoraSettings, *,
          epochs: float, learning_rate: float, batch_size: int = 4, grad_accum: int = 4,
          warmup_ratio: float = 0.03, seed: int = 42, init_adapter: Path | None = None) -> dict[str, Any]:
    """Fine-tune and save the LoRA adapter in ``out_dir/adapter``; returns the training summary."""
    out_dir = Path(out_dir)
    tokenizer = AutoTokenizer.from_pretrained(model.base)
    kept = fits(samples, tokenizer, model.max_length)
    dataset = Dataset.from_list([prompt_completion(s) for s in kept])

    base = AutoModelForCausalLM.from_pretrained(model.base, dtype=torch.bfloat16, attn_implementation="sdpa")
    peft_config = None
    if init_adapter is not None:  # continue training the incumbent adapter
        base = PeftModel.from_pretrained(base, str(init_adapter), is_trainable=True)
    else:
        peft_config = LoraConfig(r=lora.r, lora_alpha=lora.alpha, lora_dropout=lora.dropout,
                                 target_modules=lora.target_modules, task_type="CAUSAL_LM")
    args = SFTConfig(
        output_dir=str(out_dir / "checkpoints"),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=grad_accum,
        learning_rate=learning_rate,
        lr_scheduler_type="cosine",
        warmup_steps=warmup_ratio,  # a float in [0, 1) is a ratio of the total steps
        bf16=True,
        gradient_checkpointing=True,
        max_length=model.max_length,
        train_sampling_strategy="group_by_length",  # similar lengths per batch: less padding
        logging_steps=20,
        save_strategy="no",
        report_to="none",
        seed=seed,
    )
    trainer = SFTTrainer(model=base, args=args, train_dataset=dataset, processing_class=tokenizer,
                         peft_config=peft_config)
    start = time.perf_counter()
    result = trainer.train()
    trainer.save_model(str(out_dir / ADAPTER))
    tokenizer.save_pretrained(str(out_dir / ADAPTER))
    summary = {
        "base": model.base,
        "init_adapter": None if init_adapter is None else str(init_adapter),
        "samples": len(samples),
        "samples_used": len(kept),
        "dropped_too_long": len(samples) - len(kept),
        "epochs": epochs,
        "learning_rate": learning_rate,
        "effective_batch": batch_size * grad_accum,
        "steps": result.global_step,
        "train_loss": round(result.training_loss, 5),
        "wall_time_s": round(time.perf_counter() - start, 1),
        "log_history": trainer.state.log_history,
    }
    (out_dir / TRAIN_LOG).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    del trainer, base
    torch.cuda.empty_cache()
    return summary
