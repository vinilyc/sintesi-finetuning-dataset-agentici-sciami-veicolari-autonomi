"""Loading of the base language model, in bf16 or quantized to 4 bits (QLoRA).

``nf4`` (Dettmers et al., 2023): the frozen base weights are stored as 4-bit NormalFloat with double
quantization and dequantized to bf16 on the fly; the LoRA adapter stays in bf16.  A 3.8B model
(Phi-3-mini, ~7.6 GB in bf16) then takes ~2.3 GB of GPU memory, so training and inference fit in the
8 GB of an RTX 3070.
"""

from __future__ import annotations

from typing import Literal

import torch
from transformers import AutoConfig, AutoModelForCausalLM, BitsAndBytesConfig

Quantization = Literal["none", "nf4"]


def load_config(base: str):
    """Model configuration, with full causal attention over the context.

    Phi-3-mini-4k declares ``sliding_window: 2047``: Microsoft's reference code applied it only in its
    flash-attention path (SDPA and eager attended to all of the 4096 positions), while Transformers 5
    applies it everywhere.  Prompts of congested intersections exceed 2047 tokens, and the closed-loop
    decoder builds full causal masks, so training and inference both use full attention.
    """
    config = AutoConfig.from_pretrained(base)
    if config.model_type == "phi3":
        config.sliding_window = None
    return config


def load_causal_lm(base: str, quantization: Quantization = "none"):
    """The base model with SDPA attention; ``nf4`` places it on the current CUDA device (4-bit weights)."""
    kwargs = {"config": load_config(base), "dtype": torch.bfloat16, "attn_implementation": "sdpa"}
    if quantization == "nf4":
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16)
        kwargs["device_map"] = {"": torch.cuda.current_device()}
    return AutoModelForCausalLM.from_pretrained(base, **kwargs)


def stop_token_ids(tokenizer, model) -> list[int]:
    """End-of-turn tokens of the chat template: the tokenizer EOS plus those of the generation config
    (Qwen2.5: ``<|im_end|>``, ``<|endoftext|>``; Phi-3: ``<|end|>``, ``<|endoftext|>``, ``<|assistant|>``)."""
    ids = {tokenizer.eos_token_id}
    configured = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
    ids.update(configured if isinstance(configured, list) else [configured])
    return sorted(i for i in ids if i is not None)
