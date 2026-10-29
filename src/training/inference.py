"""Batched greedy decoding of the decision model, fast enough for the closed loop.

In the closed loop every agent asks the model for a decision every 0.5 s of
simulated time.  With the plain ``generate`` of Transformers a small model is
dominated by the Python/kernel-launch overhead of each decoding step (about
60 ms per token on an RTX 3070, whatever the batch size).  :class:`GraphDecoder`
removes it by recording one decoding step in a CUDA graph per batch size:

* the KV cache is a fixed-size :class:`StaticCache`, so tensors keep their addresses;
* the attention mask is passed as an additive 4-D tensor, updated in place;
* the prompt is prefilled with an ordinary forward pass, then the graph is replayed once per token.

Decoding is greedy, so the result equals ``generate(do_sample=False)``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, StaticCache

from src.training.config import InferenceSettings

NEG = -1e9  # additive mask value of hidden positions (finite: no NaN for fully masked padding rows)


@dataclass
class _Slot:
    """Static buffers and recorded decoding step for one batch size."""

    cache: StaticCache
    ids: torch.Tensor  # [B, 1] last generated token
    positions: torch.Tensor  # [B, 1] rotary position of that token
    mask: torch.Tensor  # [B, 1, 1, L] additive attention mask
    logits: torch.Tensor | None = None  # [B, V] output of the recorded step
    graph: torch.cuda.CUDAGraph | None = None


class GraphDecoder:
    def __init__(self, model, eos_ids: list[int], pad_id: int, cache_len: int, max_new_tokens: int,
                 max_batch: int, use_graphs: bool = True) -> None:
        self.model = model
        self.eos = torch.tensor(eos_ids, device=model.device)
        self.pad_id = pad_id
        self.cache_len = cache_len
        self.max_new = max_new_tokens
        self.max_batch = max_batch
        self.use_graphs = use_graphs and model.device.type == "cuda"
        self.buckets = [b for b in (1, 2, 4, 8, 16, 32, 64) if b < max_batch] + [max_batch]
        self._slots: dict[int, _Slot] = {}

    @property
    def max_prompt(self) -> int:
        return self.cache_len - self.max_new

    @torch.no_grad()
    def generate(self, prompts: list[list[int]]) -> list[list[int] | None]:
        """Greedy continuation of each prompt (token ids), without the EOS; None if the prompt is too long."""
        results: list[list[int] | None] = [None] * len(prompts)
        order = sorted((i for i, p in enumerate(prompts) if len(p) <= self.max_prompt), key=lambda i: len(prompts[i]))
        for start in range(0, len(order), self.max_batch):
            chunk = order[start:start + self.max_batch]
            for i, tokens in zip(chunk, self._generate_chunk([prompts[i] for i in chunk])):
                results[i] = tokens
        return results

    def _generate_chunk(self, prompts: list[list[int]]) -> list[list[int]]:
        n = len(prompts)
        bucket = next(b for b in self.buckets if b >= n)
        rows = prompts + [prompts[-1]] * (bucket - n)  # padding rows repeat the last prompt
        width = max(len(p) for p in rows)
        device = self.model.device
        ids = torch.full((bucket, width), self.pad_id, dtype=torch.long, device=device)
        valid = torch.zeros((bucket, width), dtype=torch.bool, device=device)
        for r, p in enumerate(rows):  # left padding: the last prompt token is at column width - 1
            ids[r, width - len(p):] = torch.tensor(p, device=device)
            valid[r, width - len(p):] = True
        lengths = valid.sum(1, keepdim=True)
        slot = self._slot(bucket)

        # prefill: causal + padding mask over the whole static cache
        self._reset(slot)
        keys = torch.zeros((bucket, self.cache_len), dtype=torch.bool, device=device)
        keys[:, :width] = valid
        causal = torch.ones((width, self.cache_len), dtype=torch.bool, device=device).tril()
        allowed = causal[None] & keys[:, None, :]
        prefill_mask = torch.where(allowed, 0.0, NEG).to(self.model.dtype)[:, None]
        out = self.model(input_ids=ids, attention_mask=prefill_mask, position_ids=(valid.cumsum(1) - 1).clamp(min=0),
                         past_key_values=slot.cache, use_cache=True, logits_to_keep=1)
        token = out.logits[:, -1].argmax(-1, keepdim=True)
        del out, prefill_mask, allowed

        slot.mask.copy_(torch.where(keys, 0.0, NEG).to(self.model.dtype)[:, None, None])
        generated = [token]
        done = torch.isin(token, self.eos)
        for i in range(self.max_new - 1):
            slot.ids.copy_(token)
            slot.positions.copy_(lengths + i)
            slot.mask[:, 0, 0, width + i] = 0.0
            logits = self._step(slot)
            token = logits.argmax(-1, keepdim=True)
            generated.append(token)
            done |= torch.isin(token, self.eos)
            if i % 8 == 7 and bool(done[:n].all()):
                break
        out_ids = torch.cat(generated, 1)[:n].tolist()
        eos = set(self.eos.tolist())
        return [row[:next((k for k, t in enumerate(row) if t in eos), len(row))] for row in out_ids]

    # -- static buffers and CUDA graphs ------------------------------------ #

    def _slot(self, bucket: int) -> _Slot:
        if bucket in self._slots:
            return self._slots[bucket]
        device, dtype = self.model.device, self.model.dtype
        slot = _Slot(
            cache=StaticCache(config=self.model.config, max_cache_len=self.cache_len),
            ids=torch.zeros((bucket, 1), dtype=torch.long, device=device),
            positions=torch.zeros((bucket, 1), dtype=torch.long, device=device),
            mask=torch.full((bucket, 1, 1, self.cache_len), NEG, dtype=dtype, device=device),
        )
        slot.mask[..., 0] = 0.0
        self._forward(slot)  # initialises the cache tensors (lazy) before any recording
        if self.use_graphs:
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(2):  # warm-up outside the graph, as required by CUDA graph capture
                    self._forward(slot)
            torch.cuda.current_stream().wait_stream(stream)
            slot.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(slot.graph):
                slot.logits = self._forward(slot)
        self._slots[bucket] = slot
        return slot

    def _forward(self, slot: _Slot) -> torch.Tensor:
        return self.model(input_ids=slot.ids, attention_mask=slot.mask, position_ids=slot.positions,
                          past_key_values=slot.cache, use_cache=True).logits[:, -1]

    def _step(self, slot: _Slot) -> torch.Tensor:
        if slot.graph is None:
            return self._forward(slot)
        slot.graph.replay()
        return slot.logits

    @staticmethod
    def _reset(slot: _Slot) -> None:
        # The static layers write at their own position counter (a tensor, so recorded graphs follow it).
        # Stale keys beyond the counter are hidden by the mask, so only the counters are reset.
        for layer in slot.cache.layers:
            layer.cumulative_length.fill_(0)


class DecisionModel:
    """Base model + LoRA adapter (merged) answering chat prompts in batch."""

    def __init__(self, base: str, adapter: str | Path | None, settings: InferenceSettings,
                 device: str = "cuda", use_graphs: bool = True) -> None:
        self.name = str(adapter) if adapter else base
        self.tokenizer = AutoTokenizer.from_pretrained(adapter or base)
        model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16, attn_implementation="sdpa")
        if adapter:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, str(adapter)).merge_and_unload()
        self.model = model.to(device).eval()
        tok = self.tokenizer
        eos = {tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")} - {None}
        self.decoder = GraphDecoder(self.model, sorted(eos), tok.pad_token_id or tok.eos_token_id,
                                    settings.cache_len, settings.max_new_tokens, settings.max_batch, use_graphs)

    def encode(self, messages: list[dict[str, str]]) -> list[int]:
        return self.tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                                  return_dict=False)

    def complete(self, conversations: list[list[dict[str, str]]]) -> list[str | None]:
        """Answer of the model to each conversation (system + user); None if the prompt does not fit."""
        prompts = [self.encode(c) for c in conversations]
        outputs = self.decoder.generate(prompts)
        return [None if o is None else self.tokenizer.decode(o, skip_special_tokens=True) for o in outputs]

    def close(self) -> None:
        self.decoder._slots.clear()
        del self.model
        torch.cuda.empty_cache()
