"""Batched greedy decoding of the decision model, fast enough for the closed loop.

In the closed loop every agent asks the model for a decision every 0.5 s of
simulated time.  With the plain ``generate`` of Transformers a small model is
dominated by the Python/kernel-launch overhead of each decoding step (about
60 ms per token on an RTX 3070, whatever the batch size).  :class:`GraphDecoder`
removes it by recording one decoding step in a CUDA graph per batch size:

* the KV cache is a fixed-size :class:`StaticCache`, so tensors keep their addresses;
* the attention mask is passed as an additive 4-D tensor, updated in place;
* the prompt is prefilled with ordinary forward passes, then the graph is replayed once per token.

The memory traffic of a step is kept to what the batch needs:

* attention reads only the first ``length`` positions of the cache, the smallest
  bucket holding prompt + answer (one graph per batch size and length, same cache);
* the 14 query heads of Qwen2.5 share 2 key/value heads: in a decoding step
  :func:`_gqa_attention` attends without copying K/V per head (the SDPA path of
  Transformers repeats them whenever a mask is given: ~4x slower steps on an L40).

Decoding is greedy, so the result equals ``generate(do_sample=False)``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import torch
from transformers import AttentionInterface, AutoModelForCausalLM, AutoTokenizer, StaticCache
from transformers.integrations.sdpa_attention import sdpa_attention_forward
from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS, eager_mask

from src.training.config import InferenceSettings
from src.training.models import load_causal_lm, stop_token_ids

NEG = -1e9  # additive mask value of hidden positions (finite: no NaN for fully masked padding rows)
GQA_ATTENTION = "gqa_additive"


def _gqa_attention(module, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor,
                   attention_mask: torch.Tensor, scaling: float | None = None, dropout: float = 0.0,
                   **kwargs) -> tuple[torch.Tensor, None]:
    """Attention with an additive mask over the first ``mask width`` keys.

    query [B, H, Q, D], key/value [B, KVH, K, D] -> output [B, Q, H, D].  A prompt
    (Q > 1) goes to the memory-efficient SDPA kernel.  A decoding step (Q = 1) is
    bandwidth-bound: the heads of a group become rows of one matrix product against
    their K/V head, as in eager attention (softmax in float32) but without
    materialising the repeated keys and values.
    """
    b, h, q, d = query.shape
    kvh, length = key.shape[1], attention_mask.shape[-1]
    k, v = key[:, :, :length], value[:, :, :length]
    if q > 1:
        return sdpa_attention_forward(module, query, k, v, attention_mask, dropout=dropout, scaling=scaling,
                                      **kwargs)
    rep = h // kvh
    scores = torch.matmul(query.reshape(b, kvh, rep * q, d), k.transpose(-1, -2))
    scores = scores.view(b, kvh, rep, q, length) * (scaling if scaling is not None else d ** -0.5)
    scores = scores + attention_mask[:, :, None]  # [B, 1, Q, L] -> [B, 1, 1, Q, L]
    probs = torch.softmax(scores, dim=-1, dtype=torch.float32).to(query.dtype)
    out = torch.matmul(probs.view(b, kvh, rep * q, length), v)
    return out.view(b, h, q, d).transpose(1, 2).contiguous(), None


AttentionInterface.register(GQA_ATTENTION, _gqa_attention)
ALL_MASK_ATTENTION_FUNCTIONS.register(GQA_ATTENTION, eager_mask)  # masks built by Transformers: additive too


@dataclass
class _Slot:
    """Static buffers and recorded decoding steps for one batch size."""

    cache: StaticCache
    ids: torch.Tensor  # [B, 1] last generated token
    positions: torch.Tensor  # [B, 1] rotary position of that token
    mask: torch.Tensor  # [B, 1, 1, cache_len] additive attention mask
    logits: dict[int, torch.Tensor] = field(default_factory=dict)  # attended length -> [B, V] output of its graph
    graphs: dict[int, torch.cuda.CUDAGraph] = field(default_factory=dict)


class GraphDecoder:
    def __init__(self, model, eos_ids: list[int], pad_id: int, cache_len: int, max_new_tokens: int,
                 max_batch: int, use_graphs: bool = True, single_bucket: bool = False) -> None:
        model.set_attn_implementation(GQA_ATTENTION)
        self.model = model
        self.eos = torch.tensor(eos_ids, device=model.device)
        self.pad_id = pad_id
        self.cache_len = cache_len
        self.max_new = max_new_tokens
        self.max_batch = max_batch
        self.use_graphs = use_graphs and model.device.type == "cuda"
        self.buckets = [] if single_bucket else [b for b in (1, 2, 4, 8, 16, 32, 64) if b < max_batch]
        self.buckets.append(max_batch)  # a partial batch is padded to the next bucket
        self.lengths = [n for n in (512, 1024, 2048, 4096, 8192) if n < cache_len] + [cache_len]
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
        length = next(n for n in self.lengths if n >= width + self.max_new)  # attended cache positions
        slot = self._slot(bucket)
        self._graph(slot, length)  # recorded before the prefill: warm-up steps write into the cache

        # prefill: causal + padding mask over the attended positions
        self._reset(slot)
        keys = torch.zeros((bucket, self.cache_len), dtype=torch.bool, device=device)
        keys[:, :width] = valid
        causal = torch.ones((width, length), dtype=torch.bool, device=device).tril()
        allowed = causal[None] & keys[:, None, :length]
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
            logits = self._step(slot, length)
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
        self._forward(slot, self.cache_len)  # initialises the cache tensors (lazy) before any recording
        self._slots[bucket] = slot
        return slot

    def _graph(self, slot: _Slot, length: int) -> None:
        """Record the decoding step of ``slot`` attending ``length`` cache positions (once)."""
        if not self.use_graphs or length in slot.graphs:
            return
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(2):  # warm-up outside the graph, as required by CUDA graph capture
                self._forward(slot, length)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            slot.logits[length] = self._forward(slot, length)
        slot.graphs[length] = graph

    def _forward(self, slot: _Slot, length: int) -> torch.Tensor:
        return self.model(input_ids=slot.ids, attention_mask=slot.mask[..., :length], position_ids=slot.positions,
                          past_key_values=slot.cache, use_cache=True).logits[:, -1]

    def _step(self, slot: _Slot, length: int) -> torch.Tensor:
        if length not in slot.graphs:
            return self._forward(slot, length)
        slot.graphs[length].replay()
        return slot.logits[length]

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
        from peft import PeftModel

        self.name = str(adapter) if adapter else base
        self.tokenizer = AutoTokenizer.from_pretrained(adapter or base)
        if settings.gpu_memory_fraction is not None and device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.set_per_process_memory_fraction(settings.gpu_memory_fraction)
        if settings.quantization == "nf4":  # 4-bit base as in QLoRA training, adapter kept unmerged
            model = load_causal_lm(base, "nf4")
            if adapter:
                model = PeftModel.from_pretrained(model, str(adapter))
            self.model = model.eval()
        else:
            model = load_causal_lm(base)
            if adapter:
                model = PeftModel.from_pretrained(model, str(adapter)).merge_and_unload()
            self.model = model.to(device).eval()
        tok = self.tokenizer
        self.decoder = GraphDecoder(self.model, stop_token_ids(tok, self.model), tok.pad_token_id or tok.eos_token_id,
                                    settings.cache_len, settings.max_new_tokens, settings.max_batch,
                                    use_graphs and settings.cuda_graphs, settings.single_bucket)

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
