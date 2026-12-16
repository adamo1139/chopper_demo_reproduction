"""Optimizations for one mmBERT example per rank and one backward per step."""

import numpy as np
import torch
import torch.distributed as dist


def token_flags(mask, offsets):
    """Count marked characters in each half-open token interval."""
    offsets = np.asarray(offsets, dtype=np.int64)
    prefix = np.empty(len(mask) + 1, dtype=np.int64)
    prefix[0] = 0
    np.cumsum(mask, out=prefix[1:])
    return torch.from_numpy(
        (prefix[offsets[:, 1]] > prefix[offsets[:, 0]]).astype(np.float32)
    )


def separate_embeddings(model):
    # Only this untied lookup table may be excluded from DDP reduction.
    enc = model.enc
    if enc.config.model_type != "modernbert":
        raise ValueError("Fast reduction requires the mmBERT encoder")
    table = enc.embeddings.tok_embeddings
    if (
        not isinstance(table, torch.nn.Embedding)
        or table.sparse
        or table.max_norm is not None
    ):
        raise ValueError("Expected a standard dense embedding lookup")
    key = "enc.embeddings.tok_embeddings.weight"
    names = [
        name
        for name, p in model.named_parameters(remove_duplicate=False)
        if p is table.weight
    ]
    if names != [key]:
        raise ValueError(f"Unexpected or shared embedding weights: {names}")
    dist.broadcast(table.weight.detach(), src=0)
    model._ddp_params_and_buffers_to_ignore = {key}
    return table.weight


def shared_ids(ids, max_len, world):
    # Same collective size even for unequal sequence lengths. Use
    # zero padding, adding at most one unused row.
    padded = torch.nn.functional.pad(ids.flatten(), (0, max_len - ids.numel()))
    gathered = padded.new_empty(world * max_len)
    dist.all_gather_into_tensor(gathered, padded)
    return gathered.unique(sorted=True)


@torch.no_grad()
def reduce_rows(grad, ids, world, verify=False):
    # Lookup backward already sums repeated IDs locally. All other rows
    # are zero, including any inactive rank's entire last-batch gradient.
    if verify:
        reference = grad.clone().div_(world)
        dist.all_reduce(reference)
    selected = grad.index_select(0, ids).div_(world)
    dist.all_reduce(selected)
    grad.zero_().index_copy_(0, ids, selected)
    if verify:
        # Different NCCL message sizes may choose different BF16 summation orders.
        diff = reference.index_select(0, ids).float() - selected.float()
        reference.index_fill_(0, ids, 0)
        if reference.count_nonzero().item():
            raise RuntimeError("Embedding reduction omitted nonzero rows")
        if not (diff.norm() <= 0.016 * selected.float().norm()).item():
            raise RuntimeError("Embedding reduction differs from dense reference")
    # Keep a dense gradient so AdamW still updates momentum on absent rows.


def gpu_masks(mask, dtype, radius):
    """Match ModernBERT SDPA's additive masks, broadcasting global key padding."""
    positions = torch.arange(mask.size(1), device=mask.device, dtype=torch.int32)
    nearby = (positions[:, None] - positions[None, :]).abs_() <= radius
    global_keys = torch.zeros_like(mask, dtype=dtype).masked_fill_(
        ~mask.bool(), torch.finfo(dtype).min
    )
    global_keys = global_keys[:, None, None, :]
    local = global_keys.masked_fill(~nearby, torch.finfo(dtype).min)
    return global_keys, local


def use_gpu_masks(encoder):
    from types import MethodType

    if (
        encoder.config.model_type != "modernbert"
        or encoder.config._attn_implementation != "sdpa"
    ):
        raise ValueError("--gpu-mask needs ModernBERT with SDPA")

    def update(self, attention_mask, output_attentions=False):
        if output_attentions:
            raise ValueError("GPU mask path does not return attention weights")
        return gpu_masks(attention_mask, self.dtype, self.config.local_attention // 2)

    encoder._update_attention_mask = MethodType(update, encoder)
