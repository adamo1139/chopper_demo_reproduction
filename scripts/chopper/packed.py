"""Variable-length mmBERT attention for the pinned CUDA PyTorch 2.9 build."""

from types import MethodType
import torch
from torch.nn import functional as F


class Flash(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, cu, width, left, right):
        out, lse, rng, unused, _ = torch.ops.aten._flash_attention_forward(
            q,
            k,
            v,
            cu,
            cu,
            width,
            width,
            0.0,
            False,
            False,
            window_size_left=left,
            window_size_right=right,
        )
        ctx.save_for_backward(q, k, v, out, lse, cu, rng, unused)
        ctx.window = width, left, right
        return out

    @staticmethod
    def backward(ctx, grad):
        q, k, v, out, lse, cu, rng, unused = ctx.saved_tensors
        width, left, right = ctx.window
        dq, dk, dv = torch.ops.aten._flash_attention_backward(
            grad.contiguous(),
            q,
            k,
            v,
            out,
            lse,
            cu,
            cu,
            width,
            width,
            0.0,
            False,
            rng,
            unused,
            window_size_left=left,
            window_size_right=right,
        )
        return dq, dk, dv, None, None, None, None


def layout(ids, mask):
    """Pack in batch order. Restart rotary positions at each sequence boundary."""
    indices = mask.flatten().nonzero().flatten()
    lengths = mask.sum(1, dtype=torch.int32)
    cu = F.pad(lengths.cumsum(0, dtype=torch.int32), (1, 0))
    return (
        ids.flatten().index_select(0, indices),
        indices,
        indices.remainder(ids.size(1))[None, :],
        cu,
    )


def attention(self, hidden_states, position_ids, cu_seqlens, max_seqlen, **kwargs):
    from transformers.models.modernbert.modeling_modernbert import apply_rotary_pos_emb

    qkv = self.Wqkv(hidden_states).view(-1, 3, self.num_heads, self.head_dim)
    q, k, v = qkv.unbind(1)
    cos, sin = self.rotary_emb(qkv, position_ids)
    q, k = apply_rotary_pos_emb(q[None], k[None], cos, sin, unsqueeze_dim=2)
    result = Flash.apply(
        q[0].contiguous(),
        k[0].contiguous(),
        v.contiguous(),
        cu_seqlens,
        max_seqlen,
        *self.local_attention,
    )
    return (self.out_drop(self.Wo(result.reshape(-1, self.all_head_size))),)


def enable(encoder):
    cfg = encoder.config
    if (
        cfg.model_type != "modernbert"
        or cfg.attention_dropout
        or cfg._attn_implementation != "sdpa"
    ):
        raise ValueError(
            "Packed mode requires ModernBERT SDPA weights and zero attention dropout"
        )
    for layer in encoder.layers:
        layer.attn.forward = MethodType(attention, layer.attn)


def encode(encoder, ids, mask):
    if mask is None:
        mask = torch.ones_like(ids, dtype=torch.bool)
    tokens, indices, positions, cu = layout(ids, mask)
    hidden = encoder.embeddings(input_ids=tokens)
    for layer in encoder.layers:
        hidden = layer(
            hidden, position_ids=positions, cu_seqlens=cu, max_seqlen=ids.size(1)
        )[0]
    hidden = encoder.final_norm(hidden)
    restored = hidden.new_zeros(ids.numel(), hidden.shape[-1])
    return restored.index_copy_(0, indices, hidden).view(*ids.shape, -1)


def check(device, head_dim, radius):
    """Test actual forward and backward kernels, including sequence isolation."""
    lengths = [193, 79, 17]
    cu = torch.tensor([0, 193, 272, 289], dtype=torch.int32, device=device)
    gen = torch.Generator(device=device).manual_seed(7)

    def sample():
        return torch.randn(
            sum(lengths),
            2,
            head_dim,
            dtype=torch.bfloat16,
            device=device,
            generator=gen,
        )

    for window in (-1, radius):
        inputs = [sample().requires_grad_() for _ in range(3)]
        grad = sample()
        actual = Flash.apply(*inputs, cu, max(lengths), window, window)
        chunks = []
        for q, k, v in zip(*(x.float().split(lengths) for x in inputs)):
            pos = torch.arange(len(q), device=device)
            scores = q.transpose(0, 1) @ k.permute(1, 2, 0) / head_dim**0.5
            if window >= 0:
                scores = scores.masked_fill(
                    (pos[:, None] - pos[None, :]).abs() > window, -torch.inf
                )
            chunks.append((scores.softmax(-1) @ v.transpose(0, 1)).transpose(0, 1))
        expected = torch.cat(chunks)
        for name, x, y in zip(
            ("output", "dq", "dk", "dv"),
            (actual, *torch.autograd.grad(actual, inputs, grad)),
            (expected, *torch.autograd.grad(expected, inputs, grad.float())),
        ):
            relative = (x.float() - y.float()).norm() / y.float().norm()
            if not (relative < 0.025).item():
                raise RuntimeError(
                    f"Packed attention check failed for {window=} {name}: {relative.item()}"
                )


@torch.no_grad()
def verify_encoder(encoder, device):
    """Compare real nonpadding hidden states before installing the packed path."""
    ids = torch.arange(5, 5 + 2 * 151, device=device).view(2, 151)
    mask = torch.arange(151, device=device)[None, :] < torch.tensor(
        [[151], [53]], device=device
    )
    ids = ids.masked_fill(~mask, encoder.config.pad_token_id)
    training = encoder.training
    encoder.eval()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        ref = (
            encoder(input_ids=ids, attention_mask=mask).last_hidden_state[mask].float()
        )
        enable(encoder)
        result = encode(encoder, ids, mask)[mask].float()
    encoder.train(training)
    relative = (ref - result).norm() / ref.norm()
    if not (relative < 0.08).item():
        raise RuntimeError(
            f"Packed encoder sanity check failed: relative L2 {relative.item()}"
        )
