"""Right-padded training with the same per-example objective as the serial trainer."""

import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence


def collate(rows, pad, device):
    lengths = torch.tensor([len(e["input_ids"]) for _, e, *_ in rows])
    ids = pad_sequence(
        [torch.tensor(e["input_ids"]) for _, e, *_ in rows],
        batch_first=True,
        padding_value=pad,
    )
    mask = torch.arange(ids.size(1))[None, :] < lengths[:, None]
    y = pad_sequence([r[2] for r in rows], batch_first=True)
    dec = torch.tensor([r[3] for r in rows])
    hop = pad_sequence([r[4] for r in rows], batch_first=True)
    return tuple(x.to(device) for x in (ids, mask, y, dec, hop))


def losses(kl, dl, mask, y, dec, hop, keep_w, hop_w):
    b = F.binary_cross_entropy_with_logits(kl.float(), y, reduction="none")
    pos = mask & (y > 0)
    neg = mask & ~pos
    weights = pos * (1 + (hop_w - 1) * hop)
    positive = (b * weights).sum(1) / weights.sum(1).clamp_min(1e-12)
    negative = (b * neg).sum(1) / neg.sum(1).clamp_min(1)
    lk = torch.where(pos.any(1), keep_w * positive + (1 - keep_w) * negative, negative)
    # Serial weighted cross entropy divides out the one target's weight.
    ld = F.cross_entropy(dl.float(), dec, reduction="none")
    return lk, ld


@torch.no_grad()
def statistics(kl, mask, y, lk, ld):
    q = kl > 0
    t = y > 0
    return torch.stack(
        [
            lk,
            ld,
            mask.sum(1),
            (mask & q & t).sum(1),
            (mask & q & ~t).sum(1),
            (mask & ~q & t).sum(1),
            (mask & ~q & ~t).sum(1),
        ],
        dim=1,
    ).tolist()
