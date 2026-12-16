"""Model-free checks of padding, losses and gradient accumulation."""

from pathlib import Path
import sys
import torch
from torch.nn import functional as F
from train_ddp import command

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/chopper"))
from ddp_rows import batches
import microbatch

for world in (1, 4):
    for mb in (1, 2, 4):
        for size in range(1, 35):
            seen = []
            for ranks in zip(
                *(batches(size, world, r, 0, mb) for r in range(world)), strict=True
            ):
                for i, active, step in ranks:
                    if active:
                        seen.extend(range(i, min(i + mb, size)))
                assert len(seen) == step
            assert seen == list(range(size))

rows = [
    (
        None,
        {"input_ids": list(range(len(y)))},
        torch.tensor(y).float(),
        i % 2,
        torch.tensor(y).float(),
    )
    for i, y in enumerate([[0, 1, 1, 0], [0, 0], [1, 0, 0], [0, 1, 0, 0, 0]])
]
torch.manual_seed(3)
for size in range(1, 5):
    ids, mask, y, dec, hop = microbatch.collate(rows[:size], 0, "cpu")
    k = torch.randn(y.shape, requires_grad=True)
    d = torch.randn(size, 2, requires_grad=True)
    lk, ld = microbatch.losses(k, d, mask, y, dec, hop, 0.15, 2.0)
    reference = []
    for i, (_, _, labels, target, hops) in enumerate(rows[:size]):
        b = F.binary_cross_entropy_with_logits(
            k[i, : len(labels)], labels, reduction="none"
        )
        pos = labels > 0
        hw = 1 + hops
        keep = (
            0.15 * (b * hw)[pos].sum() / hw[pos].sum() + 0.85 * b[~pos].mean()
            if pos.any()
            else b.mean()
        )
        reference.append(
            keep
            + F.cross_entropy(
                d[i : i + 1], torch.tensor([target]), weight=torch.tensor([0.3, 1.8])
            )
        )
    torch.testing.assert_close(lk + ld, torch.stack(reference))
    grads = torch.autograd.grad((lk + ld).sum() / 4, (k, d))
    torch.testing.assert_close(grads, torch.autograd.grad(sum(reference) / 4, (k, d)))
    assert not grads[0][~mask].count_nonzero()

for mb in (1, 2, 4):
    cmd = command(1, Path("flat"), Path("base"), Path("run"), False, 1, mb)
    assert cmd[cmd.index("--microbatch") + 1] == str(mb)
    assert cmd[cmd.index("--accum") + 1] == str(4 // mb)
print("Microbatch CLI, tails, losses and gradients passed")

from packed import layout

for n in range(1, 5):
    ids, mask, *_ = microbatch.collate(rows[:n], 0, "cpu")
    tokens, flat, positions, cu = layout(ids, mask)
    assert cu.dtype == torch.int32 and cu.tolist() == [0, 4, 6, 9, 14][: n + 1]
    assert tokens.tolist() == positions[0].tolist()
    restored = torch.zeros_like(ids).flatten().index_copy_(0, flat, tokens)
    assert torch.equal(restored.view_as(ids), ids)
print("Packed boundaries, positions and tail restoration passed")
