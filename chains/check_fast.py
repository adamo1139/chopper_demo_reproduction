"""Model-free checks for fast token labels and distributed embedding gradients."""

from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/chopper"))
import ddp_fast

mask = np.array([False, True, True, False, False, True])
offsets = [(0, 0), (0, 1), (1, 3), (0, 6), (3, 5), (5, 6), (6, 6)]
assert ddp_fast.token_flags(mask, offsets).tolist() == [
    float(mask[a:b].any()) for a, b in offsets
]
inputs = [[1, 1, 3], [2, 1], [4], [2, 5]]
padded = torch.tensor([row + [0] * (4 - len(row)) for row in inputs])


def gather(out, ids):
    assert torch.equal(ids, padded[0])
    out.copy_(padded.flatten())


with patch.object(ddp_fast.dist, "all_gather_into_tensor", gather):
    ids = ddp_fast.shared_ids(torch.tensor(inputs[0]), 4, 4)
assert ids.tolist() == list(range(6))
for active in (1, 2, 3, 4):
    local = torch.zeros(4, 8, 2, dtype=torch.bfloat16)
    for rank in range(active):
        for token in inputs[rank]:
            local[rank, token] += rank + 1
    expected = local.sum(0) / 4
    for rank in range(4):

        def reduce(tensor):
            others = (local.sum(0) - local[rank]) / 4
            tensor.add_(others if tensor.size(0) == 8 else others[ids])

        grad = local[rank].clone()
        with patch.object(ddp_fast.dist, "all_reduce", reduce):
            ddp_fast.reduce_rows(grad, ids, 4, verify=True)
        assert torch.equal(grad, expected)
print("Token labels, repeated IDs and all tail sizes passed")
