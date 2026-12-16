"""Small serialization and logging tests. No network, models, or hardware required."""

from pathlib import Path
import random
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/chopper"))
import ddp_state as state
from ddp_rows import batches


class Recovery(unittest.TestCase):
    def test_tail(self):
        for size in (8001, 8002, 8003, 8004, 54000, 54923, 102654):
            for rank in range(4):
                self.assertEqual(
                    list(batches(size, 4, rank, 8000)),
                    list(batches(size, 4, rank))[2000:],
                )

    def test_single(self):
        sig = dict(rows=8003, settings=dict(accum=4))
        model, opt = Mock(), Mock()
        model.state_dict.return_value = opt.state_dict.return_value = {}
        with (
            tempfile.TemporaryDirectory() as root,
            patch.object(state, "rng_state", return_value={}),
            patch.object(state, "restore_rng"),
        ):
            path = Path(root) / "latest.pt"
            state.save(path, model, opt, sig, 8000, 2000, [], [])
            start, _, _ = state.load(path, model, opt, sig, 0, 1)
            self.assertEqual(
                list(batches(8003, 1, 0, start)),
                [(i, True, i + 1) for i in range(8000, 8003)],
            )
            with self.assertRaises(ValueError):
                state.load(path, model, opt, sig, 0, 4)

    def test_atomic(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "latest.pt"
            state.atomic_save(1, path)
            with patch.object(state.os, "replace", side_effect=OSError("disk")):
                with self.assertRaises(OSError):
                    state.atomic_save(2, path)
            self.assertEqual(torch.load(path, weights_only=True), 1)
            self.assertEqual(list(path.parent.iterdir()), [path])

    def test_checkpoint(self):
        sig = dict(rows=8003, order="abc")
        model, opt = Mock(), Mock()
        model.state_dict.return_value = {"x": torch.tensor([42])}
        opt.state_dict.return_value = {"state": {0: {"step": torch.tensor(2000.0)}}}
        history = [{"step": 4500, "F1": 0.9}]

        def draw():
            return random.random(), np.random.random(), torch.rand(1).item()

        def gather(local, target, dst):
            for rank in range(4):
                target[rank] = dict(local, window=[rank])

        with (
            tempfile.TemporaryDirectory() as root,
            patch.object(state, "dist") as dist,
            patch.object(torch.cuda, "get_rng_state", return_value=torch.tensor([9])),
            patch.object(torch.cuda, "current_device", return_value=0),
            patch.object(torch.cuda, "set_rng_state") as restore,
        ):
            path = Path(root) / "latest.pt"
            dist.get_rank.return_value = 0
            dist.get_world_size.return_value = 4
            dist.gather_object.side_effect = gather
            state.save(path, model, opt, sig, 8000, 2000, history, [])
            expected = draw()
            for rank in range(4):
                self.assertEqual(
                    state.load(path, model, opt, sig, rank, 4), (8000, history, [rank])
                )
                self.assertEqual(draw(), expected)
            self.assertEqual(restore.call_count, 4)
            self.assertEqual(
                opt.load_state_dict.call_args.args[0]["state"][0]["step"].item(), 2000
            )
            self.assertEqual(model.load_state_dict.call_args.args[0]["x"].item(), 42)
            with self.assertRaises(ValueError):
                state.load(path, model, opt, dict(sig, order="changed"), 0, 4)

    def test_tracking(self):
        with (
            tempfile.TemporaryDirectory() as root,
            patch.dict("sys.modules", wandb=Mock()),
        ):
            folder = Path(root) / "s1"
            folder.mkdir()
            (folder.parent / "run.json").write_text("{}")
            args = SimpleNamespace(
                out=str(folder),
                world_size=4,
                accum=1,
                seed=0,
                lr=0.1,
                head_lr=0.2,
                lr_shape="cosine",
                keep_w=0.5,
                max_len=8192,
                train_splits="train",
            )
            run = state.tracking(args, 8003, 2001)
            state.tracking(args, 8003, 2001)
            first, second = sys.modules["wandb"].init.call_args_list
            self.assertEqual(first.kwargs["id"], second.kwargs["id"])
            run.step = 2001
            state.log_metrics(run, 2000, 8000, {"loss": 0.1})
            run.log.assert_not_called()
            state.log_metrics(run, 2001, 8003, {"loss": 0.2})
            run.log.assert_called_once_with(
                dict(optimizer_step=2001, rows_seen=8003, loss=0.2), step=2001
            )


if __name__ == "__main__":
    unittest.main()
