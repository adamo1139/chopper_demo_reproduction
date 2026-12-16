"""Diagnostic training timings. Synchronization deliberately disables overlap."""

import time
from collections import Counter
import torch


class Profile:
    def __init__(self, path):
        self.path = path
        self.times = Counter()
        self.tokens = self.slots = self.squares = self.padded_squares = 0
        self.ops = None

    def begin(self, update, first):
        # Trace one warmup update. Leave the fifth update for settling.
        if update == 3 and first:
            self.ops = torch.profiler.profile(
                activities=[
                    torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA,
                ]
            )
            self.ops.start()
        self.measuring = update >= 5
        if self.measuring:
            torch.cuda.synchronize()
            self.last = time.perf_counter()

    def mark(self, name):
        if self.measuring:
            torch.cuda.synchronize()
            now = time.perf_counter()
            self.times[name] += now - self.last
            self.last = now

    def lengths(self, sizes):
        if self.measuring:
            self.tokens += sum(sizes)
            self.slots += len(sizes) * max(sizes)
            self.squares += sum(n * n for n in sizes)
            self.padded_squares += len(sizes) * max(sizes) ** 2

    def end(self, update_done):
        self.mark("logging")
        if self.ops is not None and update_done:
            self.ops.stop()
            averages = self.ops.key_averages()
            self.tables = "\n".join(
                averages.table(sort_by=k, row_limit=12)
                for k in ("self_cuda_time_total", "self_cpu_time_total")
            )
            self.ops = None

    def report(self, updates, log):
        total = sum(self.times.values())
        lines = [f"PROFILE synchronized diagnostic, {updates} updates"]
        for name, seconds in self.times.most_common():
            lines.append(
                f"{name:20s} {1000 * seconds / updates:8.2f} ms/update {seconds / total:6.1%}"
            )
        lines.append(
            f"Real tokens {self.tokens:,} | padding {1 - self.tokens / self.slots:.1%} | dense attention area vs unpadded {self.padded_squares / self.squares:.2f}x"
        )
        lines.extend(
            [
                "Operator totals for warmup update 4 (includes recomputation)",
                self.tables,
            ]
        )
        text = "\n".join(lines)
        self.path.write_text(text + "\n")
        log(text)
