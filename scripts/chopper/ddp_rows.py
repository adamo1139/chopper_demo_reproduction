"""One global shuffled list, one microbatch per rank, no extra weighted tail rows."""


def batches(total, world, rank, offset=0, microbatch=1):
    for start in range(offset, total, world * microbatch):
        index = start + rank * microbatch
        # The last collective needs all ranks. Inactive ranks get zero loss.
        yield (
            min(index, total - 1),
            index < total,
            min(start + world * microbatch, total),
        )
