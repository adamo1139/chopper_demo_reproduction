"""One global shuffled list, one row per rank, no extra weighted tail rows."""


def batches(total, world, rank, offset=0):
    for start in range(offset, total, world):
        index = start + rank
        # The last collective needs all ranks. Inactive ranks get zero loss.
        yield min(index, total - 1), index < total, min(start + world, total)
