"""Array-to-ballot conversion and parameter checks shared by the generators."""
from dataclasses import replace
from itertools import chain
from operator import index

import numpy as np


def positive(value, name):
    value = index(value)
    if value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def dimensions(n, m, k):
    n, m, k = positive(n, "n"), positive(m, "m"), positive(k, "k")
    if k > m:
        raise ValueError("k cannot exceed the number of candidates")
    return n, m, k


def probability(value, name):
    value = float(value)
    if not 0 <= value <= 1:
        raise ValueError(f"{name} must be between 0 and 1")
    return value


def balanced_labels(length, groups):
    """Contiguous blocks, with one extra item in each of the first remainder blocks."""
    size, remainder = divmod(length, groups)
    counts = np.full(groups, size, dtype=np.intp)
    counts[:remainder] += 1
    return np.repeat(np.arange(groups), counts)


def sampled_ballots(n, m, draw_block):
    """Draw a Boolean approval matrix in batches and yield sparse rows to Instance."""
    batch = max(1, 1_000_000 // m)
    for start in range(0, n, batch):
        stop = min(n, start + batch)
        mask = draw_block(start, stop)
        columns = mask.nonzero()[1].tolist()
        left = 0
        for right in mask.sum(axis=1).cumsum().tolist():
            yield columns[left:right]
            left = right


def approval_mask(ballots, m):
    """Reconstruct a batch of Boolean rows in voter order for a perturbation."""
    mask = np.zeros((len(ballots), m), dtype=bool)
    counts = np.fromiter(map(len, ballots), dtype=np.intp, count=len(ballots))
    columns = np.fromiter(chain.from_iterable(ballots), dtype=np.intp, count=int(counts.sum()))
    mask[np.repeat(np.arange(len(ballots)), counts), columns] = True
    return mask


def metadata(generator, n, m, k, **params):
    if isinstance(params.get("seed"), np.integer):
        params["seed"] = int(params["seed"])
    return {"generator": generator, "n": n, "m": m, "k": k, **params}


def derived(instance, generator, params, **changes):
    # Keep source optima and example committees attached to the profile they describe.
    meta = metadata(generator, instance.n, instance.m, instance.k,
                    **params, source_meta=dict(instance.meta))
    return replace(instance, meta=meta, **changes)
