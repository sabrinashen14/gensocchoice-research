"""Independent voter-level noise and uniform truncation of approval ballots."""
from itertools import repeat
from operator import index

import numpy as np

from method.core import Instance
from ._sampling import approval_mask, derived, probability, sampled_ballots


def flip_noise(instance, *, eps, seed) -> Instance:
    eps = probability(eps, "eps")
    if eps == 0:
        return instance
    rng = np.random.default_rng(seed)

    def draw(start, stop):
        mask = approval_mask(instance.approvals[start:stop], instance.m)
        return mask ^ (rng.random(mask.shape) < eps)

    return derived(instance, "flip_noise", dict(eps=eps, seed=seed),
                   approvals=sampled_ballots(instance.n, instance.m, draw))


def truncate_ballots(instance, *, max_length, seed) -> Instance:
    """Keep the first max_length approvals in an independent uniform ordering for each voter."""
    max_length = index(max_length)
    if max_length < 0:
        raise ValueError("max_length must be non-negative")
    if max_length >= instance.m or all(len(ballot) <= max_length for ballot in instance.approvals):
        return instance
    rng = np.random.default_rng(seed)

    def draw(start, stop):
        mask = approval_mask(instance.approvals[start:stop], instance.m)
        order = rng.permuted(np.broadcast_to(np.arange(instance.m), mask.shape), axis=1)
        approved = np.take_along_axis(mask, order, axis=1)
        keep = approved & (approved.cumsum(axis=1) <= max_length)
        np.put_along_axis(mask, order, keep, axis=1)
        return mask

    ballots = sampled_ballots(instance.n, instance.m, draw) if max_length else repeat((), instance.n)
    return derived(instance, "truncate_ballots", dict(max_length=max_length, seed=seed), approvals=ballots)
