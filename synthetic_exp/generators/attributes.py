"""Electorates, voter attributes, and candidate classes with controlled group structure."""
from numbers import Integral
from operator import index

import numpy as np

from method.core import Instance
from ._sampling import balanced_labels, derived, dimensions, metadata, positive, probability, sampled_ballots


def grouped_electorate(n, m, k, *, groups, homophily, seed, group_sizes=None, approval_rate=0.2) -> Instance:
    """Generate approvals at separate in-group and out-of-group Bernoulli rates."""
    n, m, k = dimensions(n, m, k)
    groups = positive(groups, "groups")
    homophily, rate = probability(homophily, "homophily"), probability(approval_rate, "approval_rate")
    if group_sizes is None:
        voters = balanced_labels(n, groups)
    else:
        group_sizes = tuple(map(index, group_sizes))
        if len(group_sizes) != groups or min(group_sizes) < 0 or sum(group_sizes) != n:
            raise ValueError("group_sizes must contain one non-negative size per group and sum to n")
        voters = np.repeat(np.arange(groups), group_sizes)
    candidates = balanced_labels(m, groups)
    own = min(1, rate * (1 + homophily * (groups - 1)))
    other = rate * (1 - homophily)
    rng = np.random.default_rng(seed)

    def draw(start, stop):
        same_group = voters[start:stop, None] == candidates
        return rng.random(same_group.shape) < np.where(same_group, own, other)

    meta = metadata("grouped_electorate", n, m, k, groups=groups, homophily=homophily,
                    seed=seed, group_sizes=group_sizes, approval_rate=rate)
    return Instance(sampled_ballots(n, m, draw), m, k, voter_attributes={"group": voters.tolist()},
                    candidate_attributes={"group": candidates.tolist()}, meta=meta)


def add_voter_attribute(instance, name, *, groups, seed, source=None, correlation=0.0) -> Instance:
    """Mix uniform labels with source indices. Missing source values get a uniform label."""
    groups, correlation = positive(groups, "groups"), probability(correlation, "correlation")
    rng = np.random.default_rng(seed)
    labels = rng.integers(groups, size=instance.n)
    if source is not None:
        values = instance.voter_attributes[source]
        levels = dict.fromkeys(value for value in values if value is not None)
        integer_levels = all(isinstance(value, Integral) for value in levels)
        codes = {value: (int(value) if integer_levels else i) % groups for i, value in enumerate(levels)}
        source_codes = np.fromiter((codes.get(value, -1) for value in values), dtype=np.intp, count=instance.n)
        copy = (source_codes >= 0) & (rng.random(instance.n) < correlation)
        labels[copy] = source_codes[copy]
    params = dict(name=name, groups=groups, seed=seed, source=source, correlation=correlation)
    return derived(instance, "add_voter_attribute", params,
                   voter_attributes={**instance.voter_attributes, name: labels.tolist()})


def add_candidate_classes(instance, name, *, classes, skew, seed) -> Instance:
    """Mix uniform classes with contiguous approval-score ranks, breaking ties by candidate index."""
    classes, skew = positive(classes, "classes"), probability(skew, "skew")
    scores = [0] * instance.m
    for ballot, count in instance.ballot_types:
        for candidate in ballot:
            scores[candidate] += count
    ranked = sorted(range(instance.m), key=lambda c: -scores[c])
    blocks = np.empty(instance.m, dtype=np.intp)
    blocks[ranked] = balanced_labels(instance.m, classes)
    rng = np.random.default_rng(seed)
    labels = np.where(rng.random(instance.m) < skew, blocks, rng.integers(classes, size=instance.m))
    params = dict(name=name, classes=classes, skew=skew, seed=seed)
    return derived(instance, "add_candidate_classes", params,
                   candidate_attributes={**instance.candidate_attributes, name: labels.tolist()})
