"""Greedy Cohesive Rule for full justified representation."""

from math import comb

from method.core import Committee, Instance, TooLargeError, meets_quota, register_rule
from method.rules.greedy_cc import _ApprovalProfile


def _candidate_sets(candidates, supporters, active, max_size):
    """For each T, yield its active voters with at least 0, 1, ..., |T| approvals."""
    def extend(start, prefix, at_least):
        for i in range(start, len(candidates)):
            c = candidates[i]
            group = prefix + (c,)
            levels = [*at_least, 0]
            for ell in range(1, len(levels)):
                # A voter reaches ell through c or already reached it in the prefix.
                levels[ell] |= at_least[ell - 1] & supporters[c]
            yield group, levels
            if len(group) < max_size:
                yield from extend(i + 1, group, levels)

    return extend(0, (), [active])


@register_rule("gcr", goal="proportionality-endogenous",
               guarantees=("fjr", "ejr", "fpjr", "pjr", "jr"), complexity="exponential",
               reference="Peters, Pierczyński and Skowron (2021)", partial=True)
def gcr(instance: Instance, *, budget=2_000_000) -> Committee:
    """Elect the highest weak-cohesion level. Each candidate set examined costs one step."""
    profile = _ApprovalProfile(instance)
    active = 0
    for supporters in profile.supporters:
        active |= supporters
    winners = set()
    steps = 0
    while active and len(winners) < instance.k:
        active_count = profile.count(active)
        # An unsupported member of T could be dropped without losing any voter.
        candidates = [c for c, supporters in enumerate(profile.supporters) if active & supporters]
        max_size = 0
        for size in range(1, min(instance.k, len(candidates)) + 1):
            if not meets_quota(active_count, size, instance.n, instance.k):
                break
            steps += comb(len(candidates), size)
            if steps > budget:
                raise TooLargeError(f"GCR candidate-set enumeration exceeds budget {budget}")
            max_size = size
        if not max_size:
            break

        best_key = (0, 0, 0)
        best_set = ()
        best_voters = 0
        for group, levels in _candidate_sets(candidates, profile.supporters, active, max_size):
            size = len(group)
            for ell in range(size, 0, -1):
                count = profile.count(levels[ell])
                key = (ell, -size, count)
                # Sets of the same size arrive in lexicographic order.
                if key <= best_key:
                    break
                if meets_quota(count, size, instance.n, instance.k):
                    best_key, best_set, best_voters = key, group, levels[ell]
                    break
        if not best_set:
            break
        winners.update(best_set)
        active &= ~best_voters
    return tuple(sorted(winners))
