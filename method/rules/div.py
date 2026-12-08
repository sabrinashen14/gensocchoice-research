"""Approval and coverage rules subject to candidate diversity quotas."""
from method.core import (Committee, InfeasibleError, Instance, Quotas, TooLargeError,
                         constraint, register_rule)


def _quota_classes(instance, quotas):
    """Index a single partition and bound each class by its available candidates."""
    # Class zero collects candidates without a binding quota, including missing values.
    group_of = [0] * instance.m
    lower, upper = [0], [instance.m]
    if quotas:
        (attribute, bounds), = quotas.items()
        groups = instance.candidate_groups(attribute)
        for value, (lo, hi) in bounds.items():
            members = groups.get(value, ())
            lo, hi = max(0, lo), min(hi, len(members))
            if lo > hi:
                raise InfeasibleError(f"No feasible count for {attribute}={value!r}")
            if lo == 0 and hi >= min(instance.k, len(members)):
                continue
            group = len(lower)
            for candidate in members:
                group_of[candidate] = group
            lower.append(lo)
            upper.append(hi)
            upper[0] -= len(members)
    if not sum(lower) <= instance.k <= sum(upper):
        raise InfeasibleError(f"The quotas cannot accommodate a committee of size {instance.k}")
    return group_of, lower, upper


def _approval_scores(m, ballot_types):
    scores = [0] * m
    for ballot, count in ballot_types:
        for candidate in ballot:
            scores[candidate] += count
    return scores


@register_rule("div_av", goal="diversity-candidates", guarantees=("div",),
               complexity="polynomial for one attribute, exact optimization for several",
               description="Maximize social welfare subject to candidate quotas.")
def div_av(instance: Instance, *, quotas: Quotas) -> Committee:
    """Return the lexicographically first feasible committee of maximum welfare."""
    if len(quotas) > 1:
        from method.optimize.brute import best_committee

        result = best_committee(instance, "sw", [constraint("div", quotas=quotas)])
        if not result.feasible:
            raise InfeasibleError("No committee satisfies all candidate quotas")
        return result.committee

    group_of, lower, upper = _quota_classes(instance, quotas)
    scores = _approval_scores(instance.m, instance.ballot_types)
    ranking = sorted(range(instance.m), key=scores.__getitem__, reverse=True)
    chosen = set()
    counts = [0] * len(lower)
    for candidate in ranking:
        group = group_of[candidate]
        if counts[group] < lower[group]:
            chosen.add(candidate)
            counts[group] += 1
    for candidate in ranking:
        if len(chosen) == instance.k:
            break
        group = group_of[candidate]
        if candidate not in chosen and counts[group] < upper[group]:
            chosen.add(candidate)
            counts[group] += 1
    return tuple(sorted(chosen))


def _fits_partition(partition, selected, available, seats):
    """Can this attribute's disjoint classes supply exactly the remaining seats?"""
    needed, capacity = 0, available.bit_count()
    for members, lower, upper in partition:
        elected = (members & selected).bit_count()
        supply = (members & available).bit_count()
        least, most = max(0, lower - elected), min(supply, upper - elected)
        if least > most:
            return False
        needed += least
        capacity -= supply - most
    return needed <= seats <= capacity


class _QuotaCompletion:
    """Size-k completion queries sharing the quota profiles and one search budget."""

    def __init__(self, instance, quotas, budget):
        self.k = instance.k
        self.pool = (1 << instance.m) - 1
        self.partitions = []
        self.same_profile = [self.pool] * instance.m
        self.remaining_budget = budget
        for attribute, bounds in quotas.items():
            group_of, lower, upper = _quota_classes(instance, {attribute: bounds})
            if len(lower) == 1:  # Only the unrestricted class remains.
                continue
            masks = [0] * len(lower)
            for c, group in enumerate(group_of):
                masks[group] |= 1 << c
            self.partitions.append(tuple(zip(masks[1:], lower[1:], upper[1:])))
            # Intersect class memberships to identify interchangeable candidates.
            for c, group in enumerate(group_of):
                self.same_profile[c] &= masks[group]

    def possible(self, selected):
        """Test whether the selected candidates, encoded as a bit mask, have a quota-feasible extension."""
        stack = [(selected, self.pool ^ selected)]
        while stack:
            fixed, available = stack.pop()
            seats = self.k - fixed.bit_count()
            if not all(_fits_partition(p, fixed, available, seats) for p in self.partitions):
                continue
            if len(self.partitions) <= 1 or seats in (0, available.bit_count()):
                return True
            if self.remaining_budget <= 0:
                raise TooLargeError("div_seq_cc exhausted its quota completion search budget")
            self.remaining_budget -= 1
            # Any completion using this profile can use its first available member.
            # The other branch rules out all remaining members of the profile at once.
            first = available & -available
            profile = self.same_profile[first.bit_length() - 1]
            stack.append((fixed, available & ~profile))
            stack.append((fixed | first, available ^ first))
        return False


def _div_seq_cc_order(instance, quotas, budget):
    completion = _QuotaCompletion(instance, quotas, budget)
    uncovered = dict(instance.ballot_types)
    scores = _approval_scores(instance.m, uncovered.items())
    gains = scores.copy()
    selected = 0
    for _ in range(instance.k):
        skip = selected
        for winner in sorted(range(instance.m), key=lambda c: (-gains[c], -scores[c], c)):
            bit = 1 << winner
            if skip & bit:
                continue
            if completion.possible(selected | bit):
                break
            skip |= completion.same_profile[winner]
        else:
            raise InfeasibleError("No size-k committee satisfies all candidate quotas")
        selected |= bit
        yield winner
        for ballot in [b for b in uncovered if winner in b]:
            count = uncovered.pop(ballot)
            for candidate in ballot:
                gains[candidate] -= count


@register_rule("div_seq_cc", goal="diversity-candidates", guarantees=("div",),
               complexity="polynomial for one attribute, exponential in general",
               description="Maximize marginal coverage at each quota-feasible addition.")
def div_seq_cc(instance: Instance, *, quotas: Quotas, budget: int = 2_000_000) -> Committee:
    """Choose by new coverage, approval score and then index among completable additions.

    The budget counts multi-attribute search nodes expanded across the whole rule.
    """
    return tuple(sorted(_div_seq_cc_order(instance, quotas, budget)))
