"""Weighted ballot-type algorithms for the endogenous representation axioms."""
from dataclasses import replace
from functools import cached_property
from itertools import combinations
from operator import index

from method.core import CheckResult
from method.core.thresholds import as_fraction, meets_quota, min_group_size


class _BudgetExceeded(Exception):
    pass


class Profile:
    """One committee, its reusable type indexes, and its remaining search budget."""

    def __init__(self, instance, committee, strength, budget):
        self.instance = instance
        self.committee = instance.committee(committee)
        self.winners = frozenset(self.committee)
        self.types = instance.ballot_types
        self.strength = as_fraction(strength)
        self.remaining = index(budget)
        if self.remaining < 0:
            raise ValueError("budget must be non-negative")

    def entitled(self, size, seats):
        return meets_quota(size, seats, self.instance.n, self.instance.k, self.strength)

    def step(self):
        if not self.remaining:
            raise _BudgetExceeded
        self.remaining -= 1

    @cached_property
    def utilities(self):
        return tuple(len(ballot & self.winners) for ballot, _ in self.types)

    def witness(self, ell, seats, candidates, type_ids):
        members = self.instance.ballot_type_voters
        voters = []
        approved = set()
        maximum = 0
        for i in type_ids:
            voters.extend(members[i])
            # Every violation at level one consists entirely of unrepresented voters.
            if ell > 1:
                maximum = max(maximum, self.utilities[i])
                if len(approved) < len(self.winners):
                    approved.update(self.types[i][0] & self.winners)
        voters.sort()
        return dict(ell=ell, voters=voters, size=len(voters),
                    required_size=min_group_size(seats, self.instance.n, self.instance.k, self.strength),
                    candidates=list(candidates), approved_winners=sorted(approved), max_utility=maximum)

    def polynomial(self, name, implied=None):
        """Maximize count / ell exactly, then test the maximizing pair's quota."""
        m, k = self.instance.m, self.instance.k
        winners = self.winners
        if len(winners) == m:
            count, ell, candidate = 0, 1, 0
        elif name == "jr":
            counts = [0] * m
            for ballot, weight in self.types:
                if winners.isdisjoint(ballot):
                    for c in ballot:
                        counts[c] += weight
            candidate = max(range(m), key=counts.__getitem__)
            count, ell = counts[candidate], 1
        else:
            # Once ell exceeds every possible utility, its numerator stays fixed.
            levels = min(k, len(winners) + 1)
            histogram = [[0] * m for _ in range(levels)]
            for (ballot, weight), utility in zip(self.types, self.utilities):
                if utility < levels:
                    row = histogram[utility]
                    for c in ballot:
                        row[c] += weight
            count, ell, candidate = 0, 1, 0
            for c in range(m):
                if c in winners:
                    continue
                total = 0
                for level, row in enumerate(histogram, 1):
                    total += row[c]
                    if total * ell > count * level:
                        count, ell, candidate = total, level, c

        degree = count * k / (ell * self.instance.n)
        if implied is not None:
            # The witness is already known. The degree still needs its own maximum.
            return replace(implied, degree=degree)
        violated = self.entitled(count, ell)
        witness = None
        if violated:
            group = (i for i, (ballot, _) in enumerate(self.types)
                     if candidate in ballot and
                     (winners.isdisjoint(ballot) if ell == 1 else self.utilities[i] < ell))
            witness = self.witness(ell, ell, (candidate,), group)
        return CheckResult(name, not violated, witness, degree=degree)

    def _type_masks(self, labels, count):
        """Pack one bit per type into each label's inverted index in linear time."""
        width = (len(self.types) + 7) // 8
        buffers = [bytearray(width) for _ in range(count)]
        for i, row in enumerate(labels):
            byte, bit = i // 8, 1 << (i % 8)
            for label in row:
                buffers[label][byte] |= bit
        return tuple(int.from_bytes(buffer, "little") for buffer in buffers)

    @cached_property
    def supporters(self):
        return self._type_masks((ballot for ballot, _ in self.types), self.instance.m)

    @cached_property
    def weight_bits(self):
        # Plane j contains precisely the types whose multiplicity has bit j set.
        width = max(weight for _, weight in self.types).bit_length()
        labels = ([j for j in range(weight.bit_length()) if weight & (1 << j)]
                  for _, weight in self.types)
        return self._type_masks(labels, width)

    def mass(self, group):
        if len(self.types) == self.instance.n:
            return group.bit_count()
        return sum((group & plane).bit_count() << j for j, plane in enumerate(self.weight_bits))

    @cached_property
    def utility_groups(self):
        return self._type_masks(((u,) for u in self.utilities), len(self.committee) + 1)

    @cached_property
    def length_groups(self):
        k = self.instance.k
        return self._type_masks(((min(k, len(ballot)),) for ballot, _ in self.types), k + 1)

    def levels(self, name):
        """Types with utility < ell and, for cohesion, at least ell approvals."""
        deficient = 0
        long_enough = (1 << len(self.types)) - 1
        for ell in range(1, self.instance.k + 1):
            if not self.entitled(self.instance.n, ell):
                break
            if ell <= len(self.utility_groups):
                deficient |= self.utility_groups[ell - 1]
            if name != "pjr+":
                long_enough &= ~self.length_groups[ell - 1]
                if not long_enough:
                    break
            group = deficient & long_enough
            if self.entitled(self.mass(group), ell):
                yield ell, group

    def supported_sets(self, candidates, group, size, seats, *, exclude=False):
        """Extend a candidate subset while the retained types can afford seats."""
        stack = [((), group, 0)]
        while stack:
            prefix, eligible, pos = stack.pop()
            if len(candidates) - pos < size - len(prefix):
                continue
            self.step()
            stack.append((prefix, eligible, pos + 1))
            c = candidates[pos]
            support = self.supporters[c]
            shared = eligible & (~support if exclude else support)
            if self.entitled(self.mass(shared), seats):
                chosen = prefix + (c,)
                if len(chosen) == size:
                    yield chosen, shared
                else:
                    stack.append((chosen, shared, pos + 1))

    def weak_sets(self, support_counts, group, ell):
        """Find eligible types for weak witnesses with more than ell candidates."""
        # At ell = 1, averaging approvals over T gives a singleton JR witness.
        largest = min(len(support_counts), self.instance.k)
        if ell == 1 or ell >= largest:
            return
        counts = sorted(support_counts.values(), reverse=True)
        total = sum(counts[:ell])
        mass = self.mass(group)
        for size in range(ell + 1, largest + 1):
            total += counts[size - 1]
            # A witness needs ell approvals per member. The average of the top
            # size approval counts can only decrease as size grows.
            if not self.entitled(mass, size) or not self.entitled(total, size * ell):
                break
            for chosen in combinations(support_counts, size):
                self.step()
                if not self.entitled(sum(support_counts[c] for c in chosen), size * ell):
                    continue
                # hits[j] contains the types approving at least j members so far.
                hits = [group] + [0] * ell
                for pos, c in enumerate(chosen, 1):
                    support = self.supporters[c]
                    for j in range(min(pos, ell), 0, -1):
                        hits[j] |= hits[j - 1] & support
                    # Even approving every remaining candidate must bring a
                    # member to ell. Later candidates cannot recover lost quota.
                    needed = ell - (size - pos)
                    if needed > 0 and not self.entitled(self.mass(hits[needed]), size):
                        break
                else:
                    yield chosen, hits[ell]

    def candidate_groups(self, name, ell, group):
        if name == "pjr+":
            for c, supporters in enumerate(self.supporters):
                if c not in self.winners:
                    self.step()
                    eligible = group & supporters
                    if self.entitled(self.mass(eligible), ell):
                        yield (c,), eligible
            return

        support_counts = {c: self.mass(group & support) for c, support in enumerate(self.supporters)
                          if group & support}
        common = [c for c, count in support_counts.items() if self.entitled(count, ell)]
        yield from self.supported_sets(common, group, ell, ell)
        if name in ("fpjr", "fjr"):
            yield from self.weak_sets(support_counts, group, ell)

    def collective_group(self, group, ell, seats):
        """Test maximal allowed winner unions by excluding their complements."""
        winners = [c for c in self.committee if group & self.supporters[c]]
        if len(winners) < ell:
            return group
        # A winner must stay in the union if omitting its supporters loses quota.
        optional = [c for c in winners if self.entitled(self.mass(group & ~self.supporters[c]), seats)]
        omit = len(winners) - ell + 1
        for _, eligible in self.supported_sets(optional, group, omit, seats, exclude=True):
            return eligible
        return 0

    def check(self, name):
        if name in ("jr", "ejr+"):
            return self.polynomial(name)
        try:
            for ell, group in self.levels(name):
                for chosen, eligible in self.candidate_groups(name, ell, group):
                    seats = len(chosen) if name in ("fjr", "fpjr") else ell
                    if name in ("pjr", "pjr+", "fpjr"):
                        eligible = self.collective_group(eligible, ell, seats)
                    if eligible:
                        bits = eligible.to_bytes((eligible.bit_length() + 7) // 8, "little")
                        ids = (i for i in range(eligible.bit_length()) if bits[i // 8] & (1 << (i % 8)))
                        return CheckResult(name, False, self.witness(ell, seats, chosen, ids))
        except _BudgetExceeded:
            return CheckResult(name, None, method="budget-exceeded")
        return CheckResult(name, True)
