"""The first stage of GreedyCC and ballot-type support counts."""

from method.core import Committee, Instance, meets_quota, register_rule


class _ApprovalProfile:
    """Candidate supporter sets as bitsets, with one bit per ballot type."""

    def __init__(self, instance):
        types = instance.ballot_types
        width = (len(types) + 7) // 8
        supporters = [bytearray(width) for _ in range(instance.m)]
        # Each type counts once, plus the binary digits of its extra voters.
        extra = [bytearray(width) for _ in range(max(n - 1 for _, n in types).bit_length())]
        for i, (ballot, count) in enumerate(types):
            byte, bit = i // 8, 1 << (i % 8)
            for c in ballot:
                supporters[c][byte] |= bit
            repeats = count - 1
            while repeats:
                digit = repeats & -repeats
                extra[digit.bit_length() - 1][byte] |= bit
                repeats -= digit
        self.supporters = [int.from_bytes(group, "little") for group in supporters]
        self.extra = [(1 << i, int.from_bytes(group, "little")) for i, group in enumerate(extra)
                      if any(group)]
        self.all_types = (1 << len(types)) - 1

    def count(self, group):
        """Number of voters in a bitset of types."""
        size = group.bit_count()
        for weight, repeated in self.extra:
            size += weight * (group & repeated).bit_count()
        return size

    def most_supported(self, remaining, eligible):
        # remaining is in candidate order, so max preserves the required tie.
        scores = {c: self.count(eligible & self.supporters[c]) for c in remaining}
        winner = max(scores, key=scores.get)
        return winner, scores[winner]


@register_rule("greedy_cc", goal="proportionality-endogenous", guarantees=("jr",),
               complexity="polynomial", reference="Elkind et al., The Price of Justified Representation",
               partial=True)
def greedy_cc(instance: Instance, *, strength=1) -> Committee:
    """Select the largest group of newly covered voters while it merits a seat."""
    profile = _ApprovalProfile(instance)
    uncovered = profile.all_types
    remaining = list(range(instance.m))
    winners = []
    while len(winners) < instance.k:
        c, count = profile.most_supported(remaining, uncovered)
        if not meets_quota(count, 1, instance.n, instance.k, strength):
            break
        winners.append(c)
        remaining.remove(c)
        uncovered &= ~profile.supporters[c]
    return tuple(sorted(winners))
