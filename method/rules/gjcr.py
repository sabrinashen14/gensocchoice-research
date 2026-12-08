"""The Greedy Justified Candidate Rule (GJCR)."""

from method.core import Committee, Instance, meets_quota, register_rule
from method.rules.greedy_cc import _ApprovalProfile


@register_rule("gjcr", goal="proportionality-endogenous",
               guarantees=("ejr+", "ejr", "pjr+", "pjr", "jr"), complexity="polynomial",
               reference="Brill and Peters (2023)", partial=True)
def gjcr(instance: Instance, *, strength=1) -> Committee:
    """Give each eligible group its next representative, in descending seat order."""
    profile = _ApprovalProfile(instance)
    # below[j] contains the types with fewer than j approved winners.
    below = [0] + [profile.all_types] * instance.k
    remaining = list(range(instance.m))
    winners = []
    for ell in range(instance.k, 0, -1):
        while remaining:
            c, count = profile.most_supported(remaining, below[ell])
            if not meets_quota(count, ell, instance.n, instance.k, strength):
                break
            if len(winners) == instance.k:
                raise RuntimeError(f"GJCR would exceed k at strength {strength}, "
                                   f"ell {ell}, candidate {c}, instance {instance.to_dict()}")
            remaining.remove(c)
            winners.append(c)
            non_supporters = ~profile.supporters[c]
            for j in range(ell, 0, -1):
                below[j] &= non_supporters | below[j - 1]
    return tuple(sorted(winners))
