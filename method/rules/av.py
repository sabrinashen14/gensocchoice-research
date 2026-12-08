"""Approval Voting for a fixed-size committee."""

from method.core import Committee, Instance, register_rule


def _fill_av(instance: Instance, partial: Committee) -> Committee:
    scores = [0] * instance.m
    for ballot, copies in instance.ballot_types:
        for candidate in ballot:
            scores[candidate] += copies

    chosen = set(partial)
    remaining = (c for c in range(instance.m) if c not in chosen)
    ranked = sorted(remaining, key=scores.__getitem__, reverse=True)
    chosen.update(ranked[:instance.k - len(partial)])
    return tuple(sorted(chosen))


@register_rule("av", goal="excellence", guarantees=(), complexity="polynomial",
               reference="Aziz et al. (2017), Justified Representation in Approval-Based Committee Voting",
               partial=False)
def av(instance: Instance) -> Committee:
    """Maximize total approvals, breaking approval-score ties by candidate index."""
    return _fill_av(instance, ())
