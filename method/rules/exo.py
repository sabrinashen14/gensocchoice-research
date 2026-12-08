"""Committee rules for proportional representation of one voter attribute."""
from collections import Counter

from method.core import Committee, Instance, proportional_seats, register_rule


@register_rule("exo_first_stage", goal="proportionality-exogenous", guarantees=("exo",),
               partial=True, complexity="polynomial",
               description="Take the union of each group's top proportional share of candidates.")
def exo_first_stage(instance: Instance, *, attribute: str) -> Committee:
    """Let each group choose its proportional share by in-group approval score."""
    values = instance.voter_attributes[attribute]
    seats = {value: proportional_seats(size, instance.n, instance.k)
             for value, size in Counter(values).items() if value is not None}
    scores = {value: [0] * instance.m for value, count in seats.items() if count}
    if not scores:
        return ()

    # Identical ballots can occur in several groups with different multiplicities.
    for (ballot, _), voters in zip(instance.ballot_types, instance.ballot_type_voters):
        counts = Counter(values[v] for v in voters if values[v] in scores)
        for value, count in counts.items():
            group_scores = scores[value]
            for candidate in ballot:
                group_scores[candidate] += count

    chosen = set()
    for value, group_scores in scores.items():
        ranking = sorted(range(instance.m), key=group_scores.__getitem__, reverse=True)
        chosen.update(ranking[:seats[value]])
    return tuple(sorted(chosen))


@register_rule("exo_greedy", goal="proportionality-exogenous", guarantees=("exo",),
               complexity="polynomial with AV completion",
               description="Complete the exogenous first stage for one voter attribute.")
def exo_greedy(instance: Instance, *, attribute: str, completion: str = "av") -> Committee:
    """Fill the seats left after the groups have chosen their candidates."""
    from method.rules.completion import complete

    return complete(instance, exo_first_stage(instance, attribute=attribute), method=completion)
