"""Approval voting, sequential PAV, exact PAV, and exhaustive axiom checks."""
from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations
from math import comb


@dataclass(frozen=True)
class Profile:
    ballots: tuple[frozenset[int], ...]
    candidates: int
    seats: int

    def __post_init__(self):
        if type(self.candidates) is not int or type(self.seats) is not int:
            raise ValueError("Candidate and seat counts must be integers")
        if not 1 <= self.seats <= self.candidates or not self.ballots:
            raise ValueError("Require voters and 1 <= seats <= candidates")
        ballots = tuple(frozenset(ballot) for ballot in self.ballots)
        for ballot in ballots:
            if any(type(c) is not int or not 0 <= c < self.candidates for c in ballot):
                raise ValueError("Candidate IDs must be integers in range")
        object.__setattr__(self, "ballots", ballots)

    def validate_committee(self, committee):
        members = tuple(committee)
        if len(members) != self.seats or len(set(members)) != self.seats:
            raise ValueError("A committee must contain exactly k distinct candidates")
        if any(type(c) is not int or not 0 <= c < self.candidates for c in members):
            raise ValueError("Unknown committee candidate")
        return frozenset(members)


def elect(profile, rule):
    """Resolve ties by increasing candidate ID, or lexicographic committee order."""
    candidates = range(profile.candidates)
    if rule == "av":
        totals = {c: sum(c in ballot for ballot in profile.ballots) for c in candidates}
        return tuple(sorted(sorted(candidates, key=lambda c: (-totals[c], c))[:profile.seats]))
    if rule == "seq_pav":
        chosen = set()
        for _ in range(profile.seats):
            marginal = {
                c: sum((Fraction(1, 1 + len(ballot & chosen))
                        for ballot in profile.ballots if c in ballot), Fraction())
                for c in candidates if c not in chosen
            }
            chosen.add(max(marginal, key=lambda c: (marginal[c], -c)))
        return tuple(sorted(chosen))
    if rule == "pav":
        if comb(profile.candidates, profile.seats) > 100_000:
            raise ValueError("Exact PAV is limited to 100,000 committees")
        harmonic = [sum((Fraction(1, j) for j in range(1, count + 1)), Fraction())
                    for count in range(profile.seats + 1)]
        best_score = Fraction(-1)
        best = None
        for committee in combinations(candidates, profile.seats):
            members = frozenset(committee)
            score = sum((harmonic[len(ballot & members)] for ballot in profile.ballots), Fraction())
            if score > best_score:
                best_score, best = score, committee
        return best
    raise ValueError(f"Unknown voting rule {rule!r}")


def check_axioms(profile, committee):
    """Find exact JR/PJR/EJR violations by enumerating common candidate subsets.

    An ell-cohesive group has size >= ell*n/k and at least ell common approvals.
    EJR fails if enough supporters of a common ell-set each elect fewer than ell.
    PJR fails if enough supporters collectively approve fewer than ell winners.
    For PJR enumerate all (ell-1)-subsets of the committee as possible unions.
    Any smaller union can be extended, so this enumeration is complete.
    """
    members = profile.validate_committee(committee)
    work = sum(comb(profile.candidates, level) * comb(profile.seats, level - 1)
               for level in range(1, profile.seats + 1))
    if work > 1_000_000:
        raise ValueError("Exact axiom checking exceeds the small-election search limit")
    result = {name: {"satisfied": True, "witness": None} for name in ["jr", "pjr", "ejr"]}
    elected = [ballot & members for ballot in profile.ballots]
    n = len(profile.ballots)
    for level in range(1, profile.seats + 1):
        required = (level * n + profile.seats - 1) // profile.seats
        for common in combinations(range(profile.candidates), level):
            shared = frozenset(common)
            supporters = [i for i, ballot in enumerate(profile.ballots) if shared <= ballot]
            if len(supporters) < required:
                continue
            bad_ejr = [i for i in supporters if len(elected[i]) < level]
            if result["ejr"]["satisfied"] and len(bad_ejr) >= required:
                result["ejr"] = failure(profile, members, level, common, bad_ejr)
            if result["pjr"]["satisfied"]:
                for allowed in combinations(sorted(members), level - 1):
                    allowed = frozenset(allowed)
                    bad_pjr = [i for i in supporters if elected[i] <= allowed]
                    if len(bad_pjr) >= required:
                        result["pjr"] = failure(profile, members, level, common, bad_pjr)
                        break
            if level == 1 and len(bad_ejr) >= required and result["jr"]["satisfied"]:
                result["jr"] = failure(profile, members, level, common, bad_ejr)
    return result


def failure(profile, committee, level, common, voters):
    union = set().union(*(profile.ballots[i] & committee for i in voters))
    return {"satisfied": False, "witness": {
        "ell": level, "voter_ids": voters, "group_size": len(voters),
        "required_group_size": (level * len(profile.ballots) + profile.seats - 1) // profile.seats,
        "common_candidates": list(common), "approved_winners_union": sorted(union),
        "voter_utilities": [len(profile.ballots[i] & committee) for i in voters],
    }}


def evaluate(profile, committee):
    members = profile.validate_committee(committee)
    utilities = [len(ballot & members) for ballot in profile.ballots]
    return {
        "committee": sorted(members), "utilities": utilities,
        "total_utility": sum(utilities), "mean_utility": sum(utilities) / len(utilities),
        "minimum_utility": min(utilities),
        "represented_fraction": sum(value > 0 for value in utilities) / len(utilities),
        "axioms": check_axioms(profile, members),
    }
