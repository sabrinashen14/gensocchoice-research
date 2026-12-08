"""Exact checks and violation witnesses for endogenous proportionality."""
from method.core import CheckResult, canonical, register_axiom

from ._checks import Profile as _Profile

ALL_AXIOMS = ("jr", "pjr", "ejr", "pjr+", "ejr+", "fpjr", "fjr")

# Transitive closure, from each axiom to every strictly weaker axiom it implies.
IMPLICATIONS = {
    "jr": (),
    "pjr": ("jr",),
    "ejr": ("pjr", "jr"),
    "pjr+": ("pjr", "jr"),
    "ejr+": ("ejr", "pjr+", "pjr", "jr"),
    "fpjr": ("pjr", "jr"),
    "fjr": ("ejr", "fpjr", "pjr", "jr"),
}

_GOAL = "proportionality-endogenous"
_PLUS_REFERENCE = "Brill and Peters (2023), Robust and Verifiable Proportionality Axioms for Multiwinner Voting"
_JR_REFERENCE = "Aziz et al. (2017), Justified Representation in Approval-Based Committee Voting"


@register_axiom("jr", goal=_GOAL, verification="polynomial", reference=_JR_REFERENCE)
def check_jr(instance, committee, *, strength=1, budget=2_000_000) -> CheckResult:
    """Check justified representation and report the largest unrepresented support."""
    return _Profile(instance, committee, strength, budget).check("jr")


@register_axiom("pjr", goal=_GOAL, verification="coNP-complete",
                reference="Sánchez-Fernández et al. (2017), Proportional Justified Representation")
def check_pjr(instance, committee, *, strength=1, budget=2_000_000) -> CheckResult:
    """Check collective representation of cohesive groups."""
    return _Profile(instance, committee, strength, budget).check("pjr")


@register_axiom("ejr", goal=_GOAL, verification="coNP-complete", reference=_JR_REFERENCE)
def check_ejr(instance, committee, *, strength=1, budget=2_000_000) -> CheckResult:
    """Check individual representation within cohesive groups."""
    return _Profile(instance, committee, strength, budget).check("ejr")


@register_axiom("pjr+", goal=_GOAL, verification="polynomial (implemented by winner-subset search)",
                reference=_PLUS_REFERENCE)
def check_pjr_plus(instance, committee, *, strength=1, budget=2_000_000) -> CheckResult:
    """Check collective representation of supporters of each unelected candidate."""
    return _Profile(instance, committee, strength, budget).check("pjr+")


@register_axiom("ejr+", goal=_GOAL, verification="polynomial", reference=_PLUS_REFERENCE)
def check_ejr_plus(instance, committee, *, strength=1, budget=2_000_000) -> CheckResult:
    """Check individual representation of supporters and report their maximum degree."""
    return _Profile(instance, committee, strength, budget).check("ejr+")


@register_axiom("fpjr", goal=_GOAL, verification="exponential candidate-witness search",
                reference="Kalayci, Liu and Kempe (2025), Full Proportional Justified Representation")
def check_fpjr(instance, committee, *, strength=1, budget=2_000_000) -> CheckResult:
    """Check collective representation of weakly cohesive groups."""
    return _Profile(instance, committee, strength, budget).check("fpjr")


@register_axiom("fjr", goal=_GOAL, verification="exponential candidate-witness search",
                reference="Peters, Pierczyński and Skowron (2021), Proportional Participatory Budgeting with Additive Utilities")
def check_fjr(instance, committee, *, strength=1, budget=2_000_000) -> CheckResult:
    """Check individual representation within weakly cohesive groups."""
    return _Profile(instance, committee, strength, budget).check("fjr")


def check_all(instance, committee, *, axioms=ALL_AXIOMS, strength=1, budget=2_000_000) -> dict[str, CheckResult]:
    """Check the requested axioms, sharing implications, type indexes and one budget.

    JR and EJR+ use direct weighted counts. Each examined candidate witness or
    subset prefix in the candidate and winner searches consumes one search step.
    """
    if isinstance(axioms, str):
        axioms = (axioms,)
    requested = tuple(dict.fromkeys(canonical(name) for name in axioms))
    for name in requested:
        if name not in IMPLICATIONS:
            raise KeyError(f"unknown endogenous axiom {name!r}")
    if not requested:
        return {}
    profile = _Profile(instance, committee, strength, budget)
    results = {}

    def record(result):
        source = result.axiom
        results[source] = result
        if result.satisfied is None:
            return
        for target in requested:
            if target in results and results[target].satisfied is not None:
                continue
            if result.satisfied and target in IMPLICATIONS[source]:
                results[target] = CheckResult(target, True, method=f"implied-by:{source}")
            elif not result.satisfied and source in IMPLICATIONS[target]:
                results[target] = CheckResult(target, False, result.witness, method=f"implied-by-violation:{source}")

    record(profile.check("jr"))
    if "ejr+" in requested or any(a in IMPLICATIONS["ejr+"] and a not in results for a in requested):
        record(profile.polynomial("ejr+", implied=results.get("ejr+")))
    for name in ("pjr+", "ejr", "pjr", "fjr", "fpjr"):
        if name in requested and name not in results:
            record(profile.check(name))
    return {name: results[name] for name in requested}


__all__ = ["ALL_AXIOMS", "IMPLICATIONS", "check_all", "check_jr", "check_pjr", "check_ejr",
           "check_pjr_plus", "check_ejr_plus", "check_fpjr", "check_fjr"]
