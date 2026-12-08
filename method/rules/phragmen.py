"""Sequential Phragmén and its completion of the Method of Equal Shares."""

from fractions import Fraction
from math import lcm

from method.core import Committee, Instance, as_fraction, register_rule
from method.rules.greedy_cc import _ApprovalProfile
from method.rules.mes import _GUARANTEES, _REFERENCE, _in_units, mes


def _initial_credit(instance, initial_budgets):
    """Pool initial money by ballot type in units of a common denominator."""
    totals = [0] * instance.m
    if initial_budgets is None:
        return [], totals, 1
    budgets = tuple(as_fraction(b) for b in initial_budgets)
    if len(budgets) != instance.n:
        raise ValueError("initial_budgets needs one balance per voter")
    denominator = lcm(*(b.denominator for b in budgets))
    outstanding = []
    for (ballot, _), voters in zip(instance.ballot_types, instance.ballot_type_voters):
        amount = sum(_in_units(budgets[i], denominator) for i in voters)
        if amount:
            outstanding.append((ballot, amount))
            for c in ballot:
                totals[c] += amount
    return outstanding, totals, denominator


@register_rule("seq_phragmen", goal="proportionality-endogenous", guarantees=("pjr", "jr"),
               complexity="polynomial", reference="Phragmén (1894), Brill et al. (2017)", partial=False)
def seq_phragmen(instance: Instance, *, start=(), initial_budgets=None) -> Committee:
    """Elect candidates as their supporters can pay one. The default start guarantees PJR."""
    winners = set(instance.committee(start))
    outstanding, credits, denominator = _initial_credit(instance, initial_budgets)
    profile = _ApprovalProfile(instance)
    counts = [profile.count(group) for group in profile.supporters]
    remaining = [c for c in range(instance.m) if c not in winners and counts[c]]
    now = Fraction(0)
    # At time t, money equals initial credit plus count * t minus the sum
    # of supporters' last purchase times. Each cohort shares a purchase time.
    cohorts = []
    while len(winners) < instance.k and remaining:
        def purchase_time(c):
            supporters = profile.supporters[c]
            cost = Fraction(denominator - credits[c], denominator)
            for last_purchase, group in cohorts:
                cost += last_purchase * profile.count(group & supporters)
            return max(now, cost / counts[c])

        now, winner = min((purchase_time(c), c) for c in remaining)
        winners.add(winner)
        remaining.remove(winner)
        supporters = profile.supporters[winner]
        cohorts = [(time, group & ~supporters) for time, group in cohorts if group & ~supporters]
        if now:
            cohorts.append((now, supporters))
        # Initial money survives until its type first supports a purchase.
        still_outstanding = []
        for ballot, amount in outstanding:
            if winner in ballot:
                for c in ballot:
                    credits[c] -= amount
            else:
                still_outstanding.append((ballot, amount))
        outstanding = still_outstanding

    if len(winners) < instance.k:
        unselected = [c for c in range(instance.m) if c not in winners]
        winners.update(unselected[:instance.k - len(winners)])
    return tuple(sorted(winners))


@register_rule("mes+phragmen", goal="proportionality-endogenous", guarantees=_GUARANTEES,
               complexity="polynomial", reference=_REFERENCE, partial=False)
def mes_phragmen(instance: Instance) -> Committee:
    """Complete MES using its unspent money as initial Phragmén credit."""
    winners, budgets = mes(instance, return_budgets=True)
    return seq_phragmen(instance, start=winners, initial_budgets=budgets)
