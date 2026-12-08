"""Method of Equal Shares for unit-cost candidates."""

from fractions import Fraction
from math import lcm

from method.core import Committee, Instance, register_rule


_GUARANTEES = ("ejr+", "ejr", "fpjr", "pjr+", "pjr", "jr")
_REFERENCE = "Peters and Skowron (2020), Brill and Peters (2023), Kalayci, Liu and Kempe (2025)"


def _in_units(balance, denominator):
    """Express a Fraction in units of the given common denominator."""
    return balance.numerator * (denominator // balance.denominator)


def _contributions(types, balances, indices, denominator, m):
    """Sum a set of types' balances for each candidate, using one exact unit."""
    units = [0] * m
    for i in indices:
        ballot, count = types[i]
        amount = count * _in_units(balances[i], denominator)
        for c in ballot:
            units[c] += amount
    return [Fraction(amount, denominator) for amount in units]


def _purchases(instance, types, balances):
    """Yield each winner and price after charging its supporters in balances."""
    uncapped = set(range(len(types)))
    remaining = list(range(instance.m))
    counts = [0] * instance.m
    for ballot, count in types:
        for c in ballot:
            counts[c] += count
    zero = Fraction(0)
    capped_funds = [zero] * instance.m
    denominator = balances[0].denominator

    for _ in range(instance.k):
        # Balances stay fixed until a purchase. Visit the cheapest balances
        # first so successive corrections to the quote only scan each one once.
        by_balance = sorted(uncapped, key=lambda i: _in_units(balances[i], denominator), reverse=True)
        while True:
            # Capped supporters contribute their whole balance. Assuming every
            # other supporter can pay the quoted price gives a lower bound.
            # Capping the last such supporter strictly below that bound leaves
            # less than one in total, so a zero count is unaffordable.
            quotes = (((1 - capped_funds[c]) / counts[c], c) for c in remaining if counts[c])
            purchase = min(quotes, default=None)
            if purchase is None:
                return
            price, winner = purchase
            newly_capped = []
            while by_balance and balances[by_balance[-1]] < price:
                newly_capped.append(by_balance.pop())
            if not newly_capped:
                break
            # Prices only rise and balances only fall. Each type crosses this
            # threshold once, even across purchases. Strict inequality keeps
            # exact-cost candidates eligible at their smallest possible price.
            uncapped.difference_update(newly_capped)
            for i in newly_capped:
                ballot, count = types[i]
                for c in ballot:
                    counts[c] -= count
            funds = _contributions(types, balances, newly_capped, denominator, instance.m)
            capped_funds = [a + b for a, b in zip(capped_funds, funds)]

        remaining.remove(winner)
        closing = []
        for i, (ballot, _) in enumerate(types):
            if winner in ballot:
                if i in uncapped:
                    balances[i] -= price
                elif balances[i]:
                    closing.append(i)
        if closing:
            funds = _contributions(types, balances, closing, denominator, instance.m)
            capped_funds = [a - b for a, b in zip(capped_funds, funds)]
            for i in closing:
                balances[i] = zero
        denominator = lcm(denominator, price.denominator)
        yield winner, price


@register_rule("mes", goal="proportionality-endogenous", guarantees=_GUARANTEES,
               complexity="polynomial", reference=_REFERENCE, partial=True)
def mes(instance: Instance, *, return_budgets=False) -> Committee | tuple[Committee, tuple[Fraction, ...]]:
    """Buy affordable candidates at the lowest equal-shares price."""
    types = instance.ballot_types
    balances = [Fraction(instance.k, instance.n)] * len(types)
    winners = tuple(sorted(c for c, _ in _purchases(instance, types, balances)))
    if not return_budgets:
        return winners
    per_voter = [Fraction(0)] * instance.n
    for balance, voters in zip(balances, instance.ballot_type_voters):
        for voter in voters:
            per_voter[voter] = balance
    return winners, tuple(per_voter)
