"""Fill partial committees and compose first-stage rules with completions."""

from math import comb

from method.core import Committee, Instance, TooLargeError, get_rule, register_rule


def complete(instance: Instance, partial, *, method="av", seed=0, limit=2_000_000) -> Committee:
    """Fill the remaining seats while keeping every member of the partial committee."""
    partial = instance.committee(partial)
    seats = instance.k - len(partial)
    if method not in ("av", "seq_cc", "cc", "seq_pav", "seq_phragmen", "random"):
        raise ValueError(f"unknown completion method {method!r}")
    if method == "cc":
        count = comb(instance.m - len(partial), seats)
        if count > limit:
            raise TooLargeError(f"{count} possible CC fillings exceed limit {limit}")
    if not seats:
        return partial

    if method == "av":
        from .av import _fill_av
        return _fill_av(instance, partial)
    if method == "seq_cc":
        from .cc import _seq_cc
        return _seq_cc(instance, partial, approval_ties=True)
    if method == "cc":
        from .cc import _best_coverage
        return _best_coverage(instance, partial, welfare_ties=True)
    if method == "seq_pav":
        from .thiele import _pav_weights, _seq_thiele
        return _seq_thiele(instance, partial, _pav_weights(instance.k))
    if method == "seq_phragmen":
        from .phragmen import seq_phragmen
        return seq_phragmen(instance, start=partial)

    from .random import _fill_random
    return _fill_random(instance, partial, seed)


def two_stage(base, completion="av", **base_params):
    """Compose a callable or registered first stage with a completion method.

    The returned rule accepts additional first-stage parameters. Its keyword-only
    seed and limit apply to completion. Parameters bound here go to the first stage.
    """
    def rule(instance: Instance, *, seed=0, limit=2_000_000, **params) -> Committee:
        first_stage = get_rule(base) if isinstance(base, str) else base
        partial = first_stage(instance, **(base_params | params))
        return complete(instance, partial, method=completion, seed=seed, limit=limit)

    return rule


for _base, _guarantees, _reference in (
    ("greedy_cc", ("jr",), "Elkind et al. (2024)"),
    ("gjcr", ("ejr+", "ejr", "pjr+", "pjr", "jr"), "Brill and Peters (2024)"),
    ("mes", ("ejr+", "ejr", "fpjr", "pjr+", "pjr", "jr"), "Brill and Peters (2024), Kalayci et al. (2025)"),
):
    for _method in ("av", "cc"):
        register_rule(f"{_base}+{_method}", goal="tradeoff", guarantees=_guarantees,
                      complexity="polynomial" if _method == "av" else "NP-hard",
                      reference=_reference, partial=False)(two_stage(_base, _method))
