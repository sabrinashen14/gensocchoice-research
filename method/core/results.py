"""Result types, constraint specifications and shared exceptions."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Hashable, Mapping

Quotas = Mapping[str, Mapping[Hashable, tuple[int, int]]]
"""Diversity quotas: candidate attribute -> value -> ``(lower, upper)``."""


class UndecidedError(RuntimeError):
    """A definite verdict was required but the search budget was exhausted."""


class TooLargeError(RuntimeError):
    """An exact procedure refused an instance beyond its search limit."""


class InfeasibleError(RuntimeError):
    """No committee satisfies the hard constraints of a rule or optimizer."""


@dataclass(frozen=True)
class CheckResult:
    """Outcome of checking one axiom or constraint on one committee.

    ``satisfied`` is ``True``, ``False`` or ``None`` (undecided within the
    search budget).  ``witness`` describes a violation when ``satisfied`` is
    ``False``.  ``degree`` is an axiom-specific continuous measure documented
    in AGENTS.md; it is ``None`` when it is not computed.  ``method`` records
    how the verdict was reached, e.g. ``"exact"``, ``"implied-by:ejr+"`` or
    ``"budget-exceeded"``.
    """

    axiom: str
    satisfied: bool | None
    witness: Mapping[str, Any] | None = None
    degree: float | None = None
    method: str = "exact"


@dataclass(frozen=True)
class Constraint:
    """A registered axiom together with its parameters.

    Examples: ``constraint("ejr+")``, ``constraint("jr", strength=0.5)``,
    ``constraint("exo", attributes=("district",))``,
    ``constraint("div", quotas=quotas)``.
    """

    name: str
    params: Mapping[str, Any] = field(default_factory=dict)

    def check(self, instance, committee) -> CheckResult:
        from .registry import get_axiom

        return get_axiom(self.name)(instance, committee, **self.params)

    def holds(self, instance, committee) -> bool:
        """Definite verdict; raises :class:`UndecidedError` if there is none."""
        result = self.check(instance, committee)
        if result.satisfied is None:
            raise UndecidedError(f"{self.name} could not be decided for {tuple(committee)}")
        return result.satisfied


def constraint(name: str, **params: Any) -> Constraint:
    """Build a :class:`Constraint` with a canonical axiom name."""
    from .registry import canonical

    return Constraint(canonical(name), dict(params))
