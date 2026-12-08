"""Name-based registry of objectives, axioms and voting rules.

Modules register their public functions with the decorators below.  The
registry is what lets experiments refer to components by name, lets
``method.api.solve`` map an axiom to a rule that guarantees it, and lets the
paper's "algorithm x axiom" table be generated from metadata.

Registered names are canonical lower-case strings:

* objectives: ``"sw"``, ``"cov"``
* axioms: ``"jr"``, ``"pjr"``, ``"ejr"``, ``"pjr+"``, ``"ejr+"``, ``"fpjr"``,
  ``"fjr"``, ``"exo"``, ``"div"``
* rules: see AGENTS.md
"""
from __future__ import annotations

from dataclasses import dataclass
from importlib import import_module
from pkgutil import walk_packages
from typing import Callable

GOALS = (
    "excellence",
    "diversity-voters",
    "diversity-candidates",
    "proportionality-endogenous",
    "proportionality-exogenous",
    "tradeoff",
    "baseline",
)

_ALIASES = {"ejr_plus": "ejr+", "pjr_plus": "pjr+", "ejrplus": "ejr+", "pjrplus": "pjr+",
            "welfare": "sw", "coverage": "cov"}


def canonical(name: str) -> str:
    """Canonical registry name: lower case, trimmed, aliases resolved."""
    key = str(name).strip().lower()
    return _ALIASES.get(key, key)


@dataclass(frozen=True)
class ObjectiveInfo:
    name: str
    fn: Callable
    goal: str


@dataclass(frozen=True)
class AxiomInfo:
    name: str
    fn: Callable
    goal: str
    verification: str  # complexity of checking, e.g. "polynomial" or "coNP-complete"
    reference: str


@dataclass(frozen=True)
class RuleInfo:
    name: str
    fn: Callable
    goal: str
    guarantees: tuple[str, ...]  # axioms the rule satisfies in theory (claims that tests verify)
    complexity: str
    reference: str
    partial: bool  # True if the rule may return fewer than k candidates
    description: str


OBJECTIVES: dict[str, ObjectiveInfo] = {}
AXIOMS: dict[str, AxiomInfo] = {}
RULES: dict[str, RuleInfo] = {}

_PACKAGES = ("method.objectives", "method.axioms", "method.rules")
_loaded = False


def _store(table: dict, name: str, info) -> None:
    previous = table.get(name)
    if previous is not None:
        same = (previous.fn.__module__, previous.fn.__qualname__) == (info.fn.__module__, info.fn.__qualname__)
        if not same:
            raise ValueError(f"{name!r} is already registered by {previous.fn.__module__}")
    table[name] = info


def _check_goal(goal: str) -> str:
    if goal not in GOALS:
        raise ValueError(f"unknown goal {goal!r}; use one of {GOALS}")
    return goal


def register_objective(name: str, *, goal: str):
    """Register ``fn(instance, committee) -> number``."""
    def decorator(fn: Callable) -> Callable:
        _store(OBJECTIVES, canonical(name), ObjectiveInfo(canonical(name), fn, _check_goal(goal)))
        return fn
    return decorator


def register_axiom(name: str, *, goal: str, verification: str = "", reference: str = ""):
    """Register ``fn(instance, committee, **params) -> CheckResult``."""
    def decorator(fn: Callable) -> Callable:
        _store(AXIOMS, canonical(name),
               AxiomInfo(canonical(name), fn, _check_goal(goal), verification, reference))
        return fn
    return decorator


def register_rule(name: str, *, goal: str, guarantees: tuple[str, ...] = (), complexity: str = "",
                  reference: str = "", partial: bool = False, description: str = ""):
    """Register ``fn(instance, **params) -> Committee``."""
    def decorator(fn: Callable) -> Callable:
        _store(RULES, canonical(name), RuleInfo(
            canonical(name), fn, _check_goal(goal), tuple(canonical(a) for a in guarantees),
            complexity, reference, bool(partial), description))
        return fn
    return decorator


def load_all() -> None:
    """Import every module of the objective, axiom and rule packages once."""
    global _loaded
    if _loaded:
        return
    for package_name in _PACKAGES:
        package = import_module(package_name)
        for module in walk_packages(package.__path__, package.__name__ + "."):
            import_module(module.name)
    _loaded = True


def _lookup(table: dict, kind: str, name: str):
    key = canonical(name)
    if key not in table:
        load_all()
    if key not in table:
        raise KeyError(f"unknown {kind} {name!r}; known: {sorted(table)}")
    return table[key]


def get_objective(name: str) -> Callable:
    return _lookup(OBJECTIVES, "objective", name).fn


def get_axiom(name: str) -> Callable:
    return _lookup(AXIOMS, "axiom", name).fn


def get_rule(name: str) -> Callable:
    return _lookup(RULES, "rule", name).fn


def rule_info(name: str) -> RuleInfo:
    return _lookup(RULES, "rule", name)


def rule_table() -> list[dict]:
    """Metadata of every registered rule, sorted by goal and name."""
    load_all()
    return [
        {"rule": info.name, "goal": info.goal, "guarantees": list(info.guarantees),
         "complexity": info.complexity, "partial": info.partial, "reference": info.reference,
         "description": info.description}
        for info in sorted(RULES.values(), key=lambda item: (GOALS.index(item.goal), item.name))
    ]
