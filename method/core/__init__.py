"""Shared data model and interfaces of the platform (the contract every module codes against)."""
from .instance import Committee, Instance
from .registry import (AXIOMS, GOALS, OBJECTIVES, RULES, canonical, get_axiom, get_objective, get_rule,
                       load_all, register_axiom, register_objective, register_rule, rule_info, rule_table)
from .results import (CheckResult, Constraint, InfeasibleError, Quotas, TooLargeError, UndecidedError,
                      constraint)
from .thresholds import as_fraction, max_justified_seats, meets_quota, min_group_size, proportional_seats

__all__ = [
    "AXIOMS", "CheckResult", "Committee", "Constraint", "GOALS", "InfeasibleError", "Instance",
    "OBJECTIVES", "Quotas", "RULES", "TooLargeError", "UndecidedError", "as_fraction", "canonical",
    "constraint", "get_axiom", "get_objective", "get_rule", "load_all", "max_justified_seats",
    "meets_quota", "min_group_size", "proportional_seats", "register_axiom", "register_objective",
    "register_rule", "rule_info", "rule_table",
]
