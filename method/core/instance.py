"""Election instances for approval-based multiwinner voting.

Notation follows the paper: an instance is ``I = (C, N, A, k)`` with
``m = |C|`` candidates, ``n = |N|`` voters, approval ballots ``A_i`` (subsets
of ``C``) and a committee size ``k``.  Candidates are the integers
``0..m-1`` and voters the integers ``0..n-1``.

Attributes are optional.  Every voter (candidate) has at most one value per
voter (candidate) attribute; ``None`` marks a missing value, and such a
voter (candidate) belongs to no group of that attribute.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property
from operator import index
from typing import Any, Hashable, Iterable, Mapping

Committee = tuple[int, ...]
"""A set of candidates stored as a strictly increasing tuple of indices."""


def _attribute_table(table: Mapping[str, Iterable[Hashable]], length: int, kind: str):
    result = {}
    for name, values in dict(table).items():
        values = tuple(values)
        if len(values) != length:
            raise ValueError(f"{kind} attribute {name!r} needs exactly {length} values")
        result[str(name)] = values
    return result


@dataclass(frozen=True, eq=False)
class Instance:
    """An approval-based multiwinner election with optional attributes.

    Instances are immutable and compare by identity, so they can be used as
    cache keys.  Use :meth:`to_dict` to compare two instances by content.
    """

    approvals: tuple[frozenset[int], ...]
    num_candidates: int
    k: int
    voter_attributes: Mapping[str, tuple[Hashable, ...]] = field(default_factory=dict)
    candidate_attributes: Mapping[str, tuple[Hashable, ...]] = field(default_factory=dict)
    candidate_names: tuple[str, ...] | None = None
    meta: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        m, k = index(self.num_candidates), index(self.k)
        if not 1 <= k <= m:
            raise ValueError("require 1 <= k <= num_candidates")
        ballots = tuple(frozenset(index(c) for c in ballot) for ballot in self.approvals)
        if not ballots:
            raise ValueError("an instance needs at least one voter")
        if any(not 0 <= c < m for ballot in ballots for c in ballot):
            raise ValueError("approved candidates must be integers in 0..m-1")
        names = self.candidate_names
        if names is not None:
            names = tuple(str(name) for name in names)
            if len(names) != m:
                raise ValueError("candidate_names needs exactly m entries")
        store = object.__setattr__
        store(self, "num_candidates", m)
        store(self, "k", k)
        store(self, "approvals", ballots)
        store(self, "voter_attributes", _attribute_table(self.voter_attributes, len(ballots), "voter"))
        store(self, "candidate_attributes", _attribute_table(self.candidate_attributes, m, "candidate"))
        store(self, "candidate_names", names)
        store(self, "meta", dict(self.meta))

    # ------------------------------------------------------------------ sizes
    @property
    def n(self) -> int:
        """Number of voters."""
        return len(self.approvals)

    @property
    def m(self) -> int:
        """Number of candidates."""
        return self.num_candidates

    # ------------------------------------------------------- derived structure
    @cached_property
    def supporter_sets(self) -> tuple[frozenset[int], ...]:
        """``N(c)`` for every candidate ``c``."""
        supporters: list[list[int]] = [[] for _ in range(self.m)]
        for voter, ballot in enumerate(self.approvals):
            for c in ballot:
                supporters[c].append(voter)
        return tuple(frozenset(group) for group in supporters)

    def supporters(self, candidate: int) -> frozenset[int]:
        """``N(c)``: the voters who approve ``candidate``."""
        return self.supporter_sets[candidate]

    @cached_property
    def approval_scores(self) -> tuple[int, ...]:
        """``|N(c)|`` for every candidate ``c``."""
        return tuple(len(group) for group in self.supporter_sets)

    @cached_property
    def _types(self):
        positions: dict[frozenset[int], int] = {}
        members: list[list[int]] = []
        for voter, ballot in enumerate(self.approvals):
            slot = positions.setdefault(ballot, len(members))
            if slot == len(members):
                members.append([])
            members[slot].append(voter)
        ballots = tuple(positions)  # insertion order = order of first occurrence
        return ballots, tuple(tuple(group) for group in members)

    @property
    def ballot_types(self) -> tuple[tuple[frozenset[int], int], ...]:
        """Distinct ballots with multiplicities, in order of first occurrence.

        Voters with identical ballots are interchangeable for every objective,
        JR-family axiom and voting rule, so algorithms should iterate over
        types (often a few hundred) instead of voters (up to 100,000).
        """
        ballots, members = self._types
        return tuple((ballot, len(group)) for ballot, group in zip(ballots, members))

    @property
    def ballot_type_voters(self) -> tuple[tuple[int, ...], ...]:
        """Voters of each ballot type, aligned with :attr:`ballot_types`."""
        return self._types[1]

    def voter_groups(self, attribute: str) -> dict[Hashable, tuple[int, ...]]:
        """``N_{t,d}`` for every value ``d`` of voter attribute ``t``.

        Values appear in order of first occurrence; voters whose value is
        ``None`` belong to no group.
        """
        return _groups(self.voter_attributes[attribute])

    def candidate_groups(self, attribute: str) -> dict[Hashable, tuple[int, ...]]:
        """``C_{t,d}`` for every value ``d`` of candidate attribute ``t``."""
        return _groups(self.candidate_attributes[attribute])

    # --------------------------------------------------------------- committees
    def committee(self, candidates: Iterable[int], *, size: int | None = None) -> Committee:
        """Validate ``candidates`` and return them as a sorted tuple.

        Partial committees (fewer than ``k`` members) are legal: first stages
        of two-stage rules return them.  Pass ``size=instance.k`` to insist on
        a full committee.
        """
        members = tuple(sorted(index(c) for c in candidates))
        if len(set(members)) != len(members):
            raise ValueError("a committee cannot contain a candidate twice")
        if any(not 0 <= c < self.m for c in members):
            raise ValueError("unknown candidate in committee")
        if len(members) > self.k:
            raise ValueError("a committee has at most k members")
        if size is not None and len(members) != size:
            raise ValueError(f"expected a committee of size {size}, got {len(members)}")
        return members

    def utilities(self, committee: Iterable[int]) -> tuple[int, ...]:
        """``u_i(W) = |A_i ∩ W|`` for every voter ``i``."""
        members = frozenset(committee)
        return tuple(len(ballot & members) for ballot in self.approvals)

    # -------------------------------------------------------------- derivations
    def _copy(self, **changes: Any) -> "Instance":
        fields = dict(
            approvals=self.approvals, num_candidates=self.num_candidates, k=self.k,
            voter_attributes=self.voter_attributes, candidate_attributes=self.candidate_attributes,
            candidate_names=self.candidate_names, meta=self.meta,
        )
        fields.update(changes)
        return Instance(**fields)

    def with_k(self, k: int) -> "Instance":
        """The same election with a different committee size."""
        return self._copy(k=k)

    def with_approvals(self, approvals: Iterable[Iterable[int]]) -> "Instance":
        """The same voters, candidates and attributes with new ballots."""
        return self._copy(approvals=tuple(frozenset(ballot) for ballot in approvals))

    def with_attributes(self, *, voter: Mapping[str, Iterable[Hashable]] | None = None,
                        candidate: Mapping[str, Iterable[Hashable]] | None = None) -> "Instance":
        """Add or replace attributes; existing ones are kept."""
        return self._copy(
            voter_attributes={**self.voter_attributes, **dict(voter or {})},
            candidate_attributes={**self.candidate_attributes, **dict(candidate or {})},
        )

    # ------------------------------------------------------------ serialization
    def to_dict(self) -> dict[str, Any]:
        """A JSON-serializable description (attribute values must be JSON types)."""
        return {
            "num_candidates": self.m,
            "k": self.k,
            "approvals": [sorted(ballot) for ballot in self.approvals],
            "voter_attributes": {name: list(values) for name, values in self.voter_attributes.items()},
            "candidate_attributes": {name: list(values) for name, values in self.candidate_attributes.items()},
            "candidate_names": None if self.candidate_names is None else list(self.candidate_names),
            "meta": dict(self.meta),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Instance":
        """Inverse of :meth:`to_dict`."""
        return cls(
            approvals=tuple(frozenset(ballot) for ballot in data["approvals"]),
            num_candidates=data["num_candidates"],
            k=data["k"],
            voter_attributes=data.get("voter_attributes") or {},
            candidate_attributes=data.get("candidate_attributes") or {},
            candidate_names=data.get("candidate_names"),
            meta=data.get("meta") or {},
        )


def _groups(values: tuple[Hashable, ...]) -> dict[Hashable, tuple[int, ...]]:
    groups: dict[Hashable, list[int]] = {}
    for item, value in enumerate(values):
        if value is not None:
            groups.setdefault(value, []).append(item)
    return {value: tuple(members) for value, members in groups.items()}
