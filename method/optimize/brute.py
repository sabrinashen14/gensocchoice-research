"""Exact size-k optimization and uniform sampling of feasible committees."""
from __future__ import annotations

import math
import random
from collections.abc import Iterator
from dataclasses import dataclass, replace
from fractions import Fraction
from importlib import import_module
from itertools import accumulate, combinations
from numbers import Number
from operator import index

import numpy as np

from method.core import (Committee, Constraint, Instance, TooLargeError, as_fraction,
                         canonical, constraint, get_objective)


@dataclass(frozen=True)
class OptResult:
    """An optimum and its search count. Unconstrained enumeration counts the full space."""

    committee: Committee | None
    value: Number | None
    feasible: bool
    method: str
    evaluated: int


def committee_count(m: int, k: int) -> int:
    """Number of size-k subsets of m candidates."""
    return math.comb(m, k)


_DEFAULT_LIMIT = 3_000_000
_BITS = np.left_shift(np.uint64(1), np.arange(64, dtype=np.uint64))


def _enumeration_count(instance, limit):
    count = committee_count(instance.m, instance.k)
    if count > limit:
        raise TooLargeError(f"Enumeration needs {count} committees, exceeding the limit of {limit}")
    return count


def _constraints(items):
    if isinstance(items, (str, Constraint)) or callable(items):
        items = (items,)
    specs = []
    for item in items:
        spec = constraint(item) if isinstance(item, str) else item
        if isinstance(spec, Constraint) and canonical(spec.name) == "exo":
            attributes = spec.params.get("attributes")
            if isinstance(attributes, Iterator):
                # Every committee must be checked against the same attributes.
                spec = replace(spec, params={**spec.params, "attributes": tuple(attributes)})
        specs.append(spec)
    return tuple(specs)


def _checks(constraints):
    return tuple(item.holds if isinstance(item, Constraint) else item for item in constraints)


def _holds(checks, instance, committee):
    return all(check(instance, committee) for check in checks)


def _approval_scores(instance):
    scores = [0] * instance.m
    for ballot, count in instance.ballot_types:
        for candidate in ballot:
            scores[candidate] += count
    return scores


def _native(value):
    return value.item() if isinstance(value, np.generic) else value


class _Scorer:
    """Score a block of committee rows. Thiele scores stay scaled until returned."""

    def __init__(self, instance, objective):
        self.instance = instance
        self.kind = canonical(objective) if isinstance(objective, str) else None
        self.dtype = np.int64
        self.words = (instance.m + 63) // 64
        if self.kind == "sw":
            self.approvals = np.asarray(_approval_scores(instance), dtype=self.dtype)
            return
        if self.kind != "cov":
            if isinstance(objective, str) or callable(objective):
                self.kind = "callable"
                self.fn = get_objective(objective) if isinstance(objective, str) else objective
                self.dtype = object
                return
            self.kind = "thiele"
            weights = [as_fraction(_native(w)) for w in objective]
            if len(weights) != instance.k:
                raise ValueError(f"Expected {instance.k} Thiele weights, got {len(weights)}")
            self.scale = math.lcm(*(w.denominator for w in weights))
            increments = (w.numerator * (self.scale // w.denominator) for w in weights)
            prefix = list(accumulate(increments, initial=0))
            if instance.n * max(map(abs, prefix)) > np.iinfo(np.int64).max:
                self.dtype = object  # Python integers keep large common denominators exact.
            self.prefix = np.asarray(prefix, dtype=self.dtype)

        self.ballots = []
        for ballot, count in instance.ballot_types:
            if ballot:
                mask = sum(1 << c for c in ballot)
                if self.words == 1:
                    packed = np.uint64(mask)
                else:
                    packed = np.frombuffer(mask.to_bytes(8 * self.words, "little"), dtype="<u8")
                self.ballots.append((packed, count))

    def scores(self, rows):
        if self.kind == "sw":
            return self.approvals[rows].sum(axis=1)
        if self.kind == "callable":
            values = (_native(self.fn(self.instance, tuple(row.tolist()))) for row in rows)
            return np.fromiter(values, dtype=object, count=len(rows))

        if self.words == 1:
            masks = np.bitwise_or.reduce(_BITS[rows], axis=1)
        else:
            masks = np.zeros((len(rows), self.words), dtype=np.uint64)
            np.bitwise_or.at(masks, (np.arange(len(rows))[:, None], rows // 64), _BITS[rows % 64])
        scores = np.zeros(len(rows), dtype=self.dtype)
        for ballot, count in self.ballots:
            common = masks & ballot
            if self.kind == "cov":
                covered = common != 0 if self.words == 1 else common.any(axis=1)
                scores += covered * count
            else:
                hits = np.bitwise_count(common)
                if self.words > 1:
                    hits = hits.sum(axis=1, dtype=np.intp)
                scores += self.prefix[hits] * count
        return scores

    def value(self, score):
        if self.kind == "thiele":
            return Fraction(int(score), self.scale)
        return _native(score)


def _committee_batches(instance, count):
    """Generate lexicographic rows, bounding the space used by each score kernel."""
    m, k = instance.m, instance.k
    width = max(k, (m + 63) // 64)
    batch_size = max(1, min(8192, 262144 // width))
    row_type = np.dtype((np.min_scalar_type(m - 1), (k,)))
    committees = combinations(range(m), k)
    for start in range(0, count, batch_size):
        size = min(batch_size, count - start)
        yield start, np.fromiter(committees, dtype=row_type, count=size)


def _score_table(instance, count, *scorers):
    """Keep one scalar per objective and committee, indexed by lexicographic rank."""
    columns = [np.empty(count, dtype=scorer.dtype) for scorer in scorers]
    for start, rows in _committee_batches(instance, count):
        for column, scorer in zip(columns, scorers):
            column[start:start + len(rows)] = scorer.scores(rows)
    return columns


def _committee_at(instance, rank):
    """Recover one combination by skipping lexicographic blocks of a known size."""
    rank = int(rank)
    left = instance.k
    members = []
    for candidate in range(instance.m):
        if rank == 0:
            members.extend(range(candidate, candidate + left))
            break
        if left == 1:
            members.append(candidate + rank)
            break
        block = math.comb(instance.m - candidate - 1, left - 1)
        if rank < block:
            members.append(candidate)
            left -= 1
        else:
            rank -= block
    return tuple(members)


def best_committee(instance: Instance, objective="sw", constraints=(), *, method="auto",
                   limit=_DEFAULT_LIMIT, lexicographic=True) -> OptResult:
    """Maximize an objective, testing constraints in descending score order.

    An explicitly requested enumeration observes its size limit. In automatic
    mode unconstrained welfare uses the top approval scores at every size.
    """
    if method not in ("auto", "enumeration", "ilp"):
        raise ValueError(f"Unknown optimization method {method!r}")
    specs = _constraints(constraints)
    count = (_enumeration_count(instance, limit) if method == "enumeration"
             else committee_count(instance.m, instance.k))
    if method != "ilp" and not specs and isinstance(objective, str) and canonical(objective) == "sw":
        approvals = _approval_scores(instance)
        top = sorted(range(instance.m), key=approvals.__getitem__, reverse=True)[:instance.k]
        return OptResult(tuple(sorted(top)), sum(approvals[c] for c in top), True, "av", count)

    if method == "ilp" or (method == "auto" and count > limit):
        try:
            ilp = import_module("method.optimize.ilp")
        except ImportError as exc:
            raise TooLargeError(f"The ILP backend is unavailable for a space of {count} committees") from exc
        if method == "auto" and not ilp.supports(objective, specs):
            raise TooLargeError(f"The ILP backend does not support this search over {count} committees")
        return ilp.best_committee_ilp(instance, objective, specs, lexicographic=lexicographic)

    scorer = _Scorer(instance, objective)
    if not specs:
        best_score = None
        for _, rows in _committee_batches(instance, count):
            scores = scorer.scores(rows)
            pos = int(scores.argmax())
            if best_score is None or scores[pos] > best_score:
                best_score = scores[pos]
                winner = tuple(rows[pos].tolist())
        return OptResult(winner, scorer.value(best_score), True, "enumeration", count)

    scores, = _score_table(instance, count, scorer)
    # Reversing both the input and the sorted ranks preserves lexicographic ties
    # in descending order, including for arbitrary exact numeric callback values.
    order = count - 1 - np.argsort(scores[::-1], kind="stable")[::-1]
    checks = _checks(specs)
    for evaluated, rank in enumerate(order, 1):
        committee = _committee_at(instance, rank)
        if _holds(checks, instance, committee):
            return OptResult(committee, scorer.value(scores[rank]), True, "enumeration", evaluated)
    return OptResult(None, None, False, "enumeration", count)


def _draw_committees(instance, samples, seed, limit):
    candidates = range(instance.m)
    if samples is None:
        count = _enumeration_count(instance, limit)
        return count, combinations(candidates, instance.k)
    count = index(samples)
    if count < 0:
        raise ValueError("samples must be non-negative")
    rng = random.Random(seed)
    return count, (tuple(sorted(rng.sample(candidates, instance.k))) for _ in range(count))


def feasible_fraction(instance: Instance, constraints, *, samples=None, seed=0,
                      limit=_DEFAULT_LIMIT) -> float:
    """Share of enumerated or independently sampled committees that are feasible."""
    checks = _checks(_constraints(constraints))
    count, committees = _draw_committees(instance, samples, seed, limit)
    if not count:
        return math.nan
    return sum(_holds(checks, instance, committee) for committee in committees) / count


def candidate_prevalence(instance: Instance, constraints, *, samples=None, seed=0,
                         limit=_DEFAULT_LIMIT) -> tuple[float, ...]:
    """Inclusion frequency conditional on feasibility, or NaN without observations."""
    checks = _checks(_constraints(constraints))
    _, committees = _draw_committees(instance, samples, seed, limit)
    counts = [0] * instance.m
    feasible = 0
    for committee in committees:
        if _holds(checks, instance, committee):
            feasible += 1
            for candidate in committee:
                counts[candidate] += 1
    if not feasible:
        return (math.nan,) * instance.m
    return tuple(count / feasible for count in counts)
