"""Seeded statistical models of approval ballots."""
from itertools import repeat

import numpy as np

from method.core import Instance, as_fraction
from ._sampling import balanced_labels, dimensions, metadata, positive, probability, sampled_ballots


def _independent(n, m, rng, rates):
    """Draw independent entries at a common rate or a rate per candidate."""
    def draw(start, stop):
        return rng.random((stop - start, m)) < rates

    return sampled_ballots(n, m, draw)


def impartial_culture(n, m, k, *, p, seed) -> Instance:
    n, m, k = dimensions(n, m, k)
    p = probability(p, "p")
    rng = np.random.default_rng(seed)
    return Instance(_independent(n, m, rng, p), m, k,
                    meta=metadata("impartial_culture", n, m, k, p=p, seed=seed))


def euclidean(n, m, k, *, dim, radius, seed) -> Instance:
    """Draw uniform points in the unit cube and approve candidates within the closed radius."""
    from scipy.spatial.distance import cdist

    n, m, k = dimensions(n, m, k)
    dim = positive(dim, "dim")
    radius = float(radius)
    if not radius >= 0:
        raise ValueError("radius must be non-negative")
    rng = np.random.default_rng(seed)
    voters, candidates = rng.random((n, dim)), rng.random((m, dim))

    def draw(start, stop):
        return cdist(voters[start:stop], candidates) <= radius

    return Instance(sampled_ballots(n, m, draw), m, k,
                    meta=metadata("euclidean", n, m, k, dim=dim, radius=radius, seed=seed))


def resampling(n, m, k, *, p, phi, seed) -> Instance:
    """Copy a uniform fixed-size central ballot, independently resampling entries at rate phi."""
    n, m, k = dimensions(n, m, k)
    exact_rate = as_fraction(str(p))
    rate, phi = probability(exact_rate, "p"), probability(phi, "phi")
    rng = np.random.default_rng(seed)
    size = int(exact_rate * m)
    central = np.zeros(m, dtype=bool)
    central[rng.choice(m, size=size, replace=False)] = True
    central_ballot = tuple(np.flatnonzero(central).tolist())
    # Conditioned on the center, each copied-or-resampled entry is a single Bernoulli draw.
    rates = np.where(central, 1 - phi * (1 - rate), phi * rate)
    ballots = repeat(central_ballot, n) if phi == 0 else _independent(n, m, rng, rates)
    stored_rate = rate if as_fraction(rate) == exact_rate else str(exact_rate)
    return Instance(ballots, m, k, meta=metadata("resampling", n, m, k, p=stored_rate, phi=phi,
                                                seed=seed, central_ballot=central_ballot))


def party_list(n, m, k, *, parties=3, weights=None, noise=0.0, seed) -> Instance:
    """Draw voter parties, approve their entire candidate blocks, then flip entries with noise."""
    n, m, k = dimensions(n, m, k)
    parties, noise = positive(parties, "parties"), probability(noise, "noise")
    rng = np.random.default_rng(seed)
    chances = None
    if weights is not None:
        chances = np.asarray(tuple(weights), dtype=float)
        if chances.shape != (parties,) or not np.all(np.isfinite(chances) & (chances >= 0)):
            raise ValueError("weights must contain one finite non-negative weight per party")
        if not chances.any():
            raise ValueError("at least one party must have positive weight")
        weights = tuple(chances.tolist())
        chances = chances / chances.max()
        chances /= chances.sum()
    voters = rng.choice(parties, size=n, p=chances)
    candidates = balanced_labels(m, parties)

    def draw(start, stop):
        same_party = voters[start:stop, None] == candidates
        return same_party ^ (rng.random(same_party.shape) < noise)

    if noise == 0:
        blocks = [block.tolist() for block in np.array_split(np.arange(m), parties)]
        ballots = (blocks[party] for party in voters)
    else:
        ballots = sampled_ballots(n, m, draw)
    meta = metadata("party_list", n, m, k, parties=parties, weights=weights, noise=noise, seed=seed)
    return Instance(ballots, m, k, voter_attributes={"party": voters.tolist()},
                    candidate_attributes={"party": candidates.tolist()}, meta=meta)


MODELS = {"impartial_culture": impartial_culture, "euclidean": euclidean,
          "resampling": resampling, "party_list": party_list}
