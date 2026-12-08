"""Uniform sampling of committees."""

from random import Random

from method.core import Committee, Instance, register_rule


def _fill_random(instance: Instance, partial: Committee, seed: int) -> Committee:
    chosen = set(partial)
    remaining = [c for c in range(instance.m) if c not in chosen]
    draw = Random(seed).sample(remaining, instance.k - len(partial))
    return tuple(sorted((*partial, *draw)))


@register_rule("random", goal="baseline", guarantees=(), complexity="polynomial",
               reference="Python standard library, random.Random.sample", partial=False)
def random_committee(instance: Instance, *, seed=0) -> Committee:
    """Draw a uniform k-subset using a local seeded generator."""
    return _fill_random(instance, (), seed)
