"""Exact approval axioms for small elections. See research_stage2/AXIOMS.md.

Candidate-witness searches avoid enumerating voter coalitions. PJR+ here uses
an exponential-in-k union search, not the polynomial submodular algorithm.
"""
from itertools import combinations
from math import comb
import random

from .core import check_axioms, elect

AXIOMS = ('jr', 'pjr', 'ejr', 'pjr_plus', 'ejr_plus', 'fjr', 'fpjr')


def subsets(items, maximum=None):
    items = tuple(sorted(items))
    for size in range(len(items) + 1 if maximum is None else min(maximum, len(items)) + 1):
        yield from combinations(items, size)


def check_extended(profile, committee):
    w = profile.validate_committee(committee)
    m, k, n = profile.candidates, profile.seats, len(profile.ballots)
    work = sum(comb(m, t) * sum(comb(k, ell - 1) for ell in range(1, t + 1))
               for t in range(1, k + 1))
    if work > 2_000_000:
        return _coalition_fallback(profile, w)
    result = check_axioms(profile, w)
    result.update({a: {'satisfied': True, 'witness': None}
                   for a in AXIOMS if a not in result})
    elected = [a & w for a in profile.ballots]

    def fail(name, ell, voters, witness_set, required):
        if result[name]['satisfied']:
            result[name] = {'satisfied': False, 'witness': {
                'ell': ell, 'voter_ids': voters, 'witness_candidates': list(witness_set),
                'required_group_size': required,
                'approved_winners_union': sorted(set().union(*(elected[i] for i in voters))),
                'individual_utilities': [len(elected[i]) for i in voters]}}

    for c in range(m):
        if c in w:
            continue
        for ell in range(1, k + 1):
            required = (ell * n + k - 1) // k
            supporters = [i for i, a in enumerate(profile.ballots) if c in a]
            bad = [i for i in supporters if len(elected[i]) < ell]
            if len(bad) >= required:
                fail('ejr_plus', ell, bad, [c], required)
            if result['pjr_plus']['satisfied']:
                for allowed in combinations(sorted(w), ell - 1):
                    bad = [i for i in supporters if elected[i] <= set(allowed)]
                    if len(bad) >= required:
                        fail('pjr_plus', ell, bad, [c], required)
                        break

    # A weakly ell-cohesive group can afford T, and every member approves ell
    # members of T. |T| need not equal ell. This distinction is essential.
    for t in range(1, k + 1):
        required = (t * n + k - 1) // k
        for witness in combinations(range(m), t):
            T = frozenset(witness)
            for ell in range(1, t + 1):
                eligible = [i for i, a in enumerate(profile.ballots) if len(a & T) >= ell]
                if len(eligible) < required:
                    continue
                bad = [i for i in eligible if len(elected[i]) < ell]
                if len(bad) >= required:
                    fail('fjr', ell, bad, witness, required)
                if result['fpjr']['satisfied']:
                    for allowed in combinations(sorted(w), ell - 1):
                        bad = [i for i in eligible if elected[i] <= set(allowed)]
                        if len(bad) >= required:
                            fail('fpjr', ell, bad, witness, required)
                            break
    return result


def elect_extended(profile, rule, seed=0, epsilon=.3):
    if rule in ('av', 'seq_pav', 'pav'):
        return elect(profile, rule)
    if rule == 'random':
        return tuple(sorted(random.Random(seed).sample(range(profile.candidates), profile.seats)))
    if rule == 'gjcr':
        w = set()
        n, k = len(profile.ballots), profile.seats
        for ell in range(k, 0, -1):
            while True:
                options = [c for c in range(profile.candidates) if c not in w
                           and sum(c in a and len(a & w) < ell for a in profile.ballots) * k >= ell * n]
                if not options:
                    break
                w.add(options[0])
        # Monotone completion preserves EJR+ with respect to the original k.
        for c in elect(profile, 'av') + tuple(range(profile.candidates)):
            if len(w) == k:
                break
            w.add(c)
        return tuple(sorted(w))
    if rule in ('greedy_bjr', 'diverse_bjr'):
        from .opinions import diverse_greedy
        return diverse_greedy(profile, epsilon=epsilon, diversity=rule == 'diverse_bjr')['committee']
    raise ValueError(f'Unknown rule {rule!r}')


def check_rank_pjr_plus(rankings, committee):
    """Strict rankings only: check PJR+ on every top-r approval prefix."""
    from .core import Profile
    rows = tuple(tuple(row) for row in rankings)
    if not rows or not rows[0]:
        raise ValueError('Require complete rankings')
    m = len(rows[0])
    if any(len(row) != m or set(row) != set(range(m)) for row in rows):
        raise ValueError('Every strict ranking must be a permutation of candidate IDs')
    w = tuple(committee)
    Profile(tuple(frozenset() for _ in rows), m, len(w)).validate_committee(w)
    for r in range(1, m + 1):
        p = Profile(tuple(frozenset(row[:r]) for row in rows), m, len(w))
        result = check_extended(p, w)['pjr_plus']
        if not result['satisfied']:
            return {'satisfied': False, 'rank_cutoff': r, 'witness': result['witness']}
    return {'satisfied': True, 'rank_cutoff': None, 'witness': None}


def _coalition_fallback(profile, w):
    """Alternative exact search for few voters but larger candidate sets."""
    n, m, k = len(profile.ballots), profile.candidates, profile.seats
    work = sum(comb(n,s)*sum(comb(m,t) for t in range(1,min(m,s*k//n)+1)) for s in range(1,n+1))
    if n > 10 or work > 3_000_000:
        raise ValueError('Extended checking exceeds both exact-search limits')
    result = {a: {'satisfied': True, 'witness': None} for a in AXIOMS}
    for size in range(1,n+1):
        for ids in combinations(range(n),size):
            common=set.intersection(*(set(profile.ballots[i]) for i in ids))
            union=set.union(*(set(profile.ballots[i]) for i in ids))
            collective=len(union&w)
            individual=max(len(profile.ballots[i]&w) for i in ids)
            def fail(a,ell,T):
                if result[a]['satisfied']:
                    result[a]={'satisfied':False,'witness':{
                        'ell':ell,'voter_ids':list(ids),'witness_candidates':sorted(T),
                        'required_group_size':(len(T)*n+k-1)//k if a in ('fjr','fpjr') else (ell*n+k-1)//k,
                        'approved_winners_union':sorted(union&w),
                        'individual_utilities':[len(profile.ballots[i]&w) for i in ids]}}
            for ell in range(1,min(k,size*k//n)+1):
                if len(common)>=ell:
                    if individual<ell:fail('ejr',ell,sorted(common)[:ell])
                    if collective<ell:fail('pjr',ell,sorted(common)[:ell])
                    if ell==1 and individual==0:fail('jr',ell,sorted(common)[:1])
                if common-w:
                    if individual<ell:fail('ejr_plus',ell,[min(common-w)])
                    if collective<ell:fail('pjr_plus',ell,[min(common-w)])
            for a,ell in [('fjr',individual+1),('fpjr',collective+1)]:
                if not result[a]['satisfied']:continue
                found=False
                for t in range(ell,min(m,size*k//n)+1):
                    for T in combinations(range(m),t):
                        if all(len(profile.ballots[i]&set(T))>=ell for i in ids):
                            fail(a,ell,T);found=True;break
                    if found:break
    return result
