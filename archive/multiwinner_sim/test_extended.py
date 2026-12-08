"""Independent coalition/assignment oracles and literature regression cases."""
from itertools import combinations, product
from fractions import Fraction
import random
import unittest
import contextlib
import io
import json
import hashlib
from pathlib import Path
import tempfile
from .core import Profile, elect
from .advanced import AXIOMS, check_extended, elect_extended, check_rank_pjr_plus
from .opinions import check_bjr, check_diverse_literal, approval_utilities, diverse_greedy, SearchLimit, audit_assignment
from .budgeting import BudgetInstance, check_budget_axioms


def reference(p,w):
    out={a:True for a in AXIOMS};n=len(p.ballots);k=p.seats
    for size in range(1,n+1):
        for S in combinations(range(n),size):
            common=set.intersection(*(set(p.ballots[i]) for i in S))
            union=set.union(*(set(p.ballots[i]) for i in S))&set(w)
            individual=max(len(p.ballots[i]&set(w)) for i in S)
            for ell in range(1,k+1):
                if size*k>=ell*n:
                    if len(common)>=ell:
                        if individual<ell:out['ejr']=False
                        if len(union)<ell:out['pjr']=False
                        if ell==1 and individual==0:out['jr']=False
                    if common-set(w):
                        if individual<ell:out['ejr_plus']=False
                        if len(union)<ell:out['pjr_plus']=False
                if individual>=ell and len(union)>=ell:continue
                for t in range(ell,min(p.candidates,size*k//n)+1):
                    for T in combinations(range(p.candidates),t):
                        if all(len(p.ballots[i]&set(T))>=ell for i in S):
                            if individual<ell:out['fjr']=False
                            if len(union)<ell:out['fpjr']=False
    return out


def assignment_oracle(u,w,costs=None,budget=None,b=0,d=1,literal=False,selected_deviations=False):
    n=len(u);costs=[1]*len(u[0]) if costs is None else costs
    B=len(w) if budget is None else budget
    for ass in product(w,repeat=n):
        if any(not costs[c]*n//B<=ass.count(c)<=(costs[c]*n+B-1)//B for c in w):continue
        valid=True
        for size in range(1,n+1):
            for S in combinations(range(n),size):
                for q in range(len(costs)):
                    if not literal and not selected_deviations and q in w:continue
                    if Fraction(size)<Fraction(str(d))*((costs[q]*n+B-1)//B):continue
                    if literal:violation=all(u[i][q] and ass[i]!=q for i in S)
                    else:
                        violation=any(all(u[i][q]>=theta and u[i][ass[i]]<theta-b for i in S)
                                      for theta in range(1,max(max(row) for row in u)+1))
                    if violation:valid=False;break
                if not valid:break
            if not valid:break
        if valid:return True
    return False


class ExtendedTests(unittest.TestCase):
    def test_seven_axioms_match_coalition_oracle(self):
        rng=random.Random(301)
        for _ in range(18):
            p=Profile(tuple(frozenset(c for c in range(5) if rng.random()<.5) for _ in range(5)),5,3)
            for w in combinations(range(5),3):
                actual=check_extended(p,w)
                self.assertEqual({a:v['satisfied'] for a,v in actual.items()},reference(p,w))
                for a,v in actual.items():
                    if v['satisfied']:continue
                    x=v['witness'];S=x['voter_ids'];ell=x['ell']
                    self.assertTrue(S)
                    if a in ('fjr','fpjr'):
                        T=set(x['witness_candidates'])
                        self.assertGreaterEqual(len(S)*p.seats,len(T)*len(p.ballots))
                        self.assertTrue(all(len(p.ballots[i]&T)>=ell for i in S))

    def test_implications_and_pav_gjcr_guarantees(self):
        rng=random.Random(44)
        implications=[('fjr','ejr'),('fjr','fpjr'),('fpjr','pjr'),('ejr','pjr'),('pjr','jr'),
                      ('pjr_plus','pjr'),('ejr_plus','pjr_plus'),('ejr_plus','ejr')]
        for _ in range(30):
            p=Profile(tuple(frozenset(c for c in range(6) if rng.random()<.5) for _ in range(8)),6,3)
            for rule in ('av','seq_pav','pav','gjcr','random','diverse_bjr'):
                a=check_extended(p,elect_extended(p,rule))
                for stronger,weaker in implications:self.assertFalse(a[stronger]['satisfied'] and not a[weaker]['satisfied'])
                if rule in ('pav','gjcr'):self.assertTrue(a['ejr_plus']['satisfied'])

    def test_pav_fails_fpjr_paper_example(self):
        p=Profile(tuple(map(frozenset,[{0,1,2,3},{0,1,2,4},{0,1,2,5},{6,7,8},{9,10,11},{12,13,14}])),15,12)
        a=check_extended(p,elect(p,'pav'))
        self.assertTrue(a['ejr_plus']['satisfied']);self.assertFalse(a['fpjr']['satisfied']);self.assertFalse(a['fjr']['satisfied'])

    def test_fjr_does_not_imply_ejr_plus(self):
        p=Profile((frozenset({0,1}),frozenset({0,2})),3,2);a=check_extended(p,(1,2))
        self.assertTrue(a['fjr']['satisfied']);self.assertFalse(a['ejr_plus']['satisfied'])

    def test_bjr_matches_assignment_coalition_oracle(self):
        rng=random.Random(8)
        for _ in range(12):
            u=tuple(tuple(rng.randrange(4) for _ in range(4)) for _ in range(4))
            for w in combinations(range(4),2):
                self.assertEqual(check_bjr(u,w)['satisfied'],assignment_oracle(u,w))
                costs=[1,1,2,2]
                if sum(costs[c] for c in w)<=3:
                    for b,d in [(0,1),(1,1),(0,2)]:
                        a=check_bjr(u,w,costs=costs,budget=3,b=b,d=d)
                        self.assertEqual(a['satisfied'],assignment_oracle(u,w,costs,3,b,d,selected_deviations=True))

    def test_literal_2026_distinct_from_original(self):
        u=((1,1,1),)*4
        self.assertTrue(check_bjr(u,(0,1))['satisfied'])
        for w in combinations(range(3),2):
            self.assertFalse(check_bjr(u,w,literal_2026=True)['satisfied'])
            self.assertEqual(check_bjr(u,w,literal_2026=True)['satisfied'],assignment_oracle(u,w,literal=True))

    def test_bjr_set_variant_excludes_selected(self):
        u=((1,0),)*4
        self.assertTrue(check_bjr(u,(0,1))['satisfied'])
        self.assertFalse(check_bjr(u,(0,1),set_variant=False)['satisfied'])

    def test_cost_balance_approximation_and_validation(self):
        u=((3,0,3),(3,0,3),(0,3,0),(0,3,0))
        self.assertTrue(check_bjr(u,(0,1),costs=(1,1,1),budget=2)['satisfied'])
        a=check_bjr(u,(0,),costs=(1,1,1),budget=4)
        self.assertFalse(a['satisfied']);self.assertIn('capacity',a['reason'])
        for kwargs in [dict(b=-1),dict(d=.9),dict(costs=(0,1,1),budget=2)]:
            with self.assertRaises(ValueError):check_bjr(u,(0,1),**kwargs)
        with self.assertRaises(SearchLimit):check_bjr(u,(0,1),max_states=0)

    def test_diverse_algorithm_paper_example(self):
        p=Profile(tuple(map(frozenset,[{0},{0,1},{1,2}])),3,2)
        r=diverse_greedy(p,epsilon=.7)
        self.assertEqual(r['committee'],(0,2))
        self.assertTrue(check_bjr(approval_utilities(p),r['committee'])['satisfied'])

    def test_diverse_literal_local_swap(self):
        p=Profile((frozenset(),frozenset()),2,1)
        self.assertFalse(check_diverse_literal(p,(0,))['satisfied'])
        p=Profile((frozenset(),frozenset()),2,2)
        self.assertTrue(check_diverse_literal(p,(0,1))['satisfied'])

    def test_budget_specializes_to_approval(self):
        p=Profile(tuple(map(frozenset,[{0,1},{0,2},{1,3},{2,3}])),4,2)
        instance=BudgetInstance(approval_utilities(p),(1,)*4,2)
        for w in combinations(range(4),2):
            a=check_extended(p,w);b=check_budget_axioms(instance,w)
            self.assertEqual(a['fjr']['satisfied'],b['pb_fjr']['satisfied'])
            self.assertEqual(a['ejr']['satisfied'],b['pb_ejr']['satisfied'])

    def test_budget_cardinal_and_validation(self):
        instance=BudgetInstance(((3,0,2),(3,0,2),(0,3,2)),(1,1,2),2)
        self.assertFalse(check_budget_axioms(instance,(2,))['pb_fjr']['satisfied'])
        self.assertTrue(check_budget_axioms(instance,(0,1))['pb_fjr']['satisfied'])
        with self.assertRaises(ValueError):check_budget_axioms(instance,(0,2))
        with self.assertRaises(ValueError):BudgetInstance(((float('nan'),),),(1,),1)

    def test_assignment_audit_certificates_and_witnesses(self):
        u=((3,0,3),(3,0,3),(0,3,0),(0,3,0))
        for costs,budget in [(None,None),((1,1,1),2)]:
            result=check_bjr(u,(0,1),costs=costs,budget=budget)
            self.assertTrue(audit_assignment(u,(0,1),result['assignment'],costs=costs,budget=budget)['assignment_valid'])
        bad=audit_assignment(u,(0,1),(1,1,0,0))
        self.assertFalse(bad['assignment_valid'])
        self.assertEqual(bad['reason'],'Blocking coalition')
        self.assertFalse(audit_assignment(u,(0,1),(0,0,0,1))['assignment_valid'])

    def test_runner_reproducibility_hashes_and_overwrite_protection(self):
        from .run_extended import run
        with tempfile.TemporaryDirectory() as temporary:
            first=Path(temporary)/'first';second=Path(temporary)/'second'
            with contextlib.redirect_stdout(io.StringIO()):
                run(first,1);run(second,1)
            # Timings intentionally vary, election choices and evidence do not.
            def strip_timing(value):
                if isinstance(value,dict):
                    return {k:strip_timing(v) for k,v in value.items() if not k.endswith('_seconds')}
                if isinstance(value,list):return [strip_timing(x) for x in value]
                return value
            for name in ['approval_elections.json','opinion_assignments.json','budget_instances.json','frontier_committees.json']:
                self.assertEqual(strip_timing(json.loads((first/name).read_text())),
                                 strip_timing(json.loads((second/name).read_text())))
            manifest=json.loads((first/'manifest.json').read_text())
            for name,digest in manifest['output_sha256'].items():
                self.assertEqual(hashlib.sha256((first/name).read_bytes()).hexdigest(),digest)
            with self.assertRaises(FileExistsError):run(first,1)

    def test_rank_pjr_plus(self):
        self.assertFalse(check_rank_pjr_plus(((0,1,2),(0,2,1)),(1,2))['satisfied'])
        self.assertTrue(check_rank_pjr_plus(((0,1,2),(0,2,1)),(0,1))['satisfied'])
        with self.assertRaises(ValueError):check_rank_pjr_plus(((0,0,1),),(0,))


if __name__=='__main__':unittest.main()
