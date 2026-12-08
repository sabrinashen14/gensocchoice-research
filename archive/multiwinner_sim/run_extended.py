"""Seeded comparisons and exact finite-instance welfare frontiers; stdlib only."""
import argparse
from collections import defaultdict
import csv
import hashlib
from itertools import combinations
import json
from pathlib import Path
import random
import sys
from time import perf_counter
from .core import Profile, evaluate
from .run import generate, FAMILIES, write_csv
from .advanced import AXIOMS, check_extended, elect_extended
from .budgeting import BudgetInstance, feasible_allocations, check_budget_axioms
from .opinions import (check_bjr, approval_utilities, check_diverse_literal,
                       diversity_metrics, SearchLimit)

RULES=('random','av','seq_pav','pav','gjcr','greedy_bjr','diverse_bjr')


def save_json(path,value):
    path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def summarize(rows,groups,metrics):
    grouped=defaultdict(list)
    for row in rows:grouped[tuple(row[x] for x in groups)].append(row)
    return [{**dict(zip(groups,key)),'cases':len(group),
             **{x:sum(row[x] for row in group)/len(group) for x in metrics}}
            for key,group in sorted(grouped.items())]


def approval_experiment(out,repetitions):
    records=[];rows=[]
    for family in FAMILIES:
        for k in (3,4):
            for seed in range(repetitions):
                p=generate(family,seed,k)
                record={'family':family,'seed':seed,'seats':k,'candidates':p.candidates,
                        'ballots':[sorted(a) for a in p.ballots],'results':{}}
                for rule in RULES:
                    t=perf_counter();w=elect_extended(p,rule,seed=seed);select=perf_counter()-t
                    t=perf_counter();a=check_extended(p,w);check=perf_counter()-t
                    stats=evaluate(p,w)
                    row={'family':family,'seed':seed,'seats':k,'rule':rule,
                         'committee':json.dumps(w),'mean_utility':stats['mean_utility'],
                         'total_utility':stats['total_utility'],'coverage':stats['represented_fraction'],
                         'selection_seconds':select,'checking_seconds':check,
                         **{x:a[x]['satisfied'] for x in AXIOMS},**diversity_metrics(p,w)}
                    rows.append(row);record['results'][rule]={'metrics':row,'axioms':a}
                records.append(record)
    write_csv(out/'approval_trials.csv',rows)
    write_csv(out/'approval_summary.csv',summarize(rows,['family','seats','rule'],
              ['mean_utility','total_utility','coverage','selection_seconds','checking_seconds',
               'mean_pairwise_hamming','opinion_space_distance',*AXIOMS]))
    save_json(out/'approval_elections.json',records)
    print(f'Approval: {len(records)} elections, {len(rows)} rule outcomes',flush=True)


def frontier_experiment(out,repetitions):
    rows=[];witnesses=[]
    for family in FAMILIES:
        for seed in range(repetitions):
            p=generate(family,seed,3,voters=12,candidates=8)
            candidates=[]
            for w in combinations(range(8),3):
                a=check_extended(p,w)
                u=[len(ballot&set(w)) for ballot in p.ballots]
                candidates.append((w,sum(u),sum(x>0 for x in u),a))
            best_welfare=max(x[1] for x in candidates);best_coverage=max(x[2] for x in candidates)
            for axiom in AXIOMS:
                feasible=[x for x in candidates if x[3][axiom]['satisfied']]
                if not feasible:raise AssertionError(f'No {axiom} allocation found')
                welfare=max(x[1] for x in feasible);coverage=max(x[2] for x in feasible)
                # Ratios are defined as 1 for the all-zero objective; losses are 0.
                rows.append({'family':family,'seed':seed,'axiom':axiom,
                             'unconstrained_welfare':best_welfare,'best_fair_welfare':welfare,
                             'welfare_price':best_welfare/welfare if welfare else (1.0 if best_welfare==0 else None),
                             'welfare_loss_fraction':1-welfare/best_welfare if best_welfare else 0.0,
                             'unconstrained_coverage':best_coverage,'best_fair_coverage':coverage,
                             'coverage_price':best_coverage/coverage if coverage else (1.0 if best_coverage==0 else None),
                             'coverage_loss_fraction':1-coverage/best_coverage if best_coverage else 0.0,
                             'fair_committees':len(feasible)})
                winner=min((x for x in feasible if x[1]==welfare),key=lambda x:x[0])
                witnesses.append({'family':family,'seed':seed,'axiom':axiom,
                                  'ballots':[sorted(a) for a in p.ballots],
                                  'best_fair_welfare_committee':winner[0]})
    write_csv(out/'welfare_frontiers.csv',rows)
    write_csv(out/'welfare_summary.csv',summarize(rows,['axiom'],
              ['welfare_price','welfare_loss_fraction','coverage_price','coverage_loss_fraction']))
    save_json(out/'frontier_committees.json',witnesses)
    print(f'Frontiers: {len(rows)} exact axiom/election optimizations',flush=True)


def opinion_experiment(out,repetitions):
    rows=[];records=[]
    for family in FAMILIES:
        for k in (2,3):
            for seed in range(repetitions):
                p=generate(family,seed,k,voters=6,candidates=5);u=approval_utilities(p)
                for rule in RULES:
                    w=elect_extended(p,rule,seed=seed)
                    t=perf_counter()
                    a=check_bjr(u,w)
                    literal=check_bjr(u,w,literal_2026=True)
                    diverse=check_diverse_literal(p,w)
                    rows.append({'family':family,'seed':seed,'seats':k,'rule':rule,
                                 'bjr_set':a['satisfied'],'literal_2026_bjr':literal['satisfied'],
                                 'literal_2026_diverse':diverse['satisfied'],
                                 'checking_seconds':perf_counter()-t,**diversity_metrics(p,w)})
                    records.append({'family':family,'seed':seed,'seats':k,'rule':rule,
                                    'ballots':[sorted(a) for a in p.ballots],'committee':w,
                                    'bjr_set':a,'literal_2026_bjr':literal,'literal_2026_diverse':diverse})
    write_csv(out/'opinion_trials.csv',rows)
    write_csv(out/'opinion_summary.csv',summarize(rows,['rule'],
              ['bjr_set','literal_2026_bjr','literal_2026_diverse','mean_pairwise_hamming','opinion_space_distance']))
    save_json(out/'opinion_assignments.json',records)
    print(f'Opinions: {len(rows)} small-instance rule outcomes',flush=True)


def budgeting_experiment(out,repetitions):
    rows=[];records=[]
    for seed in range(repetitions):
        rng=random.Random(1000+seed)
        costs=tuple(rng.randint(1,3) for _ in range(5))
        u=tuple(tuple(rng.randint(0,5) for _ in range(5)) for _ in range(6))
        instance=BudgetInstance(u,costs,4)
        allocations=[]
        for w in feasible_allocations(instance):
            a=check_budget_axioms(instance,w)
            utility=[sum(row[c] for c in w) for row in u]
            allocations.append((w,sum(utility),a))
        best=lambda pool: min(pool,key=lambda x:(-x[1],x[0]))
        optimum=best(allocations)
        greedy=[]
        for c in sorted(range(5),key=lambda c:(-sum(row[c] for row in u)/costs[c],c)):
            if sum(costs[q] for q in greedy)+costs[c]<=4:greedy.append(c)
        chosen={'welfare_optimum':optimum,'density_greedy':next(x for x in allocations if set(x[0])==set(greedy)),
                'best_pb_ejr':best([x for x in allocations if x[2]['pb_ejr']['satisfied']]),
                'best_pb_fjr':best([x for x in allocations if x[2]['pb_fjr']['satisfied']])}
        for rule,(w,utility,a) in chosen.items():
            if w:
                cb=check_bjr(u,w,costs=costs,budget=4)
                approx=check_bjr(u,w,costs=costs,budget=4,b=1,d=2)
            else:
                cb=approx={'satisfied':False,'reason':'Empty allocation cannot represent voters'}
            rows.append({'seed':seed,'rule':rule,'allocation':json.dumps(w),
                         'cost':sum(costs[c] for c in w),'total_additive_utility':utility,
                         'welfare_loss_fraction':1-utility/optimum[1] if optimum[1] else 0,
                         'pb_ejr':a['pb_ejr']['satisfied'],'pb_fjr':a['pb_fjr']['satisfied'],
                         'finite_cost_bjr':cb['satisfied'],'finite_approx_cost_bjr':approx['satisfied']})
            records.append({'seed':seed,'rule':rule,'utilities':u,'costs':costs,'budget':4,
                            'allocation':w,'axioms':a,'cost_bjr':cb,'approx_cost_bjr':approx})
    write_csv(out/'budget_trials.csv',rows)
    write_csv(out/'budget_summary.csv',summarize(rows,['rule'],
              ['total_additive_utility','welfare_loss_fraction','pb_ejr','pb_fjr','finite_cost_bjr','finite_approx_cost_bjr']))
    save_json(out/'budget_instances.json',records)
    print(f'Budgeting: {len(rows)} allocations, exact EJR/FJR and finite cBJR',flush=True)


def run(output,repetitions):
    if type(repetitions) is not int or repetitions<1:raise ValueError('Require positive repetitions')
    output.mkdir(parents=True,exist_ok=False)
    started=perf_counter()
    approval_experiment(output,repetitions)
    frontier_experiment(output,repetitions)
    opinion_experiment(output,repetitions)
    budgeting_experiment(output,repetitions)
    save_json(output/'manifest.json',{
        'repetitions':repetitions,'seeds':list(range(repetitions)),'python':sys.version,
        'elapsed_seconds':perf_counter()-started,'rules':RULES,'axioms':AXIOMS,
        'approval':{'n':24,'m':8,'k':[3,4],'families':FAMILIES},
        'frontiers':{'n':12,'m':8,'k':3,'all_committees':True},
        'opinions':{'n':6,'m':5,'k':[2,3],'epsilon':.3,'distance':'normalized Hamming',
                    'deviations':'finite complete synthetic universe; set-version for Fish BJR'},
        'budgeting':{'n':6,'m':5,'B':4,'utilities':'integer 0..5','costs':'integer 1..3',
                     'b':1,'d':2,'no_llm_inference':True},
        'source_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                         for p in sorted(Path(__file__).parent.glob('*.py'))},
        'output_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                         for p in sorted(output.iterdir()) if p.is_file()}})
    print(f'Completed in {perf_counter()-started:.2f}s: {output}',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=Path('research_stage2/results'))
    parser.add_argument('--repetitions',type=int,default=20)
    args=parser.parse_args();run(args.output,args.repetitions)
