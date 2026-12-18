"""Held-out matched-seed evaluation of Q-learning within each architecture."""
import argparse,json
from pathlib import Path
from agents.language_v4 import LanguageV4
from agents.q_learning import QLearner
from rl_game_v5 import (ROOT,load_engine,ARCHITECTURES,POLICIES,check_seeds,simulate,
                        summarize,frozen_snapshot,settings_from_v1)
from evaluate import paired
from evaluate_v2 import paired_reward
from train_rl import digest


def check_training(q,arch,settings,reference):
    m=q.metadata
    if (m.get('architecture')!=arch or m.get('experiment_version')!='v5'
            or m.get('reward_version')!='v1' or m.get('initialized_from')!='empty_q_table'):
        raise ValueError(f'Expected a V5 {arch} checkpoint')
    if any(m.get(k)!=v for k,v in settings.items()) or (q.alpha,q.gamma)!=(reference.alpha,reference.gamma):
        raise ValueError('V5 and V1 settings/hyperparameters differ')
    if m['episodes_completed']!=m['episodes_requested'] or m['seed_end']-m['seed_start']+1!=m['episodes_completed']:
        raise ValueError(f'Incomplete {arch} training')


def evaluate_architecture(engine,model,reference,trained,architecture,settings,games,seed,out):
    summaries={};pairs={};before=(frozen_snapshot(reference),frozen_snapshot(trained))
    for policy in POLICIES:
        q=trained if policy=='q_new' else reference
        rows=[]
        with (out/f'{architecture}_{policy}.jsonl').open('x',encoding='utf8') as f:
            for i in range(games):
                r=simulate(engine,model,q,seed+i,settings,architecture,policy)
                rows.append(r);f.write(json.dumps(r)+'\n');f.flush()
                if (i+1)%10==0 or i+1==games:print(f'{architecture}/{policy}: {i+1}/{games}',flush=True)
        summaries[policy]=summarize(rows)
        # Retain compact paired records after the detailed log and summary are written.
        pairs[policy]=[{k:r[k] for k in ('seed','outcome','impostor_discussion_reward')} for r in rows]
    if before!=(frozen_snapshot(reference),frozen_snapshot(trained)):
        raise RuntimeError('Evaluation changed Q-tables')
    comparisons={p:{**paired(pairs[p],pairs['q_new']),**paired_reward(pairs[p],pairs['q_new'])}
                 for p in POLICIES if p!='q_new'}
    return {'conditions':summaries,'paired_new_vs_controls':comparisons}


def holm_adjust(p_values):
    ranked=sorted(p_values,key=p_values.get);result={};previous=0.
    for i,k in enumerate(ranked):
        previous=max(previous,min(1.,(len(ranked)-i)*p_values[k]));result[k]=previous
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--games',type=int,default=300);p.add_argument('--seed',type=int,default=70000)
    p.add_argument('--architecture',choices=['both',*ARCHITECTURES],default='both')
    p.add_argument('--training',type=Path,default=ROOT/'results/v5/training')
    p.add_argument('--out',type=Path,default=ROOT/'runs/v5_evaluation')
    p.add_argument('--model',type=Path,default=ROOT/'models/agent.pt')
    p.add_argument('--q-v1',type=Path,default=ROOT/'models/strategy_q.json')
    p.add_argument('--device',choices=['auto','cpu','cuda'],default='auto');a=p.parse_args()
    if a.out.exists():p.error('Evaluation output exists; use a new --out')
    q1=QLearner.load(a.q_v1);h=digest(a.model)
    selected=list(ARCHITECTURES) if a.architecture=='both' else [a.architecture]
    trained={arch:QLearner.load(a.training/arch/'strategy_q.json') for arch in selected}
    try:
        settings=settings_from_v1(q1,h)
        for arch,q in trained.items():check_training(q,arch,settings,q1)
        ranges=[(q.metadata['seed_start'],q.metadata['seed_end']) for q in [q1,*trained.values()]]
        check_seeds(a.seed,a.games,ranges)
        if len(trained)==2 and len({(q.metadata['seed_start'],q.metadata['seed_end'],q.metadata['episodes_completed']) for q in trained.values()})!=1:
            raise ValueError('Both architectures must use matched training seeds and budgets')
    except (ValueError,KeyError) as e:p.error(str(e))
    engine=load_engine();model=LanguageV4(a.model,a.device);a.out.mkdir(parents=True)
    result={'architectures':{},'settings':settings,'v1_training_metadata':q1.metadata,
            'v5_training_metadata':{arch:q.metadata for arch,q in trained.items()},
            'test_seed_start':a.seed,'test_seed_end':a.seed+a.games-1,
            'primary_endpoint':'win rate; newly trained Q vs random strategy within each architecture',
            'note':'Matched initial seeds; one trained Q-table per architecture. Primary win-rate comparisons Holm-adjusted across the architectures evaluated in this run. Other comparisons and reward bootstrap intervals exploratory. Frozen detector, same gameplay and same candidate pool mechanism. Grounded mode changes both roles and is out of distribution for the original detector. V1 reference was trained in the original architecture with a smaller budget. Votes not independent. Timeouts count as non-wins.'}
    for arch,q in trained.items():
        result['architectures'][arch]=evaluate_architecture(engine,model,q1,q,arch,settings,a.games,a.seed,a.out)
    ps={arch:r['paired_new_vs_controls']['random_strategy']['exact_mcnemar_p'] for arch,r in result['architectures'].items()}
    result['primary_win_rate_holm_adjusted_p']=holm_adjust(ps)
    if digest(a.model)!=h:raise RuntimeError('Neural checkpoint changed on disk')
    (a.out/'summary.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    print('Saved:',a.out/'summary.json')
    for arch,r in result['architectures'].items():
        print(arch,{k:round(v['win_rate']*100,2) for k,v in r['conditions'].items()})

if __name__=='__main__':main()
