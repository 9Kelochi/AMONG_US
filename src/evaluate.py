"""Matched-seed evaluation with fixed crewmates and fixed speech model."""
import argparse,json,math,statistics
from pathlib import Path
from collections import Counter
from agents.q_learning import QLearner
from rl_game import ROOT,load_engine,LocalModel,simulate
from train_rl import digest

def wilson(k,n):
    z=1.95996398454;p=k/n;d=1+z*z/n;c=(p+z*z/(2*n))/d;h=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return [max(0,c-h),min(1,c+h)]

def summarize(rows):
    n=len(rows);wins=sum(r['outcome']=='Imposters' for r in rows)
    return {'games':n,'wins':wins,'win_rate':wins/n,'win_rate_95pct_wilson':wilson(wins,n),'outcomes':dict(Counter(r['outcome'] for r in rows)),
            'mean_discussion_reward':statistics.mean(r['impostor_discussion_reward'] for r in rows),'speech_decisions':sum(len(r['strategy_turns']) for r in rows),
            'strategy_counts':dict(Counter(t['strategy'] for r in rows for t in r['strategy_turns']))}

def paired(a,b):
    aa={r['seed']:r['outcome']=='Imposters' for r in a};bb={r['seed']:r['outcome']=='Imposters' for r in b}
    gained=sum(bb[s] and not aa[s] for s in aa);lost=sum(aa[s] and not bb[s] for s in aa);n=gained+lost
    # exact two-sided McNemar/binomial p-value for discordant seed pairs
    p=min(1.,2*sum(math.comb(n,i)/2**n for i in range(min(gained,lost)+1))) if n else 1.
    return {'q_wins_only':gained,'control_wins_only':lost,'paired_win_rate_difference':(gained-lost)/len(aa),'exact_mcnemar_p':p}

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--games',type=int,default=100);p.add_argument('--seed',type=int,default=20000);p.add_argument('--model',type=Path,default=ROOT/'models/agent.pt');p.add_argument('--q',type=Path,default=ROOT/'models/strategy_q.json');p.add_argument('--out',type=Path,default=ROOT/'runs/v1_evaluation');p.add_argument('--device',choices=['auto','cpu','cuda'],default='auto');a=p.parse_args()
    if a.games<1 or a.seed<0:p.error('Invalid counts or seed')
    q=QLearner.load(a.q);m=q.metadata
    if a.seed<=m['seed_end'] and a.seed+a.games-1>=m['seed_start']:p.error('Evaluation seeds overlap training seeds')
    if digest(a.model)!=m['model_sha256']:p.error('Use the same neural checkpoint as training')
    if a.out.exists():p.error('Output directory exists. Choose a new --out directory.')
    engine=load_engine();model=LocalModel(a.model,a.device);a.out.mkdir(parents=True);all_rows={}
    for condition in ('first','silent','random_strategy','q'):
        rows=[]
        with (a.out/f'{condition}.jsonl').open('w',encoding='utf8') as f:
            for i in range(a.games):
                r=simulate(engine,model,q,condition,a.seed+i,m['players'],m['candidates'],m['max_steps']);rows.append(r);f.write(json.dumps(r)+'\n');f.flush()
                if (i+1)%10==0 or i+1==a.games:print(f'{condition}: {i+1}/{a.games}',flush=True)
        all_rows[condition]=rows
    result={'conditions':{k:summarize(v) for k,v in all_rows.items()},'paired_comparisons':{k:paired(v,all_rows['q']) for k,v in all_rows.items() if k!='q'},'training_metadata':m,'test_seed_start':a.seed,'test_seed_end':a.seed+a.games-1,'note':'Timeouts counted as non-wins in rates; paired tests are exploratory, unadjusted for multiple comparisons.'}
    (a.out/'summary.json').write_text(json.dumps(result,indent=2),encoding='utf8');print(json.dumps(result,indent=2));print('Saved:',a.out)
if __name__=='__main__':main()
