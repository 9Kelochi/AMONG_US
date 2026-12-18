"""Factorial diagnostic: role-conditioning x observation-grounded speech.
Frozen V1 Q-table, neural weights, crewmate voting and greedy gameplay.
"""
import argparse, json, random
from pathlib import Path
from collections import Counter
from agents.language_v4 import EvidenceMemory, LanguageV4, problems
from agents.audit_v3 import AuditedCrew, AuditedImpostor
from agents.q_learning import QLearner
from diagnose_v3 import audit_summary
from rl_game_v2 import ROOT,load_engine,play
from evaluate import paired
from evaluate_v2 import paired_reward
from train_rl import digest

CONDITIONS={'original':(False,False),'role_mask':(True,False),
            'grounded':(False,True),'grounded_role_mask':(True,True)}

def simulate(engine, model, q, seed, settings, label):
    import torch
    random.seed(seed); torch.manual_seed(seed)
    model.mask_role,model.grounded=CONDITIONS[label]
    n=settings['players']
    env=engine(num_players=n,num_imposters=1,num_observers=0,discussion_turns=8)
    agents=[AuditedImpostor(random.Random(seed*100),random.Random(seed*100+99),model,q,'q',0.,settings['candidates'],n,cautious=False)]
    agents.extend(AuditedCrew(random.Random(seed*100+i),model) for i in range(1,n))
    for a in agents: a.memory=EvidenceMemory()
    row=play(env,agents,seed,settings['max_steps'],True,torch.manual_seed)
    row['condition']=label;row['actual_impostor']=agents[0].memory.name
    if any(not a.memory.name or a.memory.role!=('impostor' if i==0 else 'crewmate') for i,a in enumerate(agents)):
        raise RuntimeError('Agent identity or role parsing mismatch')
    row['audit']=[{'slot':i,'name':a.memory.name,'role':a.memory.role,**a.audit,
                   'speech_candidates':a.memory.speech_audit} for i,a in enumerate(agents)]
    by_name={a.memory.name:a.memory for a in agents}
    for turn in row['transcript']:
        m=by_name[turn['speaker']];turn['problems']=problems(turn['text'],m);turn['role']=m.role
    return row


def summarize(rows):
    result=audit_summary(rows)
    for role in ('impostor','crewmate'):
        spoken=[t for r in rows for t in r['transcript'] if t['role']==role and t['text']]
        issues=Counter(k for t in spoken for k,v in t['problems'].items() if v)
        candidates=[c for r in rows for a in r['audit'] if a['role']==role for c in a['speech_candidates']]
        result[role+'_speech']={'nonempty_utterances':len(spoken), 'problem_counts':dict(issues),
            'problem_rates':{k:v/len(spoken) for k,v in issues.items()} if spoken else {},
            'generated_candidates':len(candidates),'realization_intents':dict(Counter(c['intent'] for c in candidates)),
            'generation_role_counts':dict(Counter(c['input_role'] for c in candidates))}
    # No claim of independent votes. Unique highest raw detector suspect, among nonwitnesses.
    votes=[(v,r['actual_impostor']) for r in rows for a in r['audit'] if a['slot']!=0
           for v in a['votes'] if r['actual_impostor'] not in v['witnessed']]
    hits=sum(v['detector_top']==[imp] for v,imp in votes)
    result['nonwitness_unique_detector_top_correct']=hits
    result['nonwitness_detector_votes']=len(votes)
    result['nonwitness_unique_detector_accuracy']=hits/len(votes) if votes else None
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--games',type=int,default=100);p.add_argument('--seed',type=int,default=50000)
    p.add_argument('--out',type=Path,default=ROOT/'runs/v4_evaluation')
    p.add_argument('--model',type=Path,default=ROOT/'models/agent.pt');p.add_argument('--q',type=Path,default=ROOT/'models/strategy_q.json')
    p.add_argument('--device',choices=['auto','cpu','cuda'],default='auto');a=p.parse_args()
    if a.games<1 or a.seed<0:p.error('Positive games and nonnegative seed required')
    if a.out.exists():p.error('Output directory exists. Choose a new --out.')
    q=QLearner.load(a.q);m=q.metadata
    if m.get('reward_version','v1')!='v1':p.error('Use the original V1 Q-table')
    if digest(a.model)!=m['model_sha256']:p.error('Checkpoint differs from V1 training')
    end=a.seed+a.games-1
    for lo,hi in [(m['seed_start'],m['seed_end']),(20000,20099),(30000,30099),(40000,40099)]:
        if a.seed<=hi and end>=lo:p.error('Choose unused evaluation seeds')
    engine=load_engine();model=LanguageV4(a.model,a.device);a.out.mkdir(parents=True)
    rows={};before={s:dict(v) for s,v in q.q.items()};updates=q.updates
    for label in CONDITIONS:
        group=[]
        with (a.out/f'{label}.jsonl').open('w',encoding='utf8') as f:
            for i in range(a.games):
                r=simulate(engine,model,q,a.seed+i,m,label);group.append(r);f.write(json.dumps(r)+'\n');f.flush()
                if (i+1)%5==0 or i+1==a.games:print(f'{label}: {i+1}/{a.games}',flush=True)
        rows[label]=group
    if q.updates!=updates or before!=q.q:raise RuntimeError('Q-table changed during evaluation')
    comparisons=[('original','role_mask'),('grounded','grounded_role_mask'),('original','grounded'),('role_mask','grounded_role_mask')]
    summary={'conditions':{k:summarize(v) for k,v in rows.items()},
        'paired_comparisons':{f'{b}_vs_{a}':{**paired(rows[a],rows[b]),**paired_reward(rows[a],rows[b])} for a,b in comparisons},
        'test_seed_start':a.seed,'test_seed_end':end,'v1_training_metadata':m,
        'condition_settings':{k:{'mask_impostor_language_role':v[0],'ground_both_roles':v[1]} for k,v in CONDITIONS.items()},
        'note':'Exploratory factorial evaluation; unadjusted paired tests. Frozen original detector, frozen V1 Q-table, greedy gameplay. Grounded speech is hybrid neural intent and evidence templates, not a newly trained model. No claims of independent votes or calibrated probabilities.'}
    (a.out/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf8');print(json.dumps(summary,indent=2));print('Saved:',a.out)

if __name__=='__main__':main()
