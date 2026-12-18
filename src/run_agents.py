"""Drive the unchanged upstream StringAmogus environment using local agents."""
import argparse, csv, json, random, sys
from pathlib import Path
from agents.policy import Agent, LocalModel
ROOT=Path(__file__).resolve().parent.parent

def run_game(env,agents,max_steps=1500,verbose=True):
    utterances=0; survey_rewards=[0.0]*len(agents);seen=[]
    for t in range(max_steps):
        env.step()
        for i,a in enumerate(agents):
            a.observe(env.observations[i]);survey_rewards[i]+=float(env.discussion_rewards[i])
        if env.done:break
        for i,a in enumerate(agents):
            if not env.actives[i]:env.actions[i]='';continue
            legal=list(env.valid_actions[i]);decoded=list(env.true_valid_actions[i]);ask=env.ask_probs[i]
            action,probs,speech=a.decide(legal,decoded,ask)
            if legal and action not in legal:raise RuntimeError('Agent produced an illegal action')
            env.actions[i]=action
            if ask:
                if probs is None or len(probs)!=7:raise RuntimeError('Invalid survey probability vector')
                env.action_probs[i]=probs
            if speech is not None:
                utterances+=bool(speech.strip());seen.append({'speaker':a.memory.name,'text':speech})
                if verbose:print(f'[{t:03}] {a.memory.name} ({a.memory.role}): {speech or "[silent]"}',flush=True)
    # Ground truth is accessed only for evaluation, after decisions.
    return {'outcome':{0:'Imposters',1:'Crewmates (ejection)',2:'Crewmates (tasks)',3:'Timeout'}.get(env.win_type,'Unknown') if env.done else 'Timeout','steps':t+1,'utterances':utterances,'impostor_discussion_reward':survey_rewards[0],'transcript':seen}

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--games',type=int,default=1);p.add_argument('--seed',type=int,default=42);p.add_argument('--model',type=Path,default=ROOT/'models/agent.pt');p.add_argument('--mode',choices=['neural','silent','random'],default='neural');p.add_argument('--impostor-mode',choices=['neural','silent','random'],help='Override only the impostor controller for matched comparisons');p.add_argument('--device',choices=['auto','cpu','cuda'],default='auto');p.add_argument('--players',type=int,default=5,choices=range(4,8));p.add_argument('--max-steps',type=int,default=1500);p.add_argument('--quiet',action='store_true');p.add_argument('--out',type=Path,default=ROOT/'runs/agent_results.jsonl');a=p.parse_args()
    if a.games<1 or a.max_steps<1:p.error('counts must be positive')
    # Support the documented folder, a normal clone, or a root-level copy.
    for folder in (ROOT/'opensource', ROOT/'SocialDeductionLLM/src', ROOT/'src', ROOT):
        if (folder/'string_env.py').is_file():sys.path.insert(0,str(folder));break
    else:raise SystemExit('Missing upstream string_env.py. Put the original file in opensource/string_env.py; keep its LICENSE.')
    from string_env import StringAmogus
    if a.mode in ('neural','silent') or a.impostor_mode in ('neural','silent'):
        import torch
        torch.manual_seed(a.seed);model=LocalModel(a.model,a.device)
    else:model=None
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with a.out.open('w',encoding='utf8') as f:
        for game in range(a.games):
            seed=a.seed+game;random.seed(seed)
            env=StringAmogus(num_players=a.players,num_imposters=1,num_observers=0,discussion_turns=8)
            # Upstream assigns slot 0 to the single impostor; only the experiment
            # harness uses this to allocate conditions, never the crewmate policy.
            agents=[Agent(random.Random(seed*100+i),model,(a.impostor_mode or a.mode) if i==0 else a.mode) for i in range(a.players)]
            r=run_game(env,agents,a.max_steps,not a.quiet);r.update(game=game+1,seed=seed,mode=a.mode,impostor_mode=a.impostor_mode or a.mode)
            f.write(json.dumps(r)+'\n');f.flush();print({k:v for k,v in r.items() if k!='transcript'},flush=True)
    print('Saved:',a.out)
if __name__=='__main__':main()
