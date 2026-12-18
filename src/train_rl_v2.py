"""Train only the tabular impostor policy; the supervised neural weights stay frozen."""
import argparse,json,hashlib
from pathlib import Path
from agents.q_learning import QLearner
from rl_game_v2 import ROOT,load_engine,LocalModel,simulate
from agents.reward_v2 import WEIGHTS

def digest(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest() if hasattr(hashlib,'file_digest') else hashlib.sha256(f.read()).hexdigest()

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--episodes',type=int,default=200);p.add_argument('--seed',type=int,default=10000);p.add_argument('--model',type=Path,default=ROOT/'models/agent.pt');p.add_argument('--out',type=Path,default=ROOT/'runs/v2/strategy_q.json');p.add_argument('--log',type=Path,default=ROOT/'runs/v2/training.jsonl');p.add_argument('--device',choices=['auto','cpu','cuda'],default='auto');p.add_argument('--players',type=int,choices=range(4,8),default=5);p.add_argument('--candidates',type=int,default=4);p.add_argument('--max-steps',type=int,default=1500);p.add_argument('--alpha',type=float,default=.2);p.add_argument('--gamma',type=float,default=.9);p.add_argument('--overwrite',action='store_true');a=p.parse_args()
    if min(a.episodes,a.candidates,a.max_steps)<1 or a.seed<0:p.error('Positive counts and nonnegative seed required')
    if a.out.resolve()==a.log.resolve() or a.out.resolve()==a.model.resolve() or a.log.resolve()==a.model.resolve():p.error('Output, log and neural model must be different files')
    if a.out.resolve()==(ROOT/'models/strategy_q.json').resolve() or a.log.resolve()==(ROOT/'results/v1/training.jsonl').resolve():p.error('V1 outputs are protected; use V2 filenames')
    if not a.overwrite and (a.out.exists() or a.log.exists()):p.error('Output exists; choose new --out/--log or explicitly use --overwrite')
    engine=load_engine();model=LocalModel(a.model,a.device);q=QLearner(a.alpha,a.gamma);wins=0;turns=0
    a.log.parent.mkdir(parents=True,exist_ok=True)
    metadata={'reward_version':'v2','reward_weights':WEIGHTS,'seed_start':a.seed,'seed_end':a.seed+a.episodes-1,'players':a.players,'candidates':a.candidates,'max_steps':a.max_steps,'model_sha256':digest(a.model)}
    with a.log.open('w',encoding='utf8') as f:
        for ep in range(a.episodes):
            eps=max(.1,1-.9*ep/max(1,a.episodes-1));r=simulate(engine,model,q,'train',a.seed+ep,a.players,a.candidates,a.max_steps,eps)
            r.update(episode=ep+1,epsilon=eps);wins+=r['outcome']=='Imposters';turns+=len(r['strategy_turns']);f.write(json.dumps(r)+'\n');f.flush()
            if ep==0 or (ep+1)%10==0 or ep+1==a.episodes:
                print(f'Episode {ep+1}/{a.episodes} | wins {wins}/{ep+1} | epsilon {eps:.2f} | updates {q.updates}',flush=True)
            q.save(a.out,**{**metadata,'seed_end':a.seed+ep,'episodes_completed':ep+1})
    print(f'Saved {a.out}; {turns} speaking decisions, {len(q.q)} states. Training results are not held-out evaluation.')
if __name__=='__main__':main()
