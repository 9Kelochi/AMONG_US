"""Adapter to the existing, unmodified upstream StringAmogus engine."""
import random,sys
from pathlib import Path
from agents.policy import Agent, LocalModel
from agents.strategy import StrategyAgent
ROOT=Path(__file__).resolve().parent.parent

def load_engine():
    for folder in (ROOT/'opensource',ROOT/'SocialDeductionLLM/src',ROOT/'src',ROOT):
        if (folder/'string_env.py').is_file():
            sys.path.insert(0,str(folder));break
    else:raise SystemExit('Missing original string_env.py; keep it in opensource/.')
    from string_env import StringAmogus
    return StringAmogus

def play(env,agents,seed,max_steps,quiet=True,seed_speech=None):
    counts=[0]*len(agents);transcript=[];raw=0.;impostor=agents[0]
    for t in range(max_steps):
        env.step()
        for i,a in enumerate(agents):a.observe(env.observations[i])
        delta=float(env.discussion_rewards[0]);raw+=delta;impostor.receive(delta)
        if env.done:break
        for i,a in enumerate(agents):
            if not env.actives[i]:env.actions[i]='';continue
            legal=list(env.valid_actions[i]);decoded=list(env.true_valid_actions[i]);ask=env.ask_probs[i]
            if not legal:
                if seed_speech:seed_speech(seed*100000+i*1000+counts[i])
                counts[i]+=1
            action,probs,speech=a.decide(legal,decoded,ask)
            if legal and action not in legal:raise RuntimeError('Illegal action')
            env.actions[i]=action
            if ask:
                if probs is None or len(probs)!=7 or abs(sum(probs)-1)>1e-5:raise RuntimeError('Invalid survey probabilities')
                env.action_probs[i]=probs
            if speech is not None:
                transcript.append({'speaker':a.memory.name,'text':speech})
                if not quiet:print(f'[{t:03}] {a.memory.name}: {speech or "[silent]"}',flush=True)
    outcome={0:'Imposters',1:'Crewmates (ejection)',2:'Crewmates (tasks)',3:'Timeout'}.get(env.win_type,'Unknown') if env.done else 'Timeout'
    impostor.finish(outcome)
    return {'seed':seed,'condition':impostor.condition,'outcome':outcome,'steps':t+1,'utterances':sum(bool(x['text']) for x in transcript),'impostor_discussion_reward':raw,'strategy_return':impostor.total_reward,'strategy_turns':impostor.log,'transcript':transcript}

def simulate(engine,model,learner,condition,seed,players,candidates,max_steps,epsilon=0.,quiet=True):
    import torch
    random.seed(seed);torch.manual_seed(seed)
    env=engine(num_players=players,num_imposters=1,num_observers=0,discussion_turns=8)
    agents=[StrategyAgent(random.Random(seed*100),random.Random(seed*100+99),model,learner,condition,epsilon,candidates,players)]
    agents.extend(Agent(random.Random(seed*100+i),model,'neural') for i in range(1,players))
    return play(env,agents,seed,max_steps,quiet,torch.manual_seed)
