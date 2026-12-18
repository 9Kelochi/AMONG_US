"""Record an unchanged V5 simulation and open a self-contained HTML replay.
Spectator-only instrumentation; no training, model changes, or engine changes.
"""
import argparse
import json
from pathlib import Path
import webbrowser
from agents.memory import COLORS
from agents.language_v4 import LanguageV4
from agents.q_learning import QLearner
from rl_game_v5 import ROOT, ARCHITECTURES, POLICIES, load_engine, simulate, frozen_snapshot, settings_from_v1
from evaluate_v5 import check_training
from train_rl import digest

PHASE = {0:'Introduction',1:'Round setup',2:'Gameplay',3:'Body reported',4:'Discussion',5:'Discussion',6:'Voting setup',7:'Voting',8:'Suspicion survey'}


def player_name(env, i):
    return env.player_names[env.player_state[i].name].removeprefix('Player ')


def snapshot(env):
    result=[]
    for i,p in enumerate(env.player_state[:env.num_players]):
        tasks=list(p.task_list)
        result.append({'name':player_name(env,i),'role':'Impostor' if p.ptype==0 else 'Crewmate',
                       'alive':bool(p.alive),'body':bool(p.killed_recently),
                       'x':int(p.x_loc),'y':int(p.y_loc),'from_x':int(p.old_x_loc),'from_y':int(p.old_y_loc),
                       'activity':str(p.subphase),'timer':int(p.timer),
                       'tasks_done':sum(bool(t.done) for t in tasks),'tasks_total':len(tasks)})
    return result


class Recorder:
    """Wrap only env.step on one instance; read spectator state, never feed it to agents."""
    def __init__(self, engine):
        self.engine=engine; self.frames=[]; self.env=None

    def factory(self,*args,**kwargs):
        if self.env is not None: raise RuntimeError('One game per recorder')
        env=self.engine(*args,**kwargs);self.env=env;original_step=env.step
        def record_step():
            before=snapshot(env);phase=int(env.state);actions=[];surveys=[];speeches=[]
            for i,p in enumerate(before):
                if not p['alive'] or not env.actives[i]:continue
                legal=list(env.valid_actions[i]);act=env.actions[i]
                if phase==5 and not legal:
                    speeches.append({'name':p['name'],'text':act.strip(),'role':p['role']})
                elif act:
                    decoded=env.true_valid_actions[i][legal.index(act)].strip() if act in legal and len(env.true_valid_actions[i])==len(legal) else act.strip()
                    if phase==2:actions.append({'name':p['name'],'text':decoded})
                if env.ask_probs[i] and env.action_probs[i] is not None:
                    probs=list(env.action_probs[i])
                    if len(probs)==7:
                        surveys.append({'name':p['name'],'role':p['role'],'scores':{n:float(v) for n,v in zip(COLORS,probs) if any(q['name']==n for q in before)}})
            original_step()
            after=snapshot(env);events=[];seen=set();witness=[]
            for i,obs in enumerate(env.observations[:env.num_players]):
                for line in obs.splitlines():
                    if 'World (to all): ' in line:
                        msg=line.split('World (to all): ',1)[1]
                        if msg not in seen:seen.add(msg);events.append(msg)
                    elif 'World (to you): You notice ' in line and ' killing ' in line:
                        witness.append({'name':after[i]['name'],'text':line.split('World (to you): ',1)[1]})
            votes=[]
            if phase==7:
                for i,target in sorted(env.votes.items()):
                    votes.append({'name':before[i]['name'],'target':'Skip' if target==-1 else before[target]['name']})
            deaths=[{'name':p['name'],'kind':'ejected' if phase==7 else 'killed'} for p,q in zip(after,before) if q['alive'] and not p['alive']]
            self.frames.append({'step':len(self.frames)+1,'tick':int(env.world_time),'phase':int(env.state),'phase_name':PHASE.get(int(env.state),'Unknown'),
                'previous_phase':phase,'players':after,'actions':actions,'speeches':speeches,'surveys':surveys,'survey_kind':'Final vote scores' if phase==7 else 'Discussion survey',
                'votes':votes,'events':events,'witnesses':witness,'deaths':deaths,'reward_delta':float(env.discussion_rewards[0])})
        env.step=record_step
        return env

    def payload(self,row,q,architecture,policy):
        # Match the consumed speech events to the policy's existing strategy log.
        # If a timeout occurs, the last requested utterance may not have been consumed.
        turns=iter(row['strategy_turns']);transcript=iter(row['transcript'])
        for f in self.frames:
            for speech in f['speeches']:
                expected=next(transcript,None)
                if expected is None or expected['speaker']!=speech['name'] or expected['text']!=speech['text']:
                    raise RuntimeError('Replay transcript differs from simulator transcript')
                if speech['role']=='Impostor':
                    turn=next(turns,None)
                    if turn is None or turn['text']!=speech['text']:raise RuntimeError('Replay strategy differs from simulator strategy')
                    values=q.values(tuple(turn['state']))
                    speech.update(strategy=turn['strategy'],state=turn['state'],available=turn['available'],
                                  choices=[{'label':a,'text':turn['available_texts'][a],'q':float(values.get(a,0.))} for a in turn['available']],
                                  distinct=turn['distinct_nonempty_responses'],strategy_reward=turn.get('reward'))
        remaining=list(transcript)
        if remaining and row['outcome']!='Timeout':raise RuntimeError('Replay omitted committed speech')
        return {'schema':1,'engine':'SocialDeductionLLM / StringAmogus','architecture':architecture,'policy':policy,
                'seed':row['seed'],'width':int(self.env.width),'height':int(self.env.height),'frames':self.frames,
                'outcome':row['outcome'],'steps':row['steps'],'discussion_reward':row['impostor_discussion_reward'],
                'strategy_return':row['strategy_return'],'q_updates':q.updates,'q_states':len(q.q),
                'uncommitted_speech':len(remaining),'spectator_only':True}


def render(payload,template):
    encoded=json.dumps(payload,ensure_ascii=True,separators=(',',':'),allow_nan=False).replace('<','\\u003c').replace('>','\\u003e').replace('&','\\u0026')
    if template.count('/*__REPLAY_DATA__*/')!=1:raise ValueError('Missing or duplicated replay data marker')
    return template.replace('/*__REPLAY_DATA__*/',encoded)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--architecture',choices=ARCHITECTURES,default='grounded')
    p.add_argument('--policy',choices=POLICIES,default='q_new')
    p.add_argument('--seed',type=int,default=71000)
    p.add_argument('--device',choices=['auto','cpu','cuda'],default='auto')
    p.add_argument('--model',type=Path,default=ROOT/'models/agent.pt')
    p.add_argument('--q-v1',type=Path,default=ROOT/'models/strategy_q.json')
    p.add_argument('--training',type=Path,default=ROOT/'results/v5/training')
    p.add_argument('--out',type=Path,help='HTML replay output; defaults to runs/demo_replays/<architecture>_<policy>_<seed>.html')
    p.add_argument('--no-open',action='store_true',help='Save replay without opening the browser')
    a=p.parse_args()
    if a.seed<0:p.error('Seed must be nonnegative')
    out=a.out or ROOT/'runs/demo_replays'/f'{a.architecture}_{a.policy}_{a.seed}.html'
    if out.suffix.lower()!='.html':p.error('Output must be an .html file')
    if out.exists():p.error('Replay exists; open it directly or choose a new --out')
    reference=QLearner.load(a.q_v1);h=digest(a.model)
    settings=settings_from_v1(reference,h)
    q=QLearner.load(a.training/a.architecture/'strategy_q.json') if a.policy=='q_new' else reference
    if a.policy=='q_new':check_training(q,a.architecture,settings,reference)
    before=frozen_snapshot(q)
    model=LanguageV4(a.model,a.device);rec=Recorder(load_engine())
    print(f'Simulating {a.architecture} / {a.policy}, seed {a.seed} on {model.device}...',flush=True)
    row=simulate(rec.factory,model,q,a.seed,settings,a.architecture,a.policy)
    if before!=frozen_snapshot(q) or h!=digest(a.model):raise RuntimeError('Demo changed the checkpoint')
    payload=rec.payload(row,q,a.architecture,a.policy)
    html=render(payload,(ROOT/'src/demo_viewer.html').read_text(encoding='utf8'))
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('x',encoding='utf8') as f:f.write(html)
    print(f"Outcome: {row['outcome']} | {row['steps']} engine steps | {row['utterances']} nonempty statements")
    print('Saved:',out.resolve())
    if not a.no_open:
        if not webbrowser.open(out.resolve().as_uri()):print('Open the saved HTML file manually in your browser.')

if __name__=='__main__':main()
