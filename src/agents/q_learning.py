"""Tabular Q-learning over actual available speech strategies."""
import json, math
from pathlib import Path
from .actions import ACTIONS

class QLearner:
    def __init__(self, alpha=.2, gamma=.9):
        if not 0<alpha<=1 or not 0<=gamma<=1:raise ValueError('Invalid alpha/gamma')
        self.alpha=alpha;self.gamma=gamma;self.q={};self.updates=0
    def values(self,state):
        return self.q.get(tuple(state),{})
    def choose(self,state,available,rng,epsilon=0):
        if not available:raise ValueError('No available actions')
        if rng.random()<epsilon:return rng.choice(list(available))
        values=self.values(state);best=max(values.get(a,0.) for a in available)
        return rng.choice([a for a in available if values.get(a,0.)==best])
    def update(self,state,action,reward,next_state=None,next_actions=()):
        if action not in ACTIONS or not math.isfinite(reward):raise ValueError('Invalid update')
        row=self.q.setdefault(tuple(state),{});old=row.get(action,0.)
        future=max((self.values(next_state).get(a,0.) for a in next_actions),default=0.) if next_state is not None else 0.
        row[action]=old+self.alpha*(reward+self.gamma*future-old);self.updates+=1
    def save(self,path,**metadata):
        path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
        data={'version':1,'alpha':self.alpha,'gamma':self.gamma,'updates':self.updates,'metadata':metadata,
              'q':[{'state':list(s),'values':v} for s,v in sorted(self.q.items())]}
        tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(data,indent=2),encoding='utf8');tmp.replace(path)
    @classmethod
    def load(cls,path):
        data=json.loads(Path(path).read_text(encoding='utf8'))
        if data['version']!=1:raise ValueError('Unsupported checkpoint')
        obj=cls(data['alpha'],data['gamma']);obj.updates=data['updates']
        obj.q={tuple(r['state']):r['values'] for r in data['q']};obj.metadata=data.get('metadata',{})
        return obj
