"""Learning is at the level of speaking turns, not individual tokens."""
from .policy import Agent
from .actions import candidate_actions
from .state import encode_state
from .reward import discussion_reward, terminal_reward

class StrategyAgent(Agent):
    def __init__(self,rng,strategy_rng,model,learner,condition,epsilon,candidates,n_players):
        super().__init__(rng,model,'neural');self.strategy_rng=strategy_rng;self.learner=learner
        self.condition=condition;self.epsilon=epsilon;self.candidates=candidates;self.n_players=n_players
        self.pending=None;self.reward=0.;self.log=[];self.total_reward=0.
    def receive(self,raw):
        if self.pending is not None:self.reward+=discussion_reward(raw,self.n_players)
    def close(self,next_state=None,next_actions=()):
        if self.pending is None:return
        state,action=self.pending;self.log[-1]['reward']=self.reward;self.total_reward+=self.reward
        if self.condition=='train':self.learner.update(state,action,self.reward,next_state,next_actions)
        self.pending=None;self.reward=0.
    def finish(self,outcome):
        if self.pending is not None:self.reward+=terminal_reward(outcome)
        self.close()
    def decide(self,legal,decoded,ask_probs):
        if legal:return super().decide(legal,decoded,ask_probs)
        m=self.memory;pool=candidate_actions(self.model,m,self.candidates);state=encode_state(m)
        self.close(state,tuple(pool))
        if self.condition=='first':action='unfiltered' if 'unfiltered' in pool else 'silent'
        elif self.condition=='random_strategy':action=self.strategy_rng.choice(list(pool))
        elif self.condition=='silent':action='silent'
        else:action=self.learner.choose(state,tuple(pool),self.strategy_rng,self.epsilon if self.condition=='train' else 0.)
        text=pool[action]
        if text:m.said(text)
        else:m.own_turns+=1
        self.pending=(state,action)
        self.log.append({'state':list(state),'available':list(pool),'strategy':action,'text':text})
        return ' '+text+'\n',None,text
