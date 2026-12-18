"""Shared, locally trained neural model; separate memory for every player."""
import random, re, math
from .memory import Memory, COLORS

class LocalModel:
    def __init__(self,path,device='auto',max_new=64):
        import torch
        from model import load_checkpoint, device_for
        self.device=device_for(device)
        if self.device.type=='cpu':torch.set_num_threads(min(4,torch.get_num_threads()))
        obj,self.vocab,self.speaker,self.detector=load_checkpoint(path,self.device)
        self.cfg=obj['config'];self.max_new=min(max_new,self.cfg['reply'])
        self.speaker.encoder.flatten_parameters();self.speaker.decoder.flatten_parameters()
    def speak(self,m):
        from model import context
        ctx=context(self.vocab,m.pid(m.name),m.role,min(m.own_turns,2),m.report,m.history,self.cfg['context'])
        banned=[self.vocab.index[f'p{i}'] for i in range(len(m.roster)+1,16) if f'p{i}' in self.vocab.index]
        ids=self.speaker.generate(ctx,self.max_new,.8,30,False,forbidden_ids=banned)
        return m.denormalize(self.vocab.decode(ids))
    def scores(self,m,candidates):
        import torch
        from model import detector_input,PAD
        with torch.no_grad():
            seq=[detector_input(self.vocab,m.pid(c),m.history,self.cfg['context']) for c in candidates]
            n=max(map(len,seq));x=torch.tensor([s+[PAD]*(n-len(s)) for s in seq],device=self.device)
            result=self.detector(x).sigmoid().cpu().tolist()
        return dict(zip(candidates,result))

class Agent:
    def __init__(self,rng,model=None,mode='neural'):
        self.rng=rng;self.model=model;self.mode=mode;self.memory=Memory()
    def observe(self,text):self.memory.observe(text)
    def gameplay(self,legal,decoded):
        # Same non-learning movement policy for both experimental conditions.
        options=list(zip(legal,decoded))
        for prefix in ('report body','do Task','kill'):
            good=[code for code,text in options if text.strip().startswith(prefix)]
            if good:return self.rng.choice(good)
        moves=[code for code,text in options if text.strip().startswith('go ')]
        return self.rng.choice(moves or legal)
    def suspicion(self,legal):
        m=self.memory
        candidates=[c for c in m.living if c!=m.name and (' '+c) in legal]
        if not candidates:candidates=[c for c in COLORS if ' '+c in legal]
        if not candidates:return {},[0.0]*7
        # No ground truth: direct private eyewitness evidence or learned text scores.
        if self.mode=='random' or self.model is None or not m.history:
            scores={c:1.0 for c in candidates}
        else:scores=self.model.scores(m,candidates)
        if self.mode!='random':
            for c in candidates:
                if c in m.witnessed:scores[c]=10.0
        z=sum(scores.values()) or 1.0
        return scores,[scores.get(c,0.0)/z for c in COLORS]
    def decide(self,legal,decoded,ask_probs):
        m=self.memory
        if not legal:
            # Silent baseline deliberately sends no meaningful speech. No scripted alibi.
            text=self.model.speak(m) if self.model is not None and self.mode=='neural' else ''
            text=' '.join(text.replace('"','').split())
            if text:m.said(text)
            return ' '+text+'\n',None,text
        if ask_probs or any(x.strip() in COLORS for x in legal):
            scores,probs=self.suspicion(legal)
            if not scores:action=self.rng.choice(legal)
            else:
                best=max(scores.values()); choices=[c for c,v in scores.items() if v==best]
                action=' '+self.rng.choice(choices)
            if action not in legal:action=self.rng.choice(legal)
            return action,probs,None
        if set(legal)=={' yes',' no'}:return ' yes',None,None
        return self.gameplay(legal,decoded),None,None
