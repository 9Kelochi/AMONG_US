"""Our own randomly initialized word-level GRU speaker and independent detector."""
import re, json, random
from collections import Counter
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F

SPECIAL=['<pad>','<unk>','<bos>','<eos>','<self>','<crew>','<impostor>','<round>','<report>','<history>','<turn>','<unknown>']
PAD,UNK,BOS,EOS=range(4)
PLAYERS=[f'p{i}' for i in range(1,16)]
TOKEN=re.compile(r"<[^\s<>]+>|[a-z]+(?:'[a-z]+)?\d*|\d+|[^\w\s]",re.I)
def tokens(text): return TOKEN.findall(text.lower())
class Vocabulary:
    def __init__(self,words): self.words=words; self.index={w:i for i,w in enumerate(words)}
    @classmethod
    def build(cls, meetings, size):
        counts=Counter()
        for m in meetings:
            if m['split']!='train': continue
            for t in m['turns']: counts.update(tokens(t['text']))
            if m.get('report'): counts.update(tokens(m['report']['room']))
        base=SPECIAL+PLAYERS+[str(i) for i in range(10)]
        return cls(base+[w for w,_ in counts.most_common() if w not in base][:max(0,size-len(base))])
    def encode(self,seq): return [self.index.get(w,UNK) for w in seq]
    def decode(self,ids):
        words=[self.words[i] for i in ids if i not in (PAD,BOS,EOS)]
        s=' '.join(words); s=re.sub(r'\s+([,.!?;:%)])',r'\1',s); s=re.sub(r'\(\s+', '(',s)
        return re.sub(r'\bp(\d+)\b',lambda m:'P'+m[1],s)

def context(vocab,pid,role,round_no,report,history,limit):
    header=['<self>',f'p{pid}','<impostor>' if role=='impostor' else '<crew>','<round>',str(round_no),'<report>']
    if report: header+= [f"p{report['reporter']}"]+tokens(report['room'])
    else: header+=['<unknown>']
    header+=['<history>']
    tail=[]
    for t in history: tail+=['<turn>',f"p{t['speaker']}"]+tokens(t['text'])
    return vocab.encode(header+tail[-max(0,limit-len(header)):])[:limit]

def detector_input(vocab,pid,history,limit):
    # No true roles, private thoughts, future votes or outcomes are included.
    seq=[]
    for t in history:
        if t['speaker']==pid: seq+=tokens(t['text'])
    return vocab.encode(seq[-limit:] or ['<unknown>'])

class Speaker(nn.Module):
    def __init__(self,n_vocab,embedding=128,hidden=192):
        super().__init__(); self.embedding=nn.Embedding(n_vocab,embedding,padding_idx=PAD)
        self.encoder=nn.GRU(embedding,hidden,batch_first=True)
        self.decoder=nn.GRU(embedding,hidden,batch_first=True)
        self.role_projection=nn.Linear(embedding,hidden,bias=False)
        self.output=nn.Linear(hidden,n_vocab)
        self.n_vocab=n_vocab
    def encode(self,x):
        h,_=self.encoder(self.embedding(x)); lengths=x.ne(PAD).sum(dim=1).clamp(min=1)-1
        return (h[torch.arange(x.shape[0],device=x.device),lengths]+self.role_projection(self.embedding(x[:,2]))).unsqueeze(0)
    def forward(self,context_ids,decoder_ids):
        h=self.encode(context_ids); o,_=self.decoder(self.embedding(decoder_ids),h); return self.output(o)
    def legal_logits(self,logits):
        # Only genuine lexical tokens or EOS may be sampled, never metadata/control tokens.
        logits=logits.clone(); logits[...,0:3]=-1e9; logits[...,4:len(SPECIAL)]=-1e9; return logits
    @torch.no_grad()
    def generate(self,ctx,max_new=80,temperature=.8,top_k=30,greedy=False,forbidden_ids=()):
        device=next(self.parameters()).device
        h=self.encode(torch.tensor([ctx],device=device)); prev=torch.tensor([[BOS]],device=device); out=[]
        for i in range(max_new):
            o,h=self.decoder(self.embedding(prev),h); logits=self.legal_logits(self.output(o[0,-1]))/max(temperature,1e-4)
            if forbidden_ids: logits[list(forbidden_ids)]=-float("inf")
            if greedy: nxt=int(logits.argmax())
            else:
                if top_k and top_k < logits.numel():
                    vals,idx=torch.topk(logits,top_k); nxt=int(idx[torch.multinomial(vals.softmax(0),1)])
                else: nxt=int(torch.multinomial(logits.softmax(0),1))
            out.append(nxt)
            if nxt==EOS: break
            prev=torch.tensor([[nxt]],device=device)
        return out
    def sequence_logprob(self,ctx,ids):
        device=next(self.parameters()).device
        x=torch.tensor([ctx],device=device); y=torch.tensor([ids],device=device)
        inp=torch.tensor([[BOS]+ids[:-1]],device=device)
        logits=self.legal_logits(self(x,inp)); return F.log_softmax(logits,dim=-1).gather(-1,y.unsqueeze(-1)).squeeze(-1).mean()

class Detector(nn.Module):
    def __init__(self,n_vocab,embedding=96):
        super().__init__(); self.embedding=nn.Embedding(n_vocab,embedding,padding_idx=PAD)
        self.classifier=nn.Sequential(nn.Linear(embedding,96),nn.ReLU(),nn.Dropout(.15),nn.Linear(96,1))
    def forward(self,x):
        mask=x.ne(PAD).unsqueeze(-1); h=(self.embedding(x)*mask).sum(dim=1)/mask.sum(dim=1).clamp(min=1)
        return self.classifier(h).squeeze(-1)

def device_for(name='auto'):
    if name=='auto': return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if name=='cuda' and not torch.cuda.is_available(): raise SystemExit('CUDA is unavailable in this PyTorch installation. Install a CUDA-enabled PyTorch build or use --device cpu.')
    return torch.device(name)

def load_checkpoint(path,device):
    if not Path(path).is_file(): raise SystemExit(f'No trained checkpoint: {path}. Run prepare.py and train.py first.')
    obj=torch.load(path,map_location=device,weights_only=True)
    vocab=Vocabulary(obj['vocab']); cfg=obj['config']
    speaker=Speaker(len(vocab.words),cfg['embedding'],cfg['hidden']).to(device); speaker.load_state_dict(obj['speaker']); speaker.eval()
    detector=Detector(len(vocab.words)).to(device); detector.load_state_dict(obj['detector']); detector.eval()
    return obj,vocab,speaker,detector
