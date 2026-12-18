"""Train our randomly initialized neural conversation model and detector from AmongUs-X."""
import argparse, json, math, random
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from prepare import read_meetings, ROOT
from model import Vocabulary, Speaker, Detector, context, detector_input, tokens, PAD, BOS, EOS, device_for, load_checkpoint

class Examples(Dataset):
    def __init__(self, path, split, vocab, ctx_limit, reply_limit, maximum=None):
        # Compact int32 arrays instead of enormous Python lists or copied text prompts.
        from array import array
        self.ctx=array('i'); self.reply=array('i'); self.det=array('i'); self.labels=array('b'); self.ctx_limit=ctx_limit; self.reply_limit=reply_limit
        for m in read_meetings(path):
            if m['split']!=split: continue
            history=[]
            for t in m['turns']:
                pid=t['speaker']; role=m['roles'].get(str(pid)); before=history[:]; history.append(t)
                if role not in ('crewmate','impostor') or t.get('fallback'): continue
                c=context(vocab,pid,role,t['round'],m.get('report'),before,ctx_limit)
                y=vocab.encode(tokens(t['text']))[:reply_limit-1]+[EOS]
                if len(y)<3: continue
                d=detector_input(vocab,pid,history,ctx_limit)
                self.ctx.extend(c+[PAD]*(ctx_limit-len(c))); self.reply.extend(y+[PAD]*(reply_limit-len(y))); self.det.extend(d+[PAD]*(ctx_limit-len(d))); self.labels.append(int(role=='impostor'))
                if maximum and len(self.labels)>=maximum: break
            if maximum and len(self.labels)>=maximum: break
        self.n=len(self.labels)
        self.ctx=torch.frombuffer(self.ctx,dtype=torch.int32).reshape(self.n,ctx_limit) if self.n else torch.empty((0,ctx_limit),dtype=torch.int32)
        self.reply=torch.frombuffer(self.reply,dtype=torch.int32).reshape(self.n,reply_limit) if self.n else torch.empty((0,reply_limit),dtype=torch.int32)
        self.det=torch.frombuffer(self.det,dtype=torch.int32).reshape(self.n,ctx_limit) if self.n else torch.empty((0,ctx_limit),dtype=torch.int32)
        self.labels=torch.frombuffer(self.labels,dtype=torch.int8) if self.n else torch.empty(0,dtype=torch.int8)
    def __len__(self): return self.n
    def __getitem__(self,i): return self.ctx[i],self.reply[i],self.det[i],self.labels[i]

def trim(x): return x[:,:max(1,int(x.ne(PAD).sum(dim=1).max()))]
def batches(ds, batch, shuffle=False): return DataLoader(ds,batch_size=batch,shuffle=shuffle,num_workers=0)
def run_epoch(speaker,detector,loader,device,optim=None,weight=1.):
    training=optim is not None; speaker.train(training); detector.train(training)
    sums={'nll':0.,'tokens':0,'det_loss':0.,'n':0,'tp':0,'tn':0,'fp':0,'fn':0}
    pw=torch.tensor(weight,device=device)
    with torch.set_grad_enabled(training):
        for step,(c,y,d,label) in enumerate(loader,1):
            c=trim(c).long().to(device); y=trim(y).long().to(device); d=trim(d).long().to(device); label=label.float().to(device)
            dec=torch.cat((torch.full((y.shape[0],1),BOS,device=device),y[:,:-1]),dim=1)
            logits=speaker(c,dec); n=y.ne(PAD).sum(); ce=F.cross_entropy(logits.reshape(-1,logits.shape[-1]),y.flatten(),ignore_index=PAD,reduction='sum')
            pred=detector(d); det_loss=F.binary_cross_entropy_with_logits(pred,label,pos_weight=pw)
            if training:
                optim.zero_grad(set_to_none=True); (ce/n+det_loss).backward(); nn.utils.clip_grad_norm_(list(speaker.parameters())+list(detector.parameters()),1.0); optim.step()
            z=pred.detach()>=0; truth=label.bool(); sums['nll']+=float(ce.detach()); sums['tokens']+=int(n); sums['det_loss']+=float(det_loss.detach())*len(label); sums['n']+=len(label)
            for key,mask in [('tp',z&truth),('tn',~z&~truth),('fp',z&~truth),('fn',~z&truth)]: sums[key]+=int(mask.sum())
            if training and step%200==0: print(f'  batch {step}/{len(loader)} | token loss {sums["nll"]/sums["tokens"]:.3f}',flush=True)
    s=sums; loss=s['nll']/max(1,s['tokens']); recall=s['tp']/max(1,s['tp']+s['fn']); specificity=s['tn']/max(1,s['tn']+s['fp'])
    return {'examples':s['n'],'tokens':s['tokens'],'token_loss':loss,'perplexity':math.exp(min(loss,30)),'detector_accuracy':(s['tp']+s['tn'])/max(1,s['n']), 'detector_balanced_accuracy':(recall+specificity)/2,'detector_f1':2*s['tp']/max(1,2*s['tp']+s['fp']+s['fn']),'tp':s['tp'],'tn':s['tn'],'fp':s['fp'],'fn':s['fn']}

def train(a):
    if not a.data.is_file(): raise SystemExit('Run prepare.py first. Missing '+str(a.data))
    if min(a.epochs,a.batch,a.context,a.reply,a.vocab,a.embedding,a.hidden)<1 or a.context<48 or a.reply<4 or a.vocab<100: raise SystemExit('Invalid hyperparameters.')
    torch.manual_seed(a.seed); random.seed(a.seed); device=device_for(a.device)
    if device.type=='cpu': torch.set_num_threads(min(4,torch.get_num_threads()))
    print('Training device:',device,flush=True)
    vocab=Vocabulary.build(read_meetings(a.data),a.vocab); cfg={'embedding':a.embedding,'hidden':a.hidden,'context':a.context,'reply':a.reply}
    print('Vocabulary:',len(vocab.words),'tokens. Building training arrays...',flush=True)
    train_ds=Examples(a.data,'train',vocab,a.context,a.reply,a.max_train); val=Examples(a.data,'validation',vocab,a.context,a.reply,a.max_eval); test=Examples(a.data,'test',vocab,a.context,a.reply,a.max_eval)
    print('Examples train/validation/test:',len(train_ds),len(val),len(test),flush=True)
    if min(len(train_ds),len(val),len(test))==0: raise SystemExit('All three splits must be nonempty. Prepare more game logs.')
    positive=int(train_ds.labels.sum()); negative=len(train_ds)-positive
    if not positive or not negative: raise SystemExit('Need both roles in training data.')
    weight=negative/positive
    speaker=Speaker(len(vocab.words),a.embedding,a.hidden).to(device); detector=Detector(len(vocab.words)).to(device)
    print('Speaker parameters:',sum(p.numel() for p in speaker.parameters()),'| Detector:',sum(p.numel() for p in detector.parameters()),flush=True)
    optim=torch.optim.AdamW(list(speaker.parameters())+list(detector.parameters()),lr=a.lr)
    a.out.mkdir(parents=True,exist_ok=True); best=float('inf'); history=[]
    for epoch in range(1,a.epochs+1):
        tr=run_epoch(speaker,detector,batches(train_ds,a.batch,True),device,optim,weight); va=run_epoch(speaker,detector,batches(val,a.batch),device,weight=weight)
        history.append({'epoch':epoch,'train':tr,'validation':va}); print(f'Epoch {epoch}/{a.epochs}: train ppl {tr["perplexity"]:.2f} | validation ppl {va["perplexity"]:.2f} | validation detector balanced accuracy {va["detector_balanced_accuracy"]:.3f}',flush=True)
        # Choose the complete checkpoint using held-out language loss, not test results.
        if va['token_loss']<best:
            best=va['token_loss']; checkpoint={'vocab':vocab.words,'config':cfg,'speaker':speaker.state_dict(),'detector':detector.state_dict(),'epoch':epoch,'provenance':'random initialization; supervised on processed AmongUs-X logs (or explicit test fixtures)' ,'training_data':str(a.data.resolve())}
            torch.save(checkpoint,a.out/'agent.pt.tmp'); (a.out/'agent.pt.tmp').replace(a.out/'agent.pt')
        (a.out/'history.json').write_text(json.dumps(history,indent=2),encoding='utf8')
    _,vocab,speaker,detector=load_checkpoint(a.out/'agent.pt',device)
    te=run_epoch(speaker,detector,batches(test,a.batch),device,weight=weight)
    (a.out/'metrics.json').write_text(json.dumps({'test':te,'training_examples':len(train_ds),'validation_examples':len(val),'test_examples':len(test),'selection':'lowest validation token loss','data':str(a.data.resolve())},indent=2),encoding='utf8')
    print('Held-out test:',json.dumps(te,indent=2)); print('Saved:',a.out/'agent.pt')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--data',type=Path,default=ROOT/'data/processed/meetings.jsonl');p.add_argument('--out',type=Path,default=ROOT/'runs/supervised');p.add_argument('--epochs',type=int,default=5);p.add_argument('--batch',type=int,default=32);p.add_argument('--vocab',type=int,default=6000);p.add_argument('--embedding',type=int,default=128);p.add_argument('--hidden',type=int,default=192);p.add_argument('--context',type=int,default=320);p.add_argument('--reply',type=int,default=100);p.add_argument('--lr',type=float,default=.001);p.add_argument('--seed',type=int,default=42);p.add_argument('--device',choices=['auto','cuda','cpu'],default='auto');p.add_argument('--max-train',type=int);p.add_argument('--max-eval',type=int);train(p.parse_args())
