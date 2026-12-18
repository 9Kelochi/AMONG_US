"""Extract public meeting utterances from AmongUs-X game logs; no network calls."""
import argparse, hashlib, json, random, re
from collections import Counter
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
NAME = r'Player\s+(\d+)\s*:\s*([\w-]+)'
INIT = re.compile(r'Initializing player\s+'+NAME+r'\s+with identity\s+(Crewmate|Impostor)\b', re.I)
SPEAKER = re.compile(r'\[(?:SPEECH SCORE|SPEECH FALLBACK|COT)\]\s*'+NAME, re.I)
SPEECH = re.compile(r'\[DEBUG\]\s*Regex match:\s*type=[\'\"]SPEAK[\'\"],\s*location/msg=([\'\"])(.*)$', re.I)
ROUND = re.compile(r'^\s*[.|]*\s*Discussion round\s+(\d+)', re.I)
REPORT = re.compile(r'\[FORCED REPORT\]\s*'+NAME+r'\s+found a dead body in\s+(.+?)\s*[—–-]\s*auto-report', re.I)
MARK = re.compile(r'^\s*[.|]*\s*(?:\[(?:DEBUG|WARNING|COT|SPEECH|DECEPTION|FORCED|SMART)|Discussion round|Voting phase|==|╔|║|╚|Initializing player)', re.I)
FALLBACK = re.compile(r'\[SPEECH FALLBACK\]',re.I)

def normalize(text, colors):
    text=re.sub(NAME,lambda m:f'p{int(m[1])}',text,flags=re.I)
    if colors:
        text=re.sub(r'\b(?:'+ '|'.join(re.escape(c) for c in sorted(colors,key=len,reverse=True))+r')\b',lambda m:f'p{colors[m[0].lower()]}',text,flags=re.I)
    return ' '.join(text.lower().split())

def parse(lines):
    roles={}; colors={}; meetings=[]; current=None; speaker=None; pending=None; report=None; fallback=False
    def emit(who, msg, fb):
        if current is not None and who in roles and msg.strip():
            current['turns'].append({'speaker':who,'round':current['round'],'text':normalize(msg,colors),'fallback':fb})
    def finish():
        if current and len({t['speaker'] for t in current['turns']})>=2:
            # Ground truth is kept in a separate field, not part of public context.
            meetings.append({'report':current['report'],'turns':current['turns'],'roles':{str(k):v for k,v in roles.items()}})
    for raw in lines:
        line=raw.rstrip('\r\n')
        if pending:
            who,q,buf,fb=pending
            if MARK.match(line): pending=None  # discard incomplete utterance, never consume another event
            else:
                buf+='\n'+line
                if line.rstrip().endswith(q):
                    emit(who,buf.rstrip()[:-1],fb); pending=None
                else: pending=(who,q,buf,fb)
                continue
        m=INIT.search(line)
        if m:
            pid=int(m[1]); colors[m[2].lower()]=pid; roles[pid]=m[3].lower(); continue
        m=REPORT.search(line)
        if m: report={'reporter':int(m[1]),'room':m[3].strip().lower()}; continue
        m=ROUND.search(line)
        if m and not SPEECH.search(line):
            n=int(m[1]); speaker=None; fallback=False
            if n==0 or current is None:
                finish(); current={'round':n,'report':report,'turns':[]}; report=None
            else: current['round']=n
            continue
        if 'Voting phase' in line and MARK.match(line):
            finish(); current=None; speaker=None; continue
        m=SPEAKER.search(line)
        if m:
            speaker=int(m[1]); fallback=bool(FALLBACK.search(line)); continue
        m=SPEECH.search(line)
        if m and current is not None:
            q,msg=m.groups(); who=speaker; speaker=None; fb=fallback; fallback=False
            if msg.rstrip().endswith(q): emit(who,msg.rstrip()[:-1],fb)
            else: pending=(who,q,msg,fb)
    finish()
    return meetings if 'crewmate' in roles.values() and 'impostor' in roles.values() else []

def split_for(group):
    n=int(hashlib.sha256(group.encode()).hexdigest()[:8],16)%100
    return 'train' if n<80 else 'validation' if n<90 else 'test'

def prepare(root,out,limit=None,selfplay_only=False):
    paths=sorted(root.rglob('game_*.log'))
    if selfplay_only: paths=[p for p in paths if 'selfplay-dataset' in p.parts]
    if not paths: raise SystemExit(f'No game_*.log files found under {root}. Move the downloaded AmongUs-X folder here, or pass --data PATH.')
    random.Random(42).shuffle(paths)
    if limit: paths=paths[:limit]
    out.mkdir(parents=True,exist_ok=True); counts=Counter(); example=None
    with (out/'meetings.jsonl.tmp').open('w',encoding='utf8') as target:
        for path in paths:
            group=path.parent.relative_to(root).as_posix(); split=split_for(group)
            with path.open(encoding='utf8',errors='replace') as f: meetings=parse(f)
            counts['logs_seen']+=1
            if not meetings: counts['logs_without_meetings']+=1
            for i,m in enumerate(meetings):
                row={'game_id':path.relative_to(root).as_posix(),'experiment':group,'meeting':i+1,'split':split,**m}
                target.write(json.dumps(row,ensure_ascii=False)+'\n')
                counts[split+'_meetings']+=1; counts[split+'_turns']+=len(m['turns'])
                counts['fallback_turns']+=sum(t['fallback'] for t in m['turns'])
                if example is None: example=row
            if counts['logs_seen']%200==0: print(dict(counts),flush=True)
    if example is None: raise SystemExit('No usable meetings. Do not train on empty data. Send a game_1.log sample to inspect format.')
    (out/'meetings.jsonl.tmp').replace(out/'meetings.jsonl')
    (out/'stats.json').write_text(json.dumps(counts,indent=2),encoding='utf8')
    (out/'example.json').write_text(json.dumps(example,indent=2,ensure_ascii=False),encoding='utf8')
    print(json.dumps(counts,indent=2)); print(f'Saved {out / "meetings.jsonl"}')
    if any(not counts[s+'_meetings'] for s in ('train','validation','test')): print('Warning: one or more splits are empty. Use more experiments before training.')

def read_meetings(path):
    with Path(path).open(encoding='utf8') as f:
        for line in f: yield json.loads(line)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--data',type=Path,default=ROOT/'data/raw/AmongUs-X'); p.add_argument('--out',type=Path,default=ROOT/'runs/processed'); p.add_argument('--limit',type=int); p.add_argument('--selfplay-only',action='store_true'); a=p.parse_args(); prepare(a.data,a.out,a.limit,a.selfplay_only)
