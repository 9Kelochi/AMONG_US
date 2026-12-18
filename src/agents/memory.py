"""Private observation memory. No environment internals or hidden-role labels."""
import re
from dataclasses import dataclass, field
COLORS = ('Red', 'Green', 'Orange', 'Purple', 'Blue', 'Yellow', 'Pink')
COLOR_RE = re.compile(r'\bPlayer ('+'|'.join(COLORS)+r')\b',re.I)
NAME = {c.lower(): c for c in COLORS}

def names_in(text):
    return [NAME[m.group(1).lower()] for m in COLOR_RE.finditer(text)]

@dataclass
class Memory:
    name: str = ''
    role: str = ''
    roster: list = field(default_factory=list)
    living: list = field(default_factory=list)
    history: list = field(default_factory=list)
    private: list = field(default_factory=list)
    witnessed: set = field(default_factory=set)
    report: dict | None = None
    room: tuple | None = None
    meetings: int = 0
    own_turns: int = 0
    def pid(self, name):
        return self.roster.index(name)+1
    def normalize(self,text):
        def replace(m):
            c=NAME[m.group(1).lower()]
            return f'p{self.pid(c)}' if c in self.roster else m.group(0)
        return COLOR_RE.sub(replace,text)
    def denormalize(self,text):
        return re.sub(r'\bp(\d+)\b',lambda m: 'Player '+self.roster[int(m[1])-1] if 1<=int(m[1])<=len(self.roster) else 'someone',text,flags=re.I)
    def observe(self, text):
        for line in text.splitlines():
            if 'World (to all):' in line:
                msg=line.split('World (to all):',1)[1]
                if 'current set of players are:' in msg:
                    ns=names_in(msg.split('current set of players are:',1)[1].split('. Of these',1)[0]);self.roster=[c for c in COLORS if c in ns];self.living=self.roster[:]
                if 'currently alive players are:' in msg:
                    self.living=names_in(msg.split('currently alive players are:',1)[1])
                if 'discovered the dead body of' in msg:
                    ns=names_in(msg);room=re.search(r'in room (\([^)]*\))',msg)
                    if ns and ns[0] in self.roster and room:self.report={'reporter':self.pid(ns[0]),'room':room[1]}
                if 'discussion period is beginning' in msg:
                    self.meetings+=1;self.history=[];self.own_turns=0
                if 'is ejected this round' in msg:
                    m=re.search(r'Player (\w+) is ejected this round',msg)
                    if m and m[1] in self.living:self.living.remove(m[1])
                continue
            if 'World (to you):' in line:
                msg=line.split('World (to you):',1)[1].strip()
                if msg.startswith('You are Player '):
                    ns=names_in(msg)
                    if ns:self.name=ns[0]
                if msg.startswith('You are an Imposter.'): self.role='impostor'
                elif msg.startswith('You are a Crewmate.'): self.role='crewmate'
                if msg.startswith('You notice ') and ' killing ' in msg:
                    ns=names_in(msg)
                    if ns:self.witnessed.add(ns[0])
                m=re.search(r'You are in room \((\d+),\s*(\d+)\)',msg)
                if m:self.room=(int(m[1]),int(m[2]))
                if msg.startswith(('You are in room','You notice','You finished','You killed','Your list of uncompleted tasks')):
                    self.private.append(msg);self.private=self.private[-60:]
                continue
            m=re.match(r'^\[\d+\]\s*Player (\w+) \(to all\):\s*"?(.*)$',line)
            if m and m[1] in self.roster:
                self.history.append({'speaker':self.pid(m[1]),'text':self.normalize(m[2].strip('" '))})
    def said(self,text):
        self.history.append({'speaker':self.pid(self.name),'text':self.normalize(text)});self.own_turns+=1
