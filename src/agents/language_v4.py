"""Frozen role-conditioning ablation and optional observation-grounded realization.
No external models, engine internals, or true roles of other players are used.
"""
import re
from .memory import Memory, names_in
from .policy import LocalModel
from .actions import DEFENSE, OLD_MAP
from .state import NEGATIVE

ROOM = re.compile(r'^You are in room \((\d+),\s*(\d+)\)\.')
STATIONARY = re.compile(r'You see ((?:Player \w+)(?:, Player \w+)*) in the room\.')
PRIVATE = re.compile(r'^\[(\d+)\] World \(to you\): (.*)$')
PUBLIC = re.compile(r'^\[(\d+)\] World \(to all\): (.*)$')

class EvidenceMemory(Memory):
    """Store only observations delivered to this player, with meeting boundaries."""
    def __init__(self):
        super().__init__()
        self.locations = []
        self.encounters = []
        self.kill_witnesses = []
        self.finished_tasks = 0
        self.speech_audit = []
        self._round_keys = set()
    def observe(self, text):
        super().observe(text)
        for line in text.splitlines():
            public = PUBLIC.match(line)
            if public and public[2].startswith('The currently alive players are:'):
                self.locations.clear(); self.encounters.clear(); self.kill_witnesses.clear()
                self.finished_tasks = 0; self._round_keys.clear(); self.room = None
                continue
            match = PRIVATE.match(line)
            if not match: continue
            tick, msg = int(match[1]), match[2]
            key = (tick,msg)
            if key in self._round_keys: continue
            self._round_keys.add(key)
            room = ROOM.match(msg)
            if room:
                loc = (int(room[1]),int(room[2])); self.locations.append((tick,loc))
                for seen in STATIONARY.finditer(msg):
                    for name in names_in(seen[1]):
                        if name != self.name and name in self.roster:
                            self.encounters.append((tick,loc,name))
            if msg.startswith('You notice ') and ' killing ' in msg:
                ns = names_in(msg)
                if len(ns)==2 and ns[0]!=self.name and ns[0]!=ns[1]:
                    self.kill_witnesses.append((tick,ns[0],ns[1]))
            if msg == 'You finished the task.': self.finished_tasks += 1


def realize(raw, m):
    """Use GRU output for intent/target only; render claims from actual observations.
    Questions are not evidence. Impostors may omit incriminating information, but
    this mode does not invent an alibi, a kill witness, or an unvisited location.
    This is a hybrid neural/template system, not improved free-form generation.
    """
    # Genuine direct eyewitness evidence is always reported by the grounded speaker.
    witnesses = [(t,k,v) for t,k,v in m.kill_witnesses if k in m.living]
    if witnesses:
        t,k,v = witnesses[-1]
        return f'I saw Player {k} kill Player {v}.', 'witness', {'tick':t,'killer':k,'victim':v}
    targets = [n for n in names_in(raw) if n in m.living and n!=m.name]
    if NEGATIVE.search(raw) and targets:
        n=targets[0]
        return f'Player {n}, can you explain where you were? I cannot identify the impostor from that alone.', 'question', {'target':n}
    if m.encounters and (DEFENSE.search(raw) or not targets):
        t,(x,y),n=m.encounters[-1]
        return f'I saw Player {n} in room ({x},{y}) before the meeting.', 'encounter', {'tick':t,'room':[x,y],'player':n}
    if m.locations:
        t,(x,y)=m.locations[-1]
        return f'I was in room ({x},{y}) before the meeting.', 'location', {'tick':t,'room':[x,y]}
    if m.finished_tasks:
        return 'I finished a task before the meeting.', 'task', {'count':m.finished_tasks}
    return 'I do not have enough information to identify the impostor.', 'uncertain', {}


def problems(text,m):
    """Descriptive text-pattern audit, not a semantic lie detector."""
    own=re.escape(m.name)
    return {'old_map':bool(OLD_MAP.search(text)),
            'self_address':bool(re.search(rf'\bPlayer {own}\s*[, :]+\s*(?:you|your)\b',text,re.I)),
            'self_sighting':bool(re.search(rf'\bi (?:saw|met|followed|watched) Player {own}\b',text,re.I)),
            'self_kill_claim':bool(re.search(r'\bPlayer (\w+)\s+(?:kill|killed|killing) Player \1\b',text,re.I)),
            'unknown_player':any(n not in m.roster for n in names_in(text)),
            'unfinished':bool(text) and not text.endswith(('.', '!', '?'))}

class LanguageV4(LocalModel):
    """Same frozen detector and GRU; the role token is the only change in mask mode."""
    def __init__(self,path,device='auto',max_new=64):
        super().__init__(path,device,max_new)
        self.mask_role=False; self.grounded=False
    def generate_raw(self,m,role):
        from model import context
        ctx=context(self.vocab,m.pid(m.name),role,min(m.own_turns,2),m.report,m.history,self.cfg['context'])
        banned=[self.vocab.index[f'p{i}'] for i in range(len(m.roster)+1,16) if f'p{i}' in self.vocab.index]
        ids=self.speaker.generate(ctx,self.max_new,.8,30,False,forbidden_ids=banned)
        return m.denormalize(self.vocab.decode(ids))
    def speak(self,m):
        role='crewmate' if self.mask_role and m.role=='impostor' else m.role
        raw=self.generate_raw(m,role)
        raw=' '.join(raw.replace('"','').split())
        if self.grounded:
            text,intent,evidence=realize(raw,m)
        else:
            text,intent,evidence=raw,'free_form',{}
        m.speech_audit.append({'actual_role':m.role,'input_role':role,'raw':raw,'realized':text,
                               'intent':intent,'evidence':evidence,'raw_problems':problems(raw,m),
                               'realized_problems':problems(text,m)})
        return text
