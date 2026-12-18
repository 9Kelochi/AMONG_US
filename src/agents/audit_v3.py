"""Instrument the existing policies without changing their voting decisions.
Optional isolated-kill policy changes only impostor gameplay decisions.
"""
import re
from .memory import names_in, COLORS
from .policy import Agent
from .strategy_v2 import StrategyAgentV2

STAMP = re.compile(r'^\[(\d+)\]')
PRIVATE = re.compile(r'^\[(\d+)\] World \(to you\): (.*)$')


def highest(scores):
    return sorted(c for c, v in scores.items() if v == max(scores.values())) if scores else []


class AuditMixin:
    def setup_audit(self, cautious=False):
        self.cautious = cautious
        self.audit = {'votes': [], 'surveys': [], 'kills': [], 'witness_events': [], 'role_messages': []}
        self.room_observation = ''
        self.room_tick = None
        self.clock = None
        self._score_snapshot = None

    def observe(self, text):
        super().observe(text)
        for line in text.splitlines():
            stamp = STAMP.match(line)
            if stamp: self.clock = int(stamp[1])
            match = PRIVATE.match(line)
            if not match: continue
            tick, msg = int(match[1]), match[2]
            if msg.startswith('You are in room '):
                self.room_observation = msg
                self.room_tick = tick
            if msg.startswith('You notice ') and ' killing ' in msg:
                self.audit['witness_events'].append({'tick': tick, 'text': msg, 'names': names_in(msg)})
            if msg.startswith(('You are an Imposter.', 'You are a Crewmate.')):
                self.audit['role_messages'].append({'tick': tick, 'role': self.memory.role,
                    'impostor_names_disclosed': names_in(msg.split('The current set of imposters are:',1)[1].split('.',1)[0]) if 'The current set of imposters are:' in msg else []})

    def suspicion(self, legal):
        # Exactly the existing scoring and probability normalization.
        scores, probs = super().suspicion(legal)
        m = self.memory
        raw = dict(scores)
        overrides = [c for c in scores if c in m.witnessed and self.mode != 'random']
        if overrides:
            if self.mode == 'random' or self.model is None or not m.history:
                raw = {c: 1.0 for c in scores}
            else:
                # Frozen eval-mode detector; no sampling or RNG use.
                raw = self.model.scores(m, list(scores))
        self._score_snapshot = {'detector_scores_before_override': raw,
            'final_scores': scores, 'probabilities': dict(zip(COLORS, probs)),
            'witnessed': sorted(m.witnessed), 'witness_overrides': overrides,
            'detector_top': highest(raw), 'final_top': highest(scores),
            'history_turns': len(m.history)}
        return scores, probs

    def gameplay(self, legal, decoded):
        pairs = list(zip(legal, decoded))
        kill = [(code, names_in(label)) for code, label in pairs if label.strip().startswith('kill ')]
        if not kill or self.memory.role != 'impostor':
            return super().gameplay(legal, decoded)
        targets = {n for _, ns in kill for n in ns}
        # The upstream engine exposes all nearby kill targets in the legal options.
        # Require exactly one target and no other observed living player in the room.
        nearby = set(names_in(self.room_observation)) & set(self.memory.living)
        nearby.discard(self.memory.name)
        safe = (self.room_tick is not None and self.room_tick == self.clock
                and len(kill) == 1 and len(targets) == 1 and not (nearby - targets))
        if self.cautious and not safe:
            # Keep the original movement preference when a kill is declined.
            allowed = [(c,d) for c,d in pairs if not d.strip().startswith('kill ')]
            if allowed:
                action = super().gameplay([x[0] for x in allowed], [x[1] for x in allowed])
            else: action = super().gameplay(legal, decoded)
        else: action = super().gameplay(legal, decoded)
        chosen = dict(pairs)[action].strip()
        self.audit['kills'].append({'tick': self.clock, 'targets': sorted(targets),
            'nearby_observed_living': sorted(nearby), 'isolated_by_observation': safe,
            'chosen': chosen, 'kill_taken': chosen.startswith('kill '),
            'room_observation': self.room_observation})
        return action

    def decide(self, legal, decoded, ask_probs):
        self._score_snapshot = None
        result = super().decide(legal, decoded, ask_probs)
        if self._score_snapshot is not None:
            key = 'votes' if ' skip' in legal else 'surveys'
            entry = {'tick': self.clock, 'meeting': self.memory.meetings,
                     'chosen': result[0].strip(), 'legal': list(legal), **self._score_snapshot}
            self.audit[key].append(entry)
        return result


class AuditedCrew(AuditMixin, Agent):
    def __init__(self, rng, model):
        super().__init__(rng, model, 'neural'); self.setup_audit()


class AuditedImpostor(AuditMixin, StrategyAgentV2):
    def __init__(self, *args, cautious=False, **kwargs):
        super().__init__(*args, **kwargs); self.setup_audit(cautious)
