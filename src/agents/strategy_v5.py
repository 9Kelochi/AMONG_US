"""V5 preserves V1's state, action selection and reward with V3 diagnostics."""
from .audit_v3 import AuditedImpostor
from .reward import discussion_reward, terminal_reward
from .actions import candidate_actions
from .state import encode_state


class StrategyAgentV5(AuditedImpostor):
    def receive(self, raw):
        if self.pending is not None:
            self.reward += discussion_reward(raw, self.n_players)

    def receive_meeting(self, event):
        # Record actual voting results, but do not use V2 reward shaping.
        if self.pending is not None:
            self.log[-1].setdefault('meeting_feedback', []).append(dict(event))

    def finish(self, outcome):
        if self.pending is not None:
            self.reward += terminal_reward(outcome)
        self.close()

    def decide(self, legal, decoded, ask_probs):
        if legal:
            return super().decide(legal, decoded, ask_probs)
        # Same strategy selection as V1; log action redundancy without changing it.
        m = self.memory
        pool = candidate_actions(self.model, m, self.candidates)
        state = encode_state(m)
        self.close(state, tuple(pool))
        if self.condition == 'first':
            action = 'unfiltered' if 'unfiltered' in pool else 'silent'
        elif self.condition == 'random_strategy':
            action = self.strategy_rng.choice(list(pool))
        elif self.condition == 'silent':
            action = 'silent'
        else:
            action = self.learner.choose(state, tuple(pool), self.strategy_rng,
                                         self.epsilon if self.condition == 'train' else 0.)
        text = pool[action]
        if text:
            m.said(text)
        else:
            m.own_turns += 1
        self.pending = (state, action)
        self.log.append({'state': list(state), 'available': list(pool), 'strategy': action,
                         'text': text, 'available_texts': pool,
                         'distinct_nonempty_responses': len({t for t in pool.values() if t})})
        return ' '+text+'\n', None, text
