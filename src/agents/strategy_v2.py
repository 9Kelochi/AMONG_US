"""Same state, actions, sampling and Q-learning as V1; only rewards change."""
from .strategy import StrategyAgent
from .reward_v2 import discussion_reward, meeting_reward, terminal_reward


class StrategyAgentV2(StrategyAgent):
    def receive(self, raw):
        if self.pending is not None:
            self.reward += discussion_reward(raw, self.n_players)

    def receive_meeting(self, event):
        if self.pending is not None:
            self.reward += meeting_reward(event)
            self.log[-1].setdefault('meeting_feedback', []).append(dict(event))

    def finish(self, outcome):
        if self.pending is not None:
            self.reward += terminal_reward(outcome)
        self.close()
