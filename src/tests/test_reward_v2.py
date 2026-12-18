import random
import unittest
from types import SimpleNamespace
from agents.reward_v2 import discussion_reward, meeting_reward, terminal_reward
from agents.q_learning import QLearner
from agents.strategy_v2 import StrategyAgentV2
from rl_game_v2 import voting_snapshot, resolved_meeting, play
from evaluate_v2 import paired_reward, summarize_v2
from test_strategy import FakeModel, Stub


class VotingStub(Stub):
    """Simulated interface fixture, not the upstream engine."""
    def __init__(self, survive):
        super().__init__()
        self.num_players=5; self.num_imposters=1; self.state=0; self.votes={}
        self.player_state=[SimpleNamespace(alive=True) for _ in range(5)]
        self.survive=survive
    def step(self):
        super().step()
        if self.t==7: self.state=7
        elif self.t==8:
            self.state=1
            self.votes={0:1,1:0,2:1 if self.survive else 0,3:1 if self.survive else 0,4:-1}
            self.player_state[1 if self.survive else 0].alive=False
            self.win_type=0 if self.survive else 1


class V2Tests(unittest.TestCase):
    def test_rewards(self):
        self.assertAlmostEqual(discussion_reward(.4,5),.05)
        self.assertEqual(meeting_reward({'impostor_survived':True,'crew_ejected':[2],'votes_against_impostor':1}),3.5)
        self.assertEqual(meeting_reward({'impostor_survived':False,'crew_ejected':[],'votes_against_impostor':3}),-1.5)
        self.assertEqual(terminal_reward('Crewmates (ejection)'),-5)
        self.assertEqual(terminal_reward('Crewmates (tasks)'),-5)
        self.assertEqual(terminal_reward('Imposters'),5)
        self.assertEqual(terminal_reward('Timeout'),0)
    def run_fixture(self,survive,condition='train'):
        q=QLearner();a=StrategyAgentV2(random.Random(1),random.Random(1),FakeModel(),q,condition,1,4,5)
        r=play(VotingStub(survive),[a],42,20)
        return q,r
    def test_single_meeting_attribution_and_win(self):
        q,r=self.run_fixture(True)
        self.assertEqual(q.updates,2); self.assertEqual(len(r['meetings']),1)
        self.assertAlmostEqual(r['strategy_turns'][0]['reward'],.05)
        self.assertAlmostEqual(r['strategy_turns'][1]['reward'],8.475)
        self.assertAlmostEqual(r['strategy_return'],8.525)
        self.assertEqual(summarize_v2([r])['meeting_survival_rate'],1)
        self.assertEqual(summarize_v2([r])['vote_against_impostor_rate'],.25)
    def test_ejection_is_not_double_charged(self):
        q,r=self.run_fixture(False)
        self.assertEqual(len(r['meetings']),1)
        self.assertAlmostEqual(r['strategy_turns'][1]['reward'],-6.525)
        self.assertEqual(summarize_v2([r])['meeting_survival_rate'],0)
    def test_evaluation_frozen(self):
        q,r=self.run_fixture(True,'q'); self.assertEqual(q.updates,0)
        self.assertEqual(paired_reward([r],[r],draws=100)['paired_bootstrap_95pct_ci'],[0.,0.])
    def test_no_voting_snapshot_outside_phase(self):
        e=VotingStub(True); self.assertIsNone(voting_snapshot(e)); self.assertIsNone(resolved_meeting(e,None))
        e.state=7;e.player_state[4].alive=False
        before=voting_snapshot(e);e.votes={0:1,1:0,2:-1,3:1,4:0};e.player_state[1].alive=False
        r=resolved_meeting(e,before);self.assertEqual(r['votes_against_impostor'],1);self.assertEqual(r['eligible_crew_voters'],3)

if __name__=='__main__': unittest.main()
