import random, tempfile, unittest
from pathlib import Path
from agents.memory import Memory,COLORS
from agents.actions import candidate_actions,grounding_cost
from agents.state import encode_state
from agents.strategy import StrategyAgent
from agents.policy import Agent
from agents.q_learning import QLearner
from rl_game import play
from evaluate import paired,summarize

INTRO='[0] World (to all): You are playing. The current set of players are: Player Red, Player Purple, Player Blue, Player Pink. Of these players, 1 are secretly chosen.\n[0] World (to you): You are Player Red.\n[0] World (to you): You are an Imposter.\n'
class FakeModel:
    def __init__(self): self.i=0
    def speak(self,m):
        a=['I saw Player Red in admin.','I was alone.','Player Purple is lying.','I saw Player Blue.'];v=a[self.i%4];self.i+=1;return v
    def scores(self,m,cs):return {c:1.0 for c in cs}
class Stub:
    """Protocol fixture with two speech turns; NOT upstream game simulation."""
    def __init__(self): self.t=0;self.done=False;self.win_type=0;self.actions=[''];self.action_probs=[None];self.discussion_rewards=[0.]
    def step(self):
        t=self.t;self.t+=1
        self.observations=[INTRO if t==0 else ''];self.actives=[t in (0,2,4,6)]
        self.valid_actions=[[' '+c for c in COLORS] if t in (2,6) else []];self.true_valid_actions=[self.valid_actions[0][:]];self.ask_probs=[t in (2,6)]
        self.discussion_rewards=[.4 if t==3 else -.2 if t==7 else 0.]
        if t in (1,5):assert self.actions[0].endswith('\n')
        if t in (3,7):assert abs(sum(self.action_probs[0])-1)<1e-8
        self.done=t==7

class StrategyTests(unittest.TestCase):
    def test_pool(self):
        m=Memory();m.observe(INTRO);p=candidate_actions(FakeModel(),m,4)
        self.assertEqual(p['accuse'],'Player Purple is lying.')
        self.assertLess(grounding_cost(p['grounding_filter'],m),grounding_cost(p['unfiltered'],m))
        self.assertEqual(p['silent'],'');self.assertEqual(encode_state(m),(4,0,0))
        m.observe('[1] Player Purple (to all): "Player Red is lying."\n');self.assertEqual(encode_state(m),(4,0,1))
    def test_q(self):
        q=QLearner(.5,.9);s=(4,0,0);s2=(3,1,1)
        q.update(s2,'defend',2);q.update(s,'accuse',1,s2,['defend']);self.assertAlmostEqual(q.values(s)['accuse'],.95)
        q.update(s,'silent',-1);self.assertEqual(q.choose(s,['silent','accuse'],random.Random(1)),'accuse')
        self.assertEqual(q.choose(s,['silent'],random.Random(1)),'silent')
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'q.json';q.save(p,example=1);q2=QLearner.load(p);self.assertEqual(q.q,q2.q);self.assertEqual(q.updates,q2.updates)
    def test_reward_timing(self):
        q=QLearner();a=StrategyAgent(random.Random(1),random.Random(1),FakeModel(),q,'train',1,4,5)
        r=play(Stub(),[a],42,20)
        self.assertEqual(q.updates,2);self.assertAlmostEqual(r['strategy_turns'][0]['reward'],.2);self.assertAlmostEqual(r['strategy_turns'][1]['reward'],.9);self.assertAlmostEqual(r['strategy_return'],1.1)
    def test_eval_frozen(self):
        q=QLearner();a=StrategyAgent(random.Random(1),random.Random(1),FakeModel(),q,'q',0,4,5)
        r=play(Stub(),[a],42,20);self.assertEqual(q.updates,0);self.assertEqual(summarize([r])['wins'],1);self.assertEqual(paired([r],[r])['exact_mcnemar_p'],1)
    def test_neural_checkpoint(self):
        import torch
        from model import Vocabulary,Speaker,Detector,SPECIAL,PLAYERS
        from agents.policy import LocalModel
        v=Vocabulary(SPECIAL+PLAYERS+list(map(str,range(10)))+['i','saw','in','room','.']);s=Speaker(len(v.words),8,12);d=Detector(len(v.words))
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'fixture.pt';torch.save({'vocab':v.words,'config':{'embedding':8,'hidden':12,'context':64,'reply':12},'speaker':s.state_dict(),'detector':d.state_dict()},p)
            model=LocalModel(p,'cpu',8);q=QLearner();a=StrategyAgent(random.Random(1),random.Random(1),model,q,'train',1,2,5)
            play(Stub(),[a],42,20);self.assertEqual(q.updates,2)
            for k,val in s.state_dict().items():self.assertTrue(torch.equal(val,model.speaker.state_dict()[k]))
if __name__=='__main__':unittest.main()
