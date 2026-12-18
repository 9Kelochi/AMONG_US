import unittest, random, tempfile
from pathlib import Path
from agents.memory import Memory, COLORS
from agents.policy import Agent, LocalModel
from run_agents import run_game
INTRO='[0] World (to all): You are playing. The current set of players are: Player Red, Player Purple, Player Blue, Player Pink. Of these players, 1 are secretly chosen.\n[0] World (to you): You are Player Red.\n[0] World (to you): You are a Crewmate.\n'
class FakeModel:
    def speak(self,m):return 'I saw Player Pink.'
    def scores(self,m,cs):return {c:float(c=='Pink')+.1 for c in cs}
class Stub:
    """Protocol fixture, not the upstream engine or a gameplay test."""
    def __init__(self):self.t=0;self.done=False;self.win_type=1;self.actions=[''];self.action_probs=[None];self.discussion_rewards=[0.0]
    def step(self):
        if self.t==1:assert self.actions[0]==' B'
        if self.t==2:assert self.actions[0].endswith('\n')
        if self.t==3:assert abs(sum(self.action_probs[0])-1)<1e-8
        self.observations=[INTRO if self.t==0 else '[2] World (to all): The discussion period is beginning. As a reminder, the currently alive players are: Player Red, Player Purple, Player Blue, Player Pink.\n' if self.t==1 else '']
        self.actives=[True]; self.valid_actions=[[' B'] if self.t==0 else [] if self.t==1 else [' '+c for c in COLORS]];self.true_valid_actions=[[' do Task\n'] if self.t==0 else self.valid_actions[0][:]];self.ask_probs=[self.t==2];self.done=self.t==3;self.t+=1
class Tests(unittest.TestCase):
    def test_memory(self):
        m=Memory();m.observe(INTRO);self.assertEqual(m.role,'crewmate');self.assertEqual(m.roster,['Red','Purple','Blue','Pink']);m.observe('[3] World (to you): You notice Player Pink killing Player Blue!\n');self.assertEqual(m.witnessed,{'Pink'});self.assertEqual(m.normalize('Player Pink'),'p4');self.assertEqual(m.denormalize('P4 P7'),'Player Pink someone')
    def test_protocol(self):
        r=run_game(Stub(),[Agent(random.Random(1),FakeModel())],10,False);self.assertEqual(r['utterances'],1);self.assertEqual(r['outcome'],'Crewmates (ejection)')
    def test_survey(self):
        a=Agent(random.Random(1),FakeModel());a.observe(INTRO);a.observe('[1] World (to you): You notice Player Pink killing Player Blue!\n');action,p,_=a.decide([' '+c for c in COLORS],[],True);self.assertEqual(action,' Pink');self.assertEqual(len(p),7);self.assertAlmostEqual(sum(p),1);self.assertEqual(p[0],0);self.assertEqual(p[1],0)
    def test_real_network(self):
        import torch
        from model import Vocabulary,Speaker,Detector,SPECIAL,PLAYERS
        torch.manual_seed(1);v=Vocabulary(SPECIAL+PLAYERS+list(map(str,range(10)))+['i','saw','in','room','.']);s=Speaker(len(v.words),8,12);d=Detector(len(v.words))
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'fixture.pt';torch.save({'vocab':v.words,'config':{'embedding':8,'hidden':12,'context':64,'reply':12},'speaker':s.state_dict(),'detector':d.state_dict()},p)
            model=LocalModel(p,'cpu',8);a=Agent(random.Random(0),model);a.observe(INTRO);action,_,_=a.decide([],[],False);self.assertTrue(action.endswith('\n'));self.assertNotIn('P7',action);self.assertTrue(model.scores(a.memory,['Pink']))
if __name__=='__main__':unittest.main()
