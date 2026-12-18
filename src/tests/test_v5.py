import random, tempfile, unittest
from pathlib import Path
from agents.strategy_v5 import StrategyAgentV5
from agents.q_learning import QLearner
from agents.language_v4 import EvidenceMemory, LanguageV4
from rl_game_v5 import check_seeds, frozen_snapshot, simulate, summarize
from train_rl_v5 import train
from evaluate_v5 import check_training, evaluate_architecture, holm_adjust
from test_agents import INTRO
from test_language_v4 import ProtocolFixture

class FakeSpeaker:
    def speak(self,m): return 'I saw Player Pink.'

class Tests(unittest.TestCase):
    def test_v1_reward_and_no_meeting_reward(self):
        q=QLearner();a=StrategyAgentV5(random.Random(1),random.Random(2),FakeSpeaker(),q,'train',1.,4,5)
        a.memory=EvidenceMemory();a.observe(INTRO);a.memory.role='impostor'
        a.decide([],[],False);a.receive(2.);a.receive_meeting({'impostor_survived':True});a.finish('Imposters')
        self.assertAlmostEqual(a.total_reward,2.);self.assertEqual(q.updates,1)
        self.assertEqual(a.log[0]['distinct_nonempty_responses'],1)
        self.assertEqual(len(a.log[0]['meeting_feedback']),1)
    def test_seed_ranges(self):
        for start,count in [(50000,1),(49999,2),(60000,0)]:
            with self.assertRaises(ValueError):check_seeds(start,count)
        with self.assertRaises(ValueError):check_seeds(61000,2,[(61001,62000)])
        check_seeds(60000,1000);check_seeds(70000,300,[(60000,60999)])
    def test_holm(self):
        self.assertEqual(holm_adjust({'a':.01,'b':.04}),{'a':.02,'b':.04})
    def test_training_and_frozen_evaluation(self):
        import torch
        from model import Vocabulary,Speaker,Detector,SPECIAL,PLAYERS
        torch.manual_seed(1)
        v=Vocabulary(SPECIAL+PLAYERS+list(map(str,range(10)))+['i','saw','in','room','.']);s=Speaker(len(v.words),8,12);d=Detector(len(v.words))
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);p=root/'fixture.pt';torch.save({'vocab':v.words,'config':{'embedding':8,'hidden':12,'context':64,'reply':12},'speaker':s.state_dict(),'detector':d.state_dict()},p)
            model=LanguageV4(p,'cpu',8);q1=QLearner();settings={'players':4,'candidates':4,'max_steps':20,'model_sha256':'test'}
            weights=[x.detach().clone() for net in (model.speaker,model.detector) for x in net.parameters()]
            for arch in ('role_mask','grounded'):
                q=train(ProtocolFixture,model,arch,settings,root/arch,2,60000)
                self.assertEqual(q.updates,2);q=QLearner.load(root/arch/'strategy_q.json');check_training(q,arch,settings,q1)
                before=frozen_snapshot(q);out=root/(arch+'_eval');out.mkdir()
                r=evaluate_architecture(ProtocolFixture,model,q1,q,arch,settings,2,70000,out)
                self.assertEqual(len(r['conditions']),4);self.assertEqual(r['conditions']['q_new']['games'],2)
                self.assertEqual(r['conditions']['q_new']['games_with_vote_audit_mismatch'],0)
                self.assertEqual(before,frozen_snapshot(q));self.assertEqual(q1.updates,0)
                if arch=='grounded':self.assertFalse(r['conditions']['q_new']['crewmate_speech']['problem_counts'])
                with self.assertRaises(ValueError):check_training(q,'wrong',settings,q1)
            self.assertTrue(all(torch.equal(x,y) for x,y in zip(weights,[x for net in (model.speaker,model.detector) for x in net.parameters()])))

if __name__=='__main__':unittest.main()
