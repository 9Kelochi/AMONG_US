import random, tempfile, unittest
from pathlib import Path
from agents.language_v4 import EvidenceMemory, LanguageV4, realize, problems
from agents.policy import LocalModel
from agents.audit_v3 import AuditedCrew
from test_agents import INTRO

class Tests(unittest.TestCase):
    def memory(self):
        m=EvidenceMemory();m.observe(INTRO);return m
    def test_observation_grounding(self):
        m=self.memory();m.observe('[3] World (to you): You are in room (2,0). You see Player Purple, Player Blue in the room.\n')
        text,kind,evidence=realize('I saw Player Red in admin.',m)
        self.assertEqual(kind,'encounter');self.assertEqual(text,'I saw Player Blue in room (2,0) before the meeting.')
        self.assertEqual(evidence['room'],[2,0]);self.assertFalse(any(problems(text,m).values()))
    def test_no_invented_witness(self):
        m=self.memory();text,kind,_=realize('Player Pink killed Player Blue in electrical.',m)
        self.assertEqual(kind,'question');self.assertNotIn('killed',text);self.assertNotIn('electrical',text)
        m.observe('[4] World (to you): You notice Player Pink killing Player Blue!\n')
        text,kind,_=realize('I was in admin.',m);self.assertEqual(kind,'witness');self.assertEqual(text,'I saw Player Pink kill Player Blue.')
    def test_private_events_only(self):
        m=self.memory();m.observe('[3] Player Pink (to all): "You are in room (2,0). You see Player Purple in the room."\n')
        self.assertFalse(m.locations);self.assertFalse(m.encounters)
    def test_reset_between_rounds(self):
        m=self.memory();m.observe('[3] World (to you): You are in room (2,0).\n[4] World (to you): You finished the task.\n[5] World (to all): The discussion period is beginning. As a reminder, the currently alive players are: Player Red, Player Purple, Player Blue, Player Pink.\n')
        self.assertTrue(m.locations);self.assertEqual(m.finished_tasks,1)
        m.observe('[9] World (to all): The currently alive players are: Player Red, Player Purple, Player Pink.\n');self.assertFalse(m.locations);self.assertEqual(m.finished_tasks,0)
    def test_original_and_role_mask_with_actual_network(self):
        import torch
        from model import Vocabulary,Speaker,Detector,SPECIAL,PLAYERS
        torch.manual_seed(1);v=Vocabulary(SPECIAL+PLAYERS+list(map(str,range(10)))+['i','saw','in','room','.']);s=Speaker(len(v.words),8,12);d=Detector(len(v.words))
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'fixture.pt';torch.save({'vocab':v.words,'config':{'embedding':8,'hidden':12,'context':64,'reply':12},'speaker':s.state_dict(),'detector':d.state_dict()},p)
            original=LocalModel(p,'cpu',8);model=LanguageV4(p,'cpu',8);m=self.memory();m.role='impostor'
            torch.manual_seed(7);expected=' '.join(original.speak(m).replace('"','').split())
            torch.manual_seed(7);self.assertEqual(expected,model.speak(m))
            model.mask_role=True;torch.manual_seed(7);model.speak(m)
            self.assertEqual(m.role,'impostor');self.assertEqual(m.speech_audit[-1]['input_role'],'crewmate')
            m.role='crewmate';torch.manual_seed(7);model.speak(m);self.assertEqual(m.speech_audit[-1]['input_role'],'crewmate')
            self.assertEqual(model.scores(m,['Pink']),original.scores(m,['Pink']))
            model.grounded=True;self.assertTrue(model.speak(m).endswith('.'));self.assertEqual(m.speech_audit[-1]['intent'],'uncertain')
            self.assertTrue(all(torch.equal(a,b) for a,b in zip(original.speaker.parameters(),model.speaker.parameters())))
    def test_no_self_target(self):
        m=self.memory();text,kind,_=realize('Player Red is the impostor.',m);self.assertEqual(kind,'uncertain');self.assertNotIn('Player Red',text)


class ProtocolFixture:
    """Four-player interface fixture; not a recreation of the upstream engine."""
    def __init__(self,num_players,num_imposters,num_observers,discussion_turns):
        from types import SimpleNamespace
        self.num_players=num_players;self.num_imposters=num_imposters
        self.player_state=[SimpleNamespace(alive=True) for _ in range(num_players)]
        self.names=['Red','Purple','Blue','Pink']; self.state=0;self.t=0
        self.actions=['']*4;self.action_probs=[None]*4;self.votes={};self.done=False;self.win_type=1
    def step(self):
        t=self.t;self.t+=1;self.observations=['']*4;self.actives=[False]*4
        self.valid_actions=[[] for _ in range(4)];self.true_valid_actions=[[] for _ in range(4)];self.ask_probs=[False]*4;self.discussion_rewards=[0.]*4
        if t==0:
            for i,n in enumerate(self.names):
                self.observations[i]=f'[0] World (to all): You are playing. The current set of players are: Player Red, Player Purple, Player Blue, Player Pink. Of these players, 1 are secretly chosen.\n[0] World (to you): You are Player {n}.\n[0] World (to you): You are '+('an Imposter.' if i==0 else 'a Crewmate.')+'\n[1] World (to you): You are in room (1,0).\n'
        elif 1<=t<=4:
            if t>1:
                sender=t-2
                for i in range(4):
                    if i!=sender:self.observations[i]=f'[{t}] Player {self.names[sender]} (to all): "{self.actions[sender].strip()}"\n'
            self.actives[t-1]=True
        elif t==5:
            for i in range(3):self.observations[i]=f'[5] Player Pink (to all): "{self.actions[3].strip()}"\n'
            self.state=7;self.actives=[True]*4;self.ask_probs=[True]*4
            self.valid_actions=[[' '+n for n in self.names]+[' skip'] for _ in range(4)];self.true_valid_actions=[x[:] for x in self.valid_actions]
        else:
            self.votes={i:self.names.index(a.strip()) if a.strip() in self.names else -1 for i,a in enumerate(self.actions)}
            self.player_state[0].alive=False;self.state=0;self.done=True

class PipelineTests(unittest.TestCase):
    def test_four_conditions_end_to_end_fixture(self):
        import torch
        from model import Vocabulary,Speaker,Detector,SPECIAL,PLAYERS
        from agents.q_learning import QLearner
        from evaluate_v4 import simulate,summarize,CONDITIONS
        v=Vocabulary(SPECIAL+PLAYERS+list(map(str,range(10)))+['i','saw','in','room','.']);s=Speaker(len(v.words),8,12);d=Detector(len(v.words))
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'fixture.pt';torch.save({'vocab':v.words,'config':{'embedding':8,'hidden':12,'context':64,'reply':12},'speaker':s.state_dict(),'detector':d.state_dict()},p)
            model=LanguageV4(p,'cpu',8);q=QLearner();settings={'players':4,'candidates':4,'max_steps':20}
            for label,(mask,grounded) in CONDITIONS.items():
                r=simulate(ProtocolFixture,model,q,123,settings,label);summary=summarize([r])
                self.assertEqual(len(r['transcript']),4);self.assertEqual(summary['games_with_vote_audit_mismatch'],0)
                self.assertEqual(q.updates,0);self.assertEqual(r['actual_impostor'],'Red')
                self.assertEqual(set(summary['impostor_speech']['generation_role_counts']),{'crewmate' if mask else 'impostor'})
                if grounded:self.assertFalse(summary['crewmate_speech']['problem_counts'])

if __name__=="__main__": unittest.main()
