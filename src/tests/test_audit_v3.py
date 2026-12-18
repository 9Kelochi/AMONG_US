import random
import unittest
from agents.audit_v3 import AuditedCrew, AuditedImpostor
from agents.policy import Agent
from agents.q_learning import QLearner
from diagnose_v3 import audit_summary

PUBLIC = '[0] World (to all): You are playing. The current set of players are: Player Red, Player Purple, Player Blue, Player Pink. Of these players, 1 are secretly chosen.\n'
CREW = PUBLIC + '[0] World (to you): You are Player Red.\n[0] World (to you): You are a Crewmate.\n'
IMP = PUBLIC + '[0] World (to you): You are Player Red.\n[0] World (to you): You are an Imposter. The current set of imposters are: Player Red. Your valid actions are ...\n'
class Model:
    def speak(self,m): return 'Player Purple is lying.'
    def scores(self,m,cs): return {c: .9 if c=='Purple' else .1 for c in cs}

class Tests(unittest.TestCase):
    def test_vote_preservation(self):
        a=AuditedCrew(random.Random(8),Model()); b=Agent(random.Random(8),Model())
        for agent in (a,b):
            agent.observe(CREW)
            agent.observe('[5] World (to you): You notice Player Pink killing Player Blue!\n')
            agent.observe('[6] Player Purple (to all): "hello"\n')
        legal=[' Purple',' Pink',' Red',' skip']
        self.assertEqual(a.decide(legal,legal,True),b.decide(legal,legal,True))
        v=a.audit['votes'][0]; self.assertEqual(v['chosen'],'Pink'); self.assertEqual(v['detector_top'],['Purple']); self.assertEqual(v['final_top'],['Pink']); self.assertEqual(v['final_scores']['Pink'],10)
        self.assertEqual(a.audit['role_messages'][0]['impostor_names_disclosed'],[])
    def test_survey_separate_from_vote(self):
        a=AuditedCrew(random.Random(8),Model()); a.observe(CREW)
        a.decide([' Purple',' Pink'],[],True)
        self.assertEqual(len(a.audit['surveys']),1); self.assertFalse(a.audit['votes'])
        self.assertEqual(a.audit['surveys'][0]['detector_scores_before_override'],{'Purple':1.,'Pink':1.})
    def impostor(self,cautious):
        a=AuditedImpostor(random.Random(1),random.Random(2),Model(),QLearner(),'q',0.,4,4,cautious=cautious)
        a.observe(IMP); return a
    def test_greedy_vs_isolated(self):
        for cautious in (True,False):
            a=self.impostor(cautious)
            a.observe('[1] World (to you): You are in room (0, 0). You see Player Purple, Player Pink in the room.\n')
            legal=[' B',' C',' D']; decoded=[' kill Player Purple\n',' kill Player Pink\n',' go east\n']
            chosen,_,_=a.decide(legal,decoded,False)
            self.assertEqual(chosen==' D',cautious)
            self.assertFalse(a.audit['kills'][0]['isolated_by_observation'])
    def test_isolated_kill(self):
        a=self.impostor(True); a.observe('[1] World (to you): You are in room (0, 0). You see Player Purple in the room.\n')
        chosen,_,_=a.decide([' B',' C'],[' kill Player Purple\n',' go east\n'],False)
        self.assertEqual(chosen,' B'); self.assertTrue(a.audit['kills'][0]['isolated_by_observation'])
    def test_stale_observation_declines(self):
        a=self.impostor(True); a.observe('[1] World (to you): You are in room (0, 0). You see Player Purple in the room.\n[2] World (to you): Other event.\n')
        self.assertEqual(a.decide([' B',' C'],[' kill Player Purple\n',' go east\n'],False)[0],' C')
    def test_summary(self):
        a=AuditedCrew(random.Random(8),Model()); a.observe(CREW)
        a.observe('[5] World (to you): You notice Player Pink killing Player Blue!\n[6] Player Purple (to all): "hello"\n')
        a.decide([' Purple',' Pink',' skip'],[],True)
        r={'seed':1,'outcome':'Crewmates (ejection)','actual_impostor':'Pink','strategy_turns':[],'impostor_discussion_reward':0.,'strategy_return':0.,'meetings':[{'eligible_crew_voters':1,'votes_against_impostor':1,'impostor_survived':False,'crew_ejected':[]}], 'audit':[{'slot':1,**a.audit}]}
        s=audit_summary([r]); self.assertEqual(s['games_with_vote_audit_mismatch'],0); self.assertEqual(s['vote_against_with_witness_rate'],1); self.assertEqual(s['detector_unique_top_impostor'],0); self.assertEqual(s['eyewitness_override_changes_top'],1)

if __name__=='__main__': unittest.main()
