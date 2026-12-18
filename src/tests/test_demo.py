import json, tempfile, unittest
from pathlib import Path
from types import SimpleNamespace
from test_language_v4 import ProtocolFixture
from agents.memory import COLORS
from agents.q_learning import QLearner
from agents.language_v4 import LanguageV4
from rl_game_v5 import simulate,frozen_snapshot
from demo_gameplay import Recorder,render

class VisualFixture(ProtocolFixture):
    """Existing protocol fixture plus spectator fields matching the upstream API."""
    def __init__(self,*a,**kw):
        super().__init__(*a,**kw)
        self.width=3;self.height=2;self.world_time=0;self.player_names=['Player '+n for n in COLORS]
        self.actives=[False]*4;self.valid_actions=[[] for _ in range(4)];self.true_valid_actions=[[] for _ in range(4)];self.ask_probs=[False]*4
        for i,p in enumerate(self.player_state):
            p.name=COLORS.index(self.names[i]);p.ptype=int(i!=0);p.killed_recently=False;p.x_loc=i%3;p.y_loc=i//3;p.old_x_loc=p.x_loc;p.old_y_loc=p.y_loc;p.subphase=0;p.timer=0;p.task_list=[] if i==0 else [SimpleNamespace(done=False)]
    def step(self):
        t=self.t;super().step();self.world_time=self.t
        if 1<=t<=4:self.state=5
        if t==0:self.player_state[0].x_loc=1
        if t==1:
            self.observations[0]+='[1] World (to all): The discussion period is beginning.\n'

class DemoTests(unittest.TestCase):
    def test_instrumentation_preserves_results_and_records_votes_and_speech(self):
        import torch
        from model import Vocabulary,Speaker,Detector,SPECIAL,PLAYERS
        torch.manual_seed(1)
        v=Vocabulary(SPECIAL+PLAYERS+list(map(str,range(10)))+['i','saw','in','room','.']);s=Speaker(len(v.words),8,12);d=Detector(len(v.words))
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'fixture.pt';torch.save({'vocab':v.words,'config':{'embedding':8,'hidden':12,'context':64,'reply':12},'speaker':s.state_dict(),'detector':d.state_dict()},p)
            model=LanguageV4(p,'cpu',8);q=QLearner();settings={'players':4,'candidates':4,'max_steps':20};before=frozen_snapshot(q)
            for arch in ('grounded','role_mask'):
                for policy in ('q_new','first','random_strategy','q_v1'):
                    expected=simulate(VisualFixture,model,q,123,settings,arch,policy)
                    r=Recorder(VisualFixture);actual=simulate(r.factory,model,q,123,settings,arch,policy)
                    self.assertEqual(expected,actual);self.assertEqual(before,frozen_snapshot(q))
                    data=r.payload(actual,q,arch,policy);self.assertEqual(data['steps'],len(data['frames']));self.assertEqual(len([s for f in data['frames'] for s in f['speeches']]),4)
                    self.assertEqual(len(data['frames'][-1]['votes']),4);self.assertEqual(data['frames'][-1]['deaths'],[{'name':'Red','kind':'ejected'}]);self.assertEqual(len(data['frames'][-1]['surveys']),4)
                    imp=[s for f in data['frames'] for s in f['speeches'] if s['role']=='Impostor'];self.assertEqual(len(imp),1);self.assertIn('choices',imp[0]);self.assertEqual(data['frames'][0]['players'][0]['x'],1)
            if __import__('os').environ.get('DEMO_FIXTURE_HTML'):
                out=Path(__import__('os').environ['DEMO_FIXTURE_HTML']);out.write_text(render(data,(Path(__file__).resolve().parents[1]/'demo_viewer.html').read_text(encoding='utf8')),encoding='utf8')
    def test_html_script_escape(self):
        html=render({'x':'</script><img src=x>'},'<script>const D=/*__REPLAY_DATA__*/;</script>')
        self.assertNotIn('<img',html);self.assertEqual(html.count('</script>'),1)
    def test_template(self):
        with self.assertRaises(ValueError):render({},'missing')
if __name__=='__main__':unittest.main()
