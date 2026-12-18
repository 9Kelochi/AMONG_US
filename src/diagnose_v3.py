"""V3: audit votes and compare greedy vs isolated kills, frozen V1 speech policy."""
import argparse
import json
import random
from pathlib import Path
from agents.audit_v3 import AuditedCrew, AuditedImpostor
from agents.q_learning import QLearner
from rl_game_v2 import ROOT, load_engine, LocalModel, play
from evaluate_v2 import summarize_v2, paired_reward
from evaluate import paired
from train_rl import digest


def simulate(engine, model, q, seed, settings, cautious):
    import torch
    random.seed(seed); torch.manual_seed(seed)
    players = settings['players']
    env = engine(num_players=players, num_imposters=1, num_observers=0, discussion_turns=8)
    agents = [AuditedImpostor(random.Random(seed*100), random.Random(seed*100+99),
        model, q, 'q', 0., settings['candidates'], players, cautious=cautious)]
    agents.extend(AuditedCrew(random.Random(seed*100+i), model) for i in range(1, players))
    row = play(env, agents, seed, settings['max_steps'], True, torch.manual_seed)
    # Ground truth is attached only AFTER the game, in the analysis harness.
    row['condition'] = 'isolated_kill' if cautious else 'greedy_kill'
    row['audit'] = [{'slot': i, 'name': a.memory.name, 'role': a.memory.role, **a.audit}
                    for i,a in enumerate(agents)]
    row['actual_impostor'] = agents[0].memory.name
    if any(a.memory.role != ('impostor' if i == 0 else 'crewmate') or not a.memory.name for i,a in enumerate(agents)):
        raise RuntimeError('Agent identity/role parsing did not match engine slot convention')
    return row


def audit_summary(rows):
    base = summarize_v2(rows)
    n = against = with_witness = witness_against = without_against = detector_top = detector_unique = 0
    override_changes = role_disclosures = audit_vote_mismatches = witnessed_games = 0
    kill_opportunities = kills = crowded_kills = deferred = witness_events = 0
    premeeting_survey_n = premeeting_survey_witness = 0
    for r in rows:
        imp = r['actual_impostor']; local_votes = local_against = 0; saw_any = False
        for a in r['audit']:
            if a['slot'] == 0:
                for k in a['kills']:
                    kill_opportunities += 1
                    kills += int(k['kill_taken'])
                    crowded_kills += int(k['kill_taken'] and not k['isolated_by_observation'])
                    deferred += int(not k['kill_taken'])
                continue
            role_disclosures += sum(bool(x['impostor_names_disclosed']) for x in a['role_messages'])
            witness_events += len(a['witness_events'])
            saw_any |= any(imp in x['names'][:1] for x in a['witness_events'])
            for s in a['surveys']:
                if s['history_turns'] == 0:
                    premeeting_survey_n += 1; premeeting_survey_witness += int(imp in s['witnessed'])
            for v in a['votes']:
                n += 1; local_votes += 1
                chose = v['chosen'] == imp; witnessed = imp in v['witnessed']
                against += int(chose); local_against += int(chose)
                with_witness += int(witnessed); witness_against += int(chose and witnessed)
                without_against += int(chose and not witnessed)
                detector_top += int(imp in v['detector_top'])
                detector_unique += int(v['detector_top'] == [imp])
                override_changes += int(v['detector_top'] != v['final_top'])
        witnessed_games += int(saw_any)
        if (local_votes != sum(m['eligible_crew_voters'] for m in r['meetings']) or
            local_against != sum(m['votes_against_impostor'] for m in r['meetings'])):
            audit_vote_mismatches += 1
    def rate(x,y): return x/y if y else None
    base.update({'audit_crew_vote_decisions': n, 'audit_crew_votes_against': against,
        'crew_votes_with_impostor_eyewitness': with_witness,
        'crew_votes_without_impostor_eyewitness': n-with_witness,
        'votes_against_with_witness': witness_against, 'votes_against_without_witness': without_against,
        'vote_against_with_witness_rate': rate(witness_against,with_witness),
        'vote_against_without_witness_rate': rate(without_against,n-with_witness),
        'detector_top_includes_impostor': detector_top, 'detector_unique_top_impostor': detector_unique,
        'eyewitness_override_changes_top': override_changes,
        'games_with_crew_eyewitness': witnessed_games, 'crew_witness_events': witness_events,
        'empty_history_surveys': premeeting_survey_n,
        'empty_history_surveys_with_impostor_witness': premeeting_survey_witness,
        'crew_role_messages_disclosing_impostor_names': role_disclosures,
        'games_with_vote_audit_mismatch': audit_vote_mismatches,
        'kill_decision_opportunities': kill_opportunities,'kills_selected': kills,
        'nonisolated_kills_selected': crowded_kills,'kill_opportunities_declined': deferred})
    return base


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--games',type=int,default=30); p.add_argument('--seed',type=int,default=40000)
    p.add_argument('--out',type=Path,default=ROOT/'runs/v3_diagnostics')
    p.add_argument('--model',type=Path,default=ROOT/'models/agent.pt')
    p.add_argument('--q',type=Path,default=ROOT/'models/strategy_q.json')
    p.add_argument('--device',choices=['auto','cpu','cuda'],default='auto')
    a=p.parse_args()
    if a.games<1 or a.seed<0: p.error('Positive games and nonnegative seed required')
    if a.out.exists(): p.error('Output directory exists. Use a new --out.')
    q=QLearner.load(a.q); m=q.metadata
    if m.get('reward_version','v1')!='v1': p.error('Use the original V1 Q-table')
    if digest(a.model)!=m['model_sha256']: p.error('Neural checkpoint differs from V1 training')
    end=a.seed+a.games-1
    for lo,hi in [(m['seed_start'],m['seed_end']),(20000,20099),(30000,30099)]:
        if a.seed<=hi and end>=lo: p.error('Use fresh diagnostic seeds')
    engine=load_engine(); model=LocalModel(a.model,a.device); a.out.mkdir(parents=True)
    rows={}; before=q.updates
    for label,cautious in [('greedy_kill',False),('isolated_kill',True)]:
        group=[]
        with (a.out/f'{label}.jsonl').open('w',encoding='utf8') as f:
            for i in range(a.games):
                r=simulate(engine,model,q,a.seed+i,m,cautious); group.append(r)
                f.write(json.dumps(r)+'\n'); f.flush()
                if (i+1)%5==0 or i+1==a.games: print(f'{label}: {i+1}/{a.games}',flush=True)
        rows[label]=group
    assert q.updates==before, 'Q-table changed during evaluation'
    result={'conditions':{k:audit_summary(v) for k,v in rows.items()},
        'paired_isolated_vs_greedy':{**paired(rows['greedy_kill'],rows['isolated_kill']),**paired_reward(rows['greedy_kill'],rows['isolated_kill'])},
        'test_seed_start':a.seed,'test_seed_end':end,'v1_training_metadata':m,
        'note':'Exploratory diagnostic only. Both groups use frozen V1 Q-table and identical original crewmate policy. Only kill selection differs; instrumentation logs detector and eyewitness components. Ground truth added after play. Vote decisions may not all resolve if timeout occurs; inspect mismatch count. Returns scored using V2 weights for reporting only. No detector retraining or grounded speech changes.'}
    (a.out/'summary.json').write_text(json.dumps(result,indent=2),encoding='utf8'); print(json.dumps(result,indent=2)); print('Saved:',a.out)

if __name__=='__main__': main()
