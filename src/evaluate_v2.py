"""Compare V1/V2 and original controls with matched held-out game seeds."""
import argparse
import json
import random
import statistics
from pathlib import Path
from agents.q_learning import QLearner
from evaluate import summarize, paired
from train_rl import digest
from rl_game_v2 import ROOT, load_engine, LocalModel, simulate


def summarize_v2(rows):
    s = summarize(rows)
    meetings = [m for r in rows for m in r['meetings']]
    n = len(meetings)
    votes = sum(m['votes_against_impostor'] for m in meetings)
    eligible = sum(m['eligible_crew_voters'] for m in meetings)
    survived = sum(m['impostor_survived'] for m in meetings)
    s.update(resolved_meetings=n, meetings_survived=survived,
             meeting_survival_rate=survived / n if n else None,
             crew_ejections=sum(len(m['crew_ejected']) for m in meetings),
             crew_votes_against_impostor=votes, crew_vote_opportunities=eligible,
             vote_against_impostor_rate=votes / eligible if eligible else None,
             mean_v2_shaped_return=statistics.mean(r['strategy_return'] for r in rows))
    return s


def paired_reward(control, experimental, seed=121, draws=3000):
    a = {r['seed']: r['impostor_discussion_reward'] for r in control}
    b = {r['seed']: r['impostor_discussion_reward'] for r in experimental}
    if a.keys() != b.keys() or not a:
        raise ValueError('Matched unique seed sets required')
    diffs = [b[k] - a[k] for k in sorted(a)]
    rng = random.Random(seed)
    boot = sorted(statistics.mean(rng.choices(diffs, k=len(diffs))) for _ in range(draws))
    return {'mean_discussion_reward_difference': statistics.mean(diffs),
            'paired_bootstrap_95pct_ci': [boot[int(.025 * draws)], boot[int(.975 * draws) - 1]],
            'bootstrap_resamples': draws}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--games', type=int, default=100)
    p.add_argument('--seed', type=int, default=30000)
    p.add_argument('--model', type=Path, default=ROOT/'models/agent.pt')
    p.add_argument('--q-v1', type=Path, default=ROOT/'models/strategy_q.json')
    p.add_argument('--q-v2', type=Path, default=ROOT/'models/strategy_q_v2.json')
    p.add_argument('--out', type=Path, default=ROOT/'runs/v2_evaluation')
    p.add_argument('--device', choices=['auto','cpu','cuda'], default='auto')
    a = p.parse_args()
    if a.games < 1 or a.seed < 0: p.error('Positive game count and nonnegative seed required')
    if a.out.exists(): p.error('Output directory exists. Choose a new --out.')
    q1, q2 = QLearner.load(a.q_v1), QLearner.load(a.q_v2)
    m1, m2 = q1.metadata, q2.metadata
    if m1.get('reward_version', 'v1') != 'v1' or m2.get('reward_version') != 'v2':
        p.error('Expected original V1 and new V2 checkpoints in the indicated order')
    h = digest(a.model)
    for m in (m1, m2):
        if m['model_sha256'] != h: p.error('Both policies must use the same neural checkpoint')
        if a.seed <= m['seed_end'] and a.seed + a.games - 1 >= m['seed_start']:
            p.error('Evaluation seeds overlap training seeds')
    if any(m1[k] != m2[k] for k in ('players','candidates','max_steps')):
        p.error('V1 and V2 environment settings must match')
    # Previous V1 pilot test seeds should not be used for tuning or repeated final tests.
    if a.seed <= 20099 and a.seed + a.games - 1 >= 20000:
        p.error('Use fresh evaluation seeds outside the original V1 test range 20000–20099')
    matched_training = all(m1[k] == m2[k] for k in ('seed_start','seed_end','episodes_completed')) and q1.alpha == q2.alpha and q1.gamma == q2.gamma
    if not matched_training:
        print('WARNING: V1/V2 training budget, seeds or hyperparameters differ; not a reward-only ablation.', flush=True)
    engine = load_engine()
    model = LocalModel(a.model, a.device)
    a.out.mkdir(parents=True)
    all_rows = {}
    groups = [('first','first',q2),('silent','silent',q2),('random_strategy','random_strategy',q2),('q_v1','q',q1),('q_v2','q',q2)]
    before = (q1.updates, q2.updates)
    for label, condition, q in groups:
        rows = []
        with (a.out/f'{label}.jsonl').open('w', encoding='utf8') as f:
            for i in range(a.games):
                r = simulate(engine, model, q, condition, a.seed+i, m2['players'], m2['candidates'], m2['max_steps'])
                r['condition'] = label
                rows.append(r)
                f.write(json.dumps(r)+'\n'); f.flush()
                if (i+1)%10 == 0 or i+1 == a.games: print(f'{label}: {i+1}/{a.games}', flush=True)
        all_rows[label] = rows
    assert before == (q1.updates, q2.updates), 'Evaluation must not update Q tables'
    result = {'conditions': {k:summarize_v2(v) for k,v in all_rows.items()},
              'paired_v2_vs_controls': {k:{**paired(v, all_rows['q_v2']), **paired_reward(v, all_rows['q_v2'])} for k,v in all_rows.items() if k != 'q_v2'},
              'training_metadata_v1':m1, 'training_metadata_v2':m2,
              'matched_training_budget_and_seeds':matched_training,
              'test_seed_start':a.seed,'test_seed_end':a.seed+a.games-1,
              'note':'All returns are scored using V2 weights for reporting only. Raw discussion reward, win rate, and actual votes are comparable across groups. Timeouts count as non-wins. Paired p-values and bootstrap intervals are exploratory and unadjusted for multiple comparisons. Meeting survival and vote fractions are descriptive and not independent across meetings.'}
    (a.out/'summary.json').write_text(json.dumps(result, indent=2), encoding='utf8')
    print(json.dumps(result, indent=2)); print('Saved:',a.out)

if __name__ == '__main__': main()
