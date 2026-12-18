"""V5 experiment adapter: fixed language architecture, learn only speech strategy."""
import random
from collections import Counter
from statistics import mean
from agents.language_v4 import EvidenceMemory, problems
from agents.audit_v3 import AuditedCrew
from agents.strategy_v5 import StrategyAgentV5
from rl_game_v2 import ROOT, load_engine, play
from evaluate_v4 import summarize as summarize_v4

ARCHITECTURES = {'role_mask': (True, False), 'grounded': (False, True)}
POLICIES = ('first', 'random_strategy', 'q_v1', 'q_new')
# Reserve previous formal experiments and smoke tests, plus early baseline seeds.
USED_SEEDS = [(42,141),(10000,10199),(20000,20099),(30000,30099),
              (39000,39004),(40000,40099),(49000,49004),(50000,50099)]


def check_seeds(start, count, ranges=()):
    if start < 0 or count < 1:
        raise ValueError('Require nonnegative seed and positive game count')
    end = start + count - 1
    for lo, hi in [*USED_SEEDS, *ranges]:
        if start <= hi and end >= lo:
            raise ValueError(f'Seeds {start}–{end} overlap reserved range {lo}–{hi}')


def simulate(engine, model, q, seed, settings, architecture, condition, epsilon=0.):
    import torch
    if architecture not in ARCHITECTURES or condition not in (*POLICIES, 'train'):
        raise ValueError('Unsupported architecture or policy')
    random.seed(seed); torch.manual_seed(seed)
    model.mask_role, model.grounded = ARCHITECTURES[architecture]
    n = settings['players']
    env = engine(num_players=n, num_imposters=1, num_observers=0, discussion_turns=8)
    agents = [StrategyAgentV5(random.Random(seed*100), random.Random(seed*100+99),
                              model, q, condition, epsilon, settings['candidates'], n,
                              cautious=False)]
    agents.extend(AuditedCrew(random.Random(seed*100+i),model) for i in range(1,n))
    for agent in agents:
        agent.memory = EvidenceMemory()
    row = play(env, agents, seed, settings['max_steps'], True, torch.manual_seed)
    row.update(architecture=architecture, condition=condition, reward_version='v1',
               actual_impostor=agents[0].memory.name)
    if any(not a.memory.name or a.memory.role != ('impostor' if i==0 else 'crewmate')
           for i,a in enumerate(agents)):
        raise RuntimeError('Agent identity or role parsing mismatch')
    row['audit'] = [{'slot':i,'name':a.memory.name,'role':a.memory.role,**a.audit,
                     'speech_candidates':a.memory.speech_audit} for i,a in enumerate(agents)]
    by_name = {a.memory.name:a.memory for a in agents}
    for turn in row['transcript']:
        m=by_name[turn['speaker']]
        turn.update(problems=problems(turn['text'],m),role=m.role)
    # play() logs V2 meeting rewards for reporting, not for Q-learning.
    return row


def summarize(rows):
    s = summarize_v4(rows)
    s['mean_v1_shaped_return'] = s.pop('mean_v2_shaped_return')
    turns = [t for r in rows for t in r['strategy_turns']]
    s['mean_distinct_nonempty_responses'] = mean(t['distinct_nonempty_responses'] for t in turns) if turns else None
    s['turns_with_multiple_distinct_nonempty_responses'] = sum(t['distinct_nonempty_responses']>1 for t in turns)
    s['turns_with_one_or_zero_distinct_nonempty_responses'] = sum(t['distinct_nonempty_responses']<=1 for t in turns)
    s['wins_without_resolved_meeting'] = sum(r['outcome']=='Imposters' and not r['meetings'] for r in rows)
    s['wins_with_resolved_meeting'] = sum(r['outcome']=='Imposters' and bool(r['meetings']) for r in rows)
    s['strategy_availability'] = dict(Counter(a for t in turns for a in t['available']))
    return s


def frozen_snapshot(q):
    return q.updates, {state:dict(values) for state,values in q.q.items()}


def settings_from_v1(q, checkpoint_hash):
    m=q.metadata
    if m.get('reward_version','v1')!='v1' or m.get('architecture'):
        raise ValueError('Use the original V1 Q-table as reference')
    if m['model_sha256'] != checkpoint_hash:
        raise ValueError('Neural checkpoint differs from V1 training')
    return {k:m[k] for k in ('players','candidates','max_steps','model_sha256')}
