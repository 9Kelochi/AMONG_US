"""V2 adapter. The upstream engine and all agent observations stay unchanged."""
import random
from rl_game import ROOT, load_engine, LocalModel
from agents.policy import Agent
from agents.strategy_v2 import StrategyAgentV2
from agents.reward_v2 import meeting_reward

# StringAmogus PhaseType.VOTING_RESULT in the inspected upstream source.
VOTING_RESULT = 7


def voting_snapshot(env):
    """Called immediately before env.step(). Simulator-only feedback bookkeeping."""
    if env.state != VOTING_RESULT:
        return None
    return tuple(bool(p.alive) for p in env.player_state[:env.num_players])


def resolved_meeting(env, before):
    if before is None:
        return None
    if not before[0]:
        return None
    after = tuple(bool(p.alive) for p in env.player_state[:env.num_players])
    votes = dict(env.votes)
    # Single-impostor configuration: index 0 is impostor, all others crew.
    crew_voters = [i for i in range(1, len(before)) if before[i] and i in votes]
    return {'impostor_survived': after[0],
            'crew_ejected': [i for i in range(1, len(before)) if before[i] and not after[i]],
            'votes_against_impostor': sum(votes[i] == 0 for i in crew_voters),
            'crew_votes_cast': sum(votes[i] != -1 for i in crew_voters),
            'eligible_crew_voters': len(crew_voters)}


def play(env, agents, seed, max_steps, quiet=True, seed_speech=None):
    if env.num_imposters != 1:
        raise ValueError('V2 supports exactly one impostor, at upstream index 0')
    counts = [0] * len(agents)
    transcript, meetings = [], []
    raw = 0.0
    impostor = agents[0]
    for t in range(max_steps):
        before = voting_snapshot(env)
        env.step()
        for i, agent in enumerate(agents):
            agent.observe(env.observations[i])
        delta = float(env.discussion_rewards[0])
        raw += delta
        impostor.receive(delta)
        event = resolved_meeting(env, before)
        if event is not None:
            event['step'] = t + 1
            event['shaping_reward'] = meeting_reward(event)
            meetings.append(event)
            impostor.receive_meeting(event)
        if env.done:
            break
        for i, agent in enumerate(agents):
            if not env.actives[i]:
                env.actions[i] = ''
                continue
            legal = list(env.valid_actions[i])
            decoded = list(env.true_valid_actions[i])
            ask = env.ask_probs[i]
            if not legal:
                if seed_speech:
                    seed_speech(seed * 100000 + i * 1000 + counts[i])
                counts[i] += 1
            action, probs, speech = agent.decide(legal, decoded, ask)
            if legal and action not in legal:
                raise RuntimeError('Illegal action')
            env.actions[i] = action
            if ask:
                if probs is None or len(probs) != 7 or abs(sum(probs) - 1) > 1e-5:
                    raise RuntimeError('Invalid survey probabilities')
                env.action_probs[i] = probs
            if speech is not None:
                transcript.append({'speaker': agent.memory.name, 'text': speech})
                if not quiet:
                    print(f'[{t:03}] {agent.memory.name}: {speech or "[silent]"}', flush=True)
    outcome = {0: 'Imposters', 1: 'Crewmates (ejection)', 2: 'Crewmates (tasks)',
               3: 'Timeout'}.get(env.win_type, 'Unknown') if env.done else 'Timeout'
    impostor.finish(outcome)
    return {'seed': seed, 'condition': impostor.condition, 'outcome': outcome,
            'steps': t + 1, 'utterances': sum(bool(x['text']) for x in transcript),
            'impostor_discussion_reward': raw, 'strategy_return': impostor.total_reward,
            'reward_version': 'v2', 'strategy_turns': impostor.log, 'transcript': transcript,
            'meetings': meetings}


def simulate(engine, model, learner, condition, seed, players, candidates, max_steps,
             epsilon=0.0, quiet=True):
    import torch
    random.seed(seed)
    torch.manual_seed(seed)
    env = engine(num_players=players, num_imposters=1, num_observers=0, discussion_turns=8)
    agents = [StrategyAgentV2(random.Random(seed * 100), random.Random(seed * 100 + 99),
                             model, learner, condition, epsilon, candidates, players)]
    agents.extend(Agent(random.Random(seed * 100 + i), model, 'neural') for i in range(1, players))
    return play(env, agents, seed, max_steps, quiet, torch.manual_seed)
