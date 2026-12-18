"""V2 outcome-oriented reward shaping; training feedback, never policy inputs."""

WEIGHTS = {'discussion': 0.5, 'meeting_survival': 2.0,
           'crew_ejection': 2.0, 'vote_against_impostor': -0.5,
           'impostor_win': 5.0, 'crew_win': -5.0, 'timeout': 0.0}


def discussion_reward(raw, n_players):
    """Upstream reward is a sum across crewmates; normalize by initial crew count."""
    return WEIGHTS['discussion'] * float(raw) / max(1, n_players - 1)


def meeting_reward(event):
    """One resolved vote, not each tick. Ejection loss is charged only at terminal."""
    return (WEIGHTS['meeting_survival'] * int(event['impostor_survived'])
            + WEIGHTS['crew_ejection'] * len(event['crew_ejected'])
            + WEIGHTS['vote_against_impostor'] * event['votes_against_impostor'])


def terminal_reward(outcome):
    if outcome == 'Imposters':
        return WEIGHTS['impostor_win']
    if outcome.startswith('Crewmates'):
        return WEIGHTS['crew_win']
    return WEIGHTS['timeout']
