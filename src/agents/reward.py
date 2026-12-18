"""Use upstream discussion reward plus terminal game outcome."""

def discussion_reward(raw, n_players):
    # Upstream aggregates change in crew suspicion of the actual impostor.
    # Divide by initial crew size to keep the magnitude comparable across games.
    return 2.0 * float(raw) / max(1,n_players-1)

def terminal_reward(outcome):
    if outcome=='Imposters': return 1.0
    if outcome.startswith('Crewmates'): return -1.0
    return 0.0  # timeouts are neither wins nor losses in the reward
