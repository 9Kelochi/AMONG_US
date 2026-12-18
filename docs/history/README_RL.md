# Strategic Q-learning add-on

Extract this ZIP directly into your existing `AMONG-US` project. This is an add-on, not a replacement game. Keep `opensource/string_env.py` (or its existing supported location), its upstream GPL-3.0 LICENSE, your `agents/policy.py`, `agents/memory.py`, `model.py`, `models/agent.pt`, and the AmongUs-X dataset. No upstream files or trained neural model are overwritten. Retain the original engine's attribution/license and meet its applicable redistribution requirements.

## Run (Windows PowerShell, existing Python 3.13 + PyTorch)

```powershell
py -3.13 train_rl.py --episodes 5 --out models/q_smoke.json --log rl_smoke.jsonl
py -3.13 train_rl.py --episodes 200
py -3.13 evaluate.py --games 100
```

The first command tests integration using separate output files; the second starts a fresh Q-table. GPU is auto-detected; `--device cpu` is supported. Increase episodes or candidate count only after checking results. A 200-game run is a pilot, not a guarantee of convergence. The checkpoint is written after each complete game. Output paths are protected against accidental overwrite; use a different path for subsequent runs or explicitly use `--overwrite` for training outputs. No dataset preprocessing or supervised retraining is needed.

Training seeds default to 10000–10199; evaluation defaults to 20000–20099. Evaluation refuses overlapping seed ranges and mismatched neural checkpoint hashes. `evaluate.py` evaluates four conditions (400 games for `--games 100`) with the same neural crewmates, gameplay/voting policy, frozen neural model, candidate count and matched initial seeds. Each speech uses an independently seeded Torch RNG based on player, game and speech count. Matched initial seeds do not imply identical trajectories. The Q-table is frozen during evaluation. No external model, RWKV, API, or Ollama is involved.

Outputs: `models/strategy_q.json`, `rl_training.jsonl`, `rl_evaluation/summary.json`, four condition JSONL logs. Keep your earlier `agent_results.jsonl` intact; the new fixed-first condition is the primary comparable control because the new experiment uses the same generation protocol and seeds across all four conditions.

## What the code does

- `agents/state.py`: state = (living player count capped at four, first versus later turn, heuristic accusation pressure 0/1/2+). Uses only each agent's own observations and public discussion.
- `agents/actions.py`: draw four candidate sentences from your trained GRU per impostor turn, select first sample, defensive candidate, accusatory candidate, lowest superficial grounding-penalty candidate, or silence. Defensive/accusatory actions are available only when matching text exists. Several actions can select the same utterance. This is candidate reranking, **not** a strategy-conditioned language model or supervised retraining. The filter favors fewer old map references, invalid names, self-addresses and unfinished-looking sentences; it cannot verify factual accuracy or intent.
- `agents/reward.py`: upstream discussion reward * 2/(initial number of crewmates), plus +1 impostor win, -1 crew win, 0 timeout. The simulator can use hidden roles to calculate feedback after decisions; agent state does not expose them. No action update for a game with zero impostor speech opportunities.
- `agents/q_learning.py`: epsilon-greedy tabular Q-learning, alpha=.2, gamma=.9, epsilon annealed from 1 to .1. Discount is per impostor speaking decision, not per game tick. At the next speaking decision, update the previous state/action using accumulated feedback and the maximum Q-value among actually available next actions; terminal update has no bootstrap term.
- `agents/strategy.py`: controller, pending transition tracking and reward attribution.
- `rl_game.py`: unchanged-engine adapter, same movement/voting policy for every condition. Only the impostor's speech selection changes.
- `train_rl.py`: training, checkpoint and logs.
- `evaluate.py`: rates, Wilson intervals, per-strategy counts and exploratory paired exact McNemar tests (unadjusted multiple comparisons). Timeouts count as non-wins. Control conditions: first candidate, silence, random strategy; experimental condition: learned strategy.

The upstream environment rewards changes in summed crewmate suspicion probabilities about the true impostor. That measures influence on the fixed detector, not verified deception or human persuasiveness. The terminal reward is included to avoid optimizing that proxy alone. Inspect the transcripts and report actual win rates as well as reward. A negative result is still a valid result. No claims of improved language grounding or higher win rate can be made until held-out evaluation.

## Verification

Original four tests plus five new tests passed using a protocol fixture and a small randomly initialized checkpoint on Linux CPU. Tests cover strategy availability, state encoding, Q updates, save/load, reward timing, frozen evaluation, and unchanged speaker weights. The exact upstream engine and your actual checkpoint were not present in the test runtime; the adapter was designed against the inspected source and existing working runner. Use the five-episode smoke test to verify real integration. No performance numbers were fabricated.

To rerun tests: `py -3.13 -m unittest discover -s tests -v`.
