# V3 — Voting audit and impostor gameplay ablation

## Research record

V1 trained 200 games and evaluated 400 games (100 per condition). On its original held-out seeds 20000–20099, V1 won 3% of games with mean discussion reward 0.1242; the unfiltered neural baseline won 5% with reward 0.0537. V2 trained 200 games and evaluated 500 games on seeds 30000–30099. In that matched comparison, V1 won 7%, V2 won 3%, and their mean discussion rewards were 0.1481 and 0.0471, respectively. V2 received all 270 eligible crew votes against it. These are descriptive pilot results; the V1/V2 win-rate difference was not statistically significant (paired exact McNemar p=0.125). V3 is a new exploratory diagnostic, not a replication of the earlier evaluation.

## Source audit

Original project files `agents/policy.py`, `agents/memory.py`, `rl_game_v2.py` and upstream SocialDeductionLLM `src/string_env.py` were inspected. The original gameplay policy prioritizes legal kill actions over movement. The engine tells living nearby bystanders when they witness a kill. The existing neural detector outputs sigmoid scores; a witnessed suspect is then assigned score 10, and the vote selects the highest scoring eligible candidate. Consequently, eyewitness evidence can override all neural scores. This is not a confirmed explanation for the observed near-unanimous votes, which is why the audit records both components.

## Install

Extract this ZIP into the existing AMONG-US project. It contains only new files, no model weights, training dataset, or upstream engine. Requires the original agents, V1 and V2 patches, and the original `models/strategy_q.json` (V1) and `models/agent.pt`.

Run from the AMONG-US root in PowerShell:

```powershell
py -3.13 diagnose_v3.py --games 5 --seed 39000 --out rl_diagnostics_v3_smoke
py -3.13 diagnose_v3.py --games 100 --seed 40000 --out rl_diagnostics_v3
```

Smoke test = 10 total games. Main diagnostic = 200 total games. Use a new output directory if rerunning. The script checks the V1 checkpoint's neural-model hash and excludes the previous training and evaluation seed ranges. No retraining occurs.

## Experimental conditions

- `greedy_kill`: frozen V1 speech strategy; identical original movement, kill and voting policies, with logging.
- `isolated_kill`: same frozen V1 strategy and neural weights; same crew; impostor declines a kill if there are multiple legal targets or another observed living player nearby. A current private room observation is required. No hidden positions or roles are read by the agents. It is an observation-based heuristic, not a guarantee of no witnesses. When declining a kill, original movement preferences are used. The existing engine always has non-kill options in gameplay.

Both conditions use matched initial seeds. Each policy may change later gameplay, so later states are not guaranteed identical. V2's existing simulator feedback adapter is reused only for measurement; the Q-table is frozen, and shaped returns are computed for reporting only. Both conditions use the same original language generator, detector, voting rule and state representation. The game engine is unmodified.

## What the outputs mean

`rl_diagnostics_v3/summary.json`: compare win rates, meeting survival, actual votes against the impostor, votes with and without direct eyewitness evidence, number of votes where the neural detector alone uniquely ranked the impostor first, number of occasions the eyewitness override changed the top-ranked set, crew eyewitness events, kill decisions, and vote audit mismatches.

`greedy_kill.jsonl` and `isolated_kill.jsonl`: per-game transcript, strategies, meetings, individual votes and surveys, raw classifier scores and final scores, eyewitness evidence, legal kill opportunities and selected actions. Simulator-only ground truth is attached to the record after play. Crew role-introduction messages are checked for direct disclosure of impostor names; this is a targeted check, not a complete security/information-flow proof. The raw detector scores are re-evaluated in frozen eval mode only when an eyewitness override is present; no sampling is involved. Empty-history scores are uniform rather than neural predictions. Vote choices are cross-checked against the existing meeting tally; any mismatch needs investigation before interpreting results (e.g. unresolved voting at a timeout).

The cautious policy is a heuristic, not learned RL. It may reduce kills or cause more task losses. Do not select or claim a final winner based on this exploratory experiment alone. Grounded language generation, robust observation parsing, richer Q-state design and retraining are deliberately deferred until we identify the bottleneck. If eyewitness-free crew still vote almost exclusively against the impostor, audit the classifier and history parsing next. If cautious movement substantially reduces eyewitness evidence, retrain and evaluate speech strategies under the improved game policy on fresh seeds.

## Testing

20 local unit tests passed (14 earlier tests + 6 new tests). Tests cover preservation of original votes under instrumentation, separation of surveys and actual votes, score attribution, isolation checks, stale observations, and summary reconciliation. Existing tests use protocol fixtures and a small randomly initialized checkpoint. The upstream engine was inspected via its repository but was not executable in the local test environment; the user's actual Windows project, GPU and trained checkpoint have not been tested with this update. Run the smoke test before the full diagnostic.

## Research provenance

Upstream: https://github.com/SocialDeductionLLM/SocialDeductionLLM/blob/main/src/string_env.py — retain the original GPL-3.0 license. Custom agent and diagnostic code developed with AI assistance. No upstream language model, pretrained weights or remote inference API used by this update.
