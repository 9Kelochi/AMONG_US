# V2: outcome-oriented Q-learning reward ablation

Extract this add-on into the existing `AMONG-US` project. It requires the already working V1 RL update, its original `opensource/string_env.py` (or its existing supported location), and `models/agent.pt`. Do not replace the game engine, dataset, trained language model or V1 files. All V2 Python files have distinct names. The original engine is GPL-3.0; retain its license and attribution. No new packages are needed.

## Run in PowerShell

```powershell
py -3.13 train_rl_v2.py --episodes 5 --out models/q_v2_smoke.json --log rl_v2_smoke.jsonl
py -3.13 train_rl_v2.py --episodes 200 --seed 10000
py -3.13 evaluate_v2.py --games 100 --seed 30000
```

The first command is an integration smoke test, not the experimental training. The second trains a new Q-table with 200 games, matching the V1 training budget and seed range (10000–10199). It does not resume or load the V1 Q-table. The last command evaluates 500 games (100 per condition), including the V1 and V2 policies, on matched fresh seeds 30000–30099. The V1 evaluation seeds 20000–20099 are reserved as prior pilot results. The script checks training/test seed separation, identical neural checkpoint hashes and matching environment settings. If the V1 checkpoint has a different filename, use `--q-v1 PATH`. If the neural checkpoint is elsewhere, pass `--model PATH` to both scripts.

The comparison is a reward-only ablation provided the original V1 code, same model, same environment, training budget, seeds, and hyperparameters are used. Training seed matching does not imply identical trajectories. Evaluation never trains either policy. Output directories and checkpoints are protected against accidental overwrite. V2 training defaults to `models/strategy_q_v2.json` and `rl_training_v2.jsonl`; V2 evaluation defaults to `rl_evaluation_v2/`. Preserve the original `models/strategy_q.json`, `rl_training.jsonl` and `rl_evaluation/`.

After the initial matched experiment, a larger-budget V2 run is optional; use distinct outputs, e.g.:

```powershell
py -3.13 train_rl_v2.py --episodes 1000 --seed 10000 --out models/strategy_q_v2_1000.json --log rl_training_v2_1000.jsonl
```

A different training budget is a separate experiment, not evidence that the reward change alone caused a performance difference. Reserve fresh evaluation seeds and use `--q-v2 models/strategy_q_v2_1000.json --out rl_evaluation_v2_1000 --seed 40000` if evaluating this longer run. Ideally retrain V1 with the same larger budget as a matched control.

## Changed reward only

| Event | V1 | V2 |
|---|---:|---:|
| Impostor game victory | +1 | +5 |
| Crewmate game victory (ejection or tasks) | -1 | -5 |
| Impostor survives resolved vote | 0 | +2 |
| Crewmate ejected in resolved vote | 0 | +2 |
| Each actual crew vote against impostor | 0 | -0.5 |
| Upstream discussion reward | 2 * raw / initial crew count | 0.5 * raw / initial crew count |
| Timeout | 0 | 0 |

V2 includes one terminal penalty for ejection (not a duplicate ejection penalty). The upstream adapter snapshots the voting phase before `step()`, reads resolved ballots and alive-status changes afterward, and credits the most recent speaking decision once. Only the simulator's feedback calculation sees the actual impostor index; the agent's state and candidate selection remain unchanged. Games with no speaking decisions produce no Q update. Survival reward can also be received for tied/skip votes; this may incentivize delay, which should be checked in the results. The weights are an experimental choice, not validated optimal values.

The original three-component state, five strategies, four candidate sentences, frozen GRU/detector, Q-learning hyperparameters and exploration schedule are unchanged. V2 does not fix hallucinated locations or train the speech generator to understand private observations. The next ablation should address state encoding or response grounding separately, only after this run.

## Evaluation and research record

V1 pilot: 200 training games, 374 updates, 11 observed states. Evaluation: original neural 5/100 wins and raw discussion reward 0.05369; silent 3/100 and approximately 0; random strategy 7/100 and 0.07298; Q V1 3/100 and 0.12421. These were observed pilot results, not proof of improved win rate. V2 results are not yet measured.

The V2 evaluator records win rate and Wilson intervals, raw discussion reward, strategy counts, actual crew votes against the impostor, meeting survival, and crew ejections. It includes paired exact McNemar tests for wins and a seeded paired bootstrap interval for mean discussion reward difference (exploratory, no multiple comparison correction). Meeting fractions are descriptive, not independent observations. All groups are scored with V2 reward weights for a common descriptive shaped return; this is NOT the original V1 training reward. Prefer raw discussion reward, actual voting and game outcomes when comparing conditions. Save all outputs for the 15-page report and 7-minute presentation. Report AI assistance and open-source provenance accurately.

## Tests and limitations

14 tests passed on Linux CPU (9 existing tests and 5 new tests), including simulated voting events, reward timing, terminal feedback, and frozen evaluation. Upstream code interface was inspected earlier, but the actual upstream source was not present in the execution container. Its direct download is unavailable here. The real engine, Windows GPU and user's checkpoint are not tested by this patch; the smoke run verifies integration locally. The fixture is not research gameplay and no V2 performance claim is made.

Run tests with `py -3.13 -m unittest discover -s tests -v` if the original tests are present.
