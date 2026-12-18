# V5 — Learning after language-architecture repair

## Installation and execution (Windows PowerShell)

Extract this ZIP into the existing AMONG-US project. It is an additive patch and requires the previous Agents, V1, V2, V3 and V4 updates, the original upstream `string_env.py`, the original `models/agent.pt` and V1 `models/strategy_q.json`. It does not contain or modify the game engine, dataset, neural checkpoint or prior results. No new dependencies are required.

Smoke test (two fresh Q-tables, five episodes per architecture, then four evaluation policies per architecture on five different seeds):

```powershell
py -3.13 train_rl_v5.py --episodes 5 --seed 59000 --out rl_training_v5_smoke
py -3.13 evaluate_v5.py --games 5 --seed 59010 --training rl_training_v5_smoke --out rl_evaluation_v5_smoke
```

Full experiment:

```powershell
py -3.13 train_rl_v5.py --episodes 1000
py -3.13 evaluate_v5.py --games 300
```

The full experiment runs 2,000 training games and 2,400 evaluation games. If compute time is limited, run `--episodes 200` and `--games 100` instead, using distinct output folders if you later run a larger experiment. Record the actual budget. Do not tune the policy using the final evaluation results and then treat the same seeds as a new independent test. Use `--architecture role_mask` or `--architecture grounded` to run a single architecture; train both with identical seed and episode settings for the combined comparison. Every architecture directory must be new; no automatic resume. If interrupted after completing one architecture, run the missing architecture separately using the same options. Checkpoints are saved after every episode, but incomplete training is rejected for final evaluation. Choose a new output directory to restart an interrupted architecture.

Upload `rl_evaluation_v5/summary.json`, the two `rl_training_v5/<architecture>/training.jsonl` files and the two `rl_training_v5/<architecture>/strategy_q.json` files (retain folder names in a ZIP). Ideally include the full evaluation directory to enable transcript, vote and candidate-level analysis. No dataset or neural weights needed.

## Research record (15-page report, 7-minute presentation)

Research question: Can tabular reinforcement learning improve strategic communication and winning in a multi-agent social deduction game? The game is the open-source SocialDeductionLLM StringAmogus engine (`src/string_env.py`); the supervised GRU speaker and neural detector were custom-developed with AI assistance, trained from random initialization on AmongUs-X logs, and are not pretrained language models. Preserve upstream license and cite upstream and dataset in report.

Previous experiments (actual supplied results, not new V5 results):

- V1: 200 training games, 400 evaluations, Q-learning 3% win rate vs random strategy 7%; discussion reward 0.1242 vs 0.0730. 374 updates. Test seeds 20000–20099.
- V2: 200 training games, 500 evaluations; reward shaping changed strategy behavior but did not improve win rate. On fresh seeds V1 7%, V2 3%; V1 mean discussion reward 0.1481 vs V2 0.0471. Test seeds 30000–30099.
- V3: 200 evaluation games; greedy vs isolated kill 6% vs 2% wins. Nonwitness votes against impostor 95.02% and 95.73%. Killing policy was not the main explanation for the high identification rate. Test seeds 40000–40099.
- V4: 400 evaluation games; original 10% wins, role mask 64%, grounded 75%, combined 73%. Nonwitness unique-top detector accuracy 93.83%, 36.76%, 12.89%, 16.08%. Role masking alone strongly supports the role-conditioning artifact hypothesis. Grounding removed detected text-pattern errors but may degrade classifier performance because its input distribution changed. Both roles use grounded speech in those conditions. No new Q-learning occurred in V4. Test seeds 50000–50099. All figures above are within their respective experiments, not comparable as a single matched dataset.
- Total through V4: 1,900 formal games, excluding initial and smoke tests.

## V5 methodology

Two architectures from V4: (1) role_mask: impostor generates using crewmate language profile, all other speech and voting unchanged; (2) grounded: both roles use the hybrid GRU-intent/observation-template realization, with original role input. The original detector and gameplay policy stay frozen. Each receives its own empty Q-table. V1 reference Q-table is used only for evaluation. This is a strategy learning experiment, not neural-network fine-tuning.

Same V1 compact state: number of living players capped at 4, own-turn indicator, public accusation pressure capped at 2. Five candidate-selection labels: unfiltered, defend, accuse, grounding_filter, silent. Four candidate generations per turn (from V1 metadata). Some strategies unavailable, and labels can select identical realized messages; V5 logs available texts and distinct nonempty response counts rather than assuming independent options. This is especially important in grounded mode.

Q-learning: alpha 0.2, gamma 0.9 (read from reference checkpoint); epsilon linearly decays from 1.0 to 0.1. Reward is V1: 2 × raw discussion reward / initial crew count, plus terminal +1 win, -1 crew win, 0 timeout. The code only assigns rewards to pending speech decisions, so games with no speech provide no Q-update. Actual meeting outcomes are logged but not added to training rewards. V2-style meeting reward appears in the underlying meeting log for historical reporting only. No hidden game state is included in the decision state; ground-truth discussion rewards are simulator feedback.

Train on seeds 60000–60999 for each architecture; evaluate on seeds 70000–70299, paired across all conditions. Use original checkpoint hash, player count, candidate count and step limit. New training and evaluation directories are separate. The evaluator checks the checkpoint hash, metadata, completion and known seed overlaps, and verifies Q-tables stay frozen. `first` = choose the first candidate; `random_strategy` = uniform over available strategy labels; `q_v1` = greedy original Q-table; `q_new` = greedy newly trained table. Each receives the same candidate mechanism and uses a separate seeded strategy RNG. No claim that matching seeds makes all subsequent gameplay identical, as actions alter the trajectory.

Primary endpoint: within each architecture, paired win rate of q_new versus random_strategy. Exact McNemar p-values Holm-adjusted across the primary architecture comparisons in the run. Secondary comparisons against first and q_v1, paired bootstrap intervals for discussion reward, voting diagnostics, speech quality and candidate redundancy are exploratory. Record meeting survival and wins with/without resolved meetings; do not infer communication causality merely from these descriptive counts. Timeouts count as non-wins. No independent-vote assumption.

Interpretation limits: one trained Q-table per architecture, not independent training replicates. V1 reference had fewer training episodes and a different language environment, so that comparison cannot separate budget from architecture adaptation. The grounded mode changes the crewmates' dialogue and may exploit a distribution mismatch in the frozen detector; high win rate is not proof of superior general deception. The role-mask architecture is the cleaner primary setting for original neural conversation, but also exploits a learned fingerprint. No direct comparison with human players, no calibrated detector probabilities, and no guarantee of better win rates. No RL improvement has been demonstrated in V5 until actual results are evaluated. The planned 1,000 episodes/300 test games per condition were chosen as a practical experimental budget, not via a power calculation.

## Verification

31 tests passed in the local Python 3.13 environment: the 27 previous tests plus 4 new V5 tests covering V1 reward equivalence, duplicate response logging, reserved seed checks, Holm adjustment, and end-to-end train/evaluate on both architectures with a small random neural checkpoint and an interface fixture. No real upstream game engine or user's trained weights were available locally; run the smoke test before the full experiment.
