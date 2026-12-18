# Social Deduction AI — V5 Gameplay Demonstration

## Install

Extract this ZIP into the existing `AMONG-US` project root. It contains only new files. The original SocialDeductionLLM `string_env.py`, V1–V5 source code, training results, Q-tables, and `models/agent.pt` stay unchanged. No new Python dependencies are required; use the same Python/PyTorch environment you used for V5.

## Run

```powershell
py -3.13 demo_gameplay.py
```

Defaults: grounded architecture, newly trained V5 Q-policy, seed 71000. The same `rl_game_v5.simulate()` used in the experiments runs one new game; the recorder only reads game state and decisions around the original engine's `step()`. After the simulation finishes, the default browser opens a standalone HTML replay. Press Play to start; the simulation is already complete and the replay can be used without Python, a network connection, or GPU access. If the browser does not open, open `demo_replays/grounded_q_new_71000.html` manually.

```powershell
# Different seed (no outcome is guaranteed)
py -3.13 demo_gameplay.py --seed 71001

# Same initial seed, different policy; compare as illustrative runs
py -3.13 demo_gameplay.py --seed 71000 --policy random_strategy

# Neural-only speech with role masking
py -3.13 demo_gameplay.py --architecture role_mask --seed 71000

# Save without automatically opening a browser
py -3.13 demo_gameplay.py --seed 71002 --no-open
```

Outputs are not overwritten. If a replay already exists, open it or specify another seed / `--out another_demo.html`.

## What the interface displays

- Exact discrete room positions and life/body states from the original grid engine, with color-coded player icons and task progress.
- Public game announcements, actual generated speech, and spectator-only witness events.
- Latest normalized crewmate suspicion survey or final-vote scores, including the original eyewitness override. These scores are not calibrated probabilities of guilt.
- Actual submitted votes, ejections, and game outcome.
- The impostor's most recent speech strategy, its compact Q-state, the available strategy labels, candidate texts and frozen Q-values. Different strategy labels can produce the same message. The inspector explains that control policies do not select by Q-values.
- Play/pause, restart, step forward/back, scrubber, speed selection, jump to the next meeting, and toggle for explicit role labels and private diagnostics. Space and arrow keys work when focus is outside form controls. The role toggle is a presentation aid, not a player-perspective security boundary.

For the 7-minute presentation, generate a replay in advance, keep it locally, open it in your browser and pause just before a meeting. Show the strategy inspector and final vote. This is a qualitative example; report the 300-game evaluation statistics separately, rather than treating one hand-selected example as proof of performance. The output is a replay, not an interactive human-player game or a live training session. The underlying map remains the genuine upstream 3x2 grid, not the commercial Skeld map. Grounded mode is the existing hybrid neural/template system.

## Validation and limitations

- 34 local Python tests passed: the 31 tests present in the V1–V5 update archives plus three new demo tests. The new end-to-end fixture test compared instrumented and uninstrumented V5 outputs for all eight architecture/policy combinations, checked frozen Q-tables, and verified speech, recorded positions, surveys and resolved votes.
- Chromium/Playwright verified replay rendering, step controls, timeline seeking, meeting jump, speed-controlled playback, role hiding, Q-value selection display and final vote/outcome display. The test browser used the HTML content directly because local file navigation is restricted in this environment.
- The original engine source/API was inspected, but its source file could not be downloaded into this test environment. The full upstream game and the user's actual trained checkpoint were not executed here. The end-to-end tests used a small randomly initialized checkpoint and a protocol fixture with spectator fields. Run the command above on the existing Windows project to verify integration.
- Discrete room positions are shown, not interpolated physical walking paths. The recorder does not modify the engine, agent inputs, RNG, model weights, or Q-table. Demo output is separate from the formal 6,300-game research record.

Original engine attribution: https://github.com/SocialDeductionLLM/SocialDeductionLLM (retain the original license in your project). The viewer uses local CSS and JavaScript with no external assets or dependencies.
