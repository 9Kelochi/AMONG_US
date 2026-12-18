# V4 — Language conditioning and grounded dialogue

## Install
Extract the ZIP into the existing AMONG-US project, which must already contain the V1–V3 updates, upstream `string_env.py`, `models/agent.pt` and `models/strategy_q.json` (the original V1 Q-table). No existing source files or checkpoints are overwritten. No new packages or datasets are required.

PowerShell, from the project root:

```powershell
py -3.13 evaluate_v4.py --games 5 --seed 49000 --out rl_evaluation_v4_smoke
py -3.13 evaluate_v4.py --games 100 --seed 50000 --out rl_evaluation_v4
```

The first command runs 20 fixture-check gameplay trials with your real engine and model. The second runs 400 evaluation games (100 per condition). Use a new output directory if rerunning. The output folder contains `summary.json` plus one JSONL per condition. Upload all five files, or compress the folder. Preserve V1–V3 logs.

## Why V4
V3 used 100 matched games per policy. Greedy versus isolated killing yielded 6% versus 2% impostor wins. Among crewmate voting decisions without an impostor eyewitness observation, the impostor was selected 210/221 (95.02%) versus 224/234 (95.73%) times. The eyewitness override changed the raw detector top suspect in only 4/550 decisions. This makes the language detector and generated speech a more useful diagnostic target than further reward tuning. These results do not prove role leakage or establish why the detector is accurate.

The inspected original `model.py` builds a role-conditioned context (`<crew>` or `<impostor>`) and `Speaker.encode()` adds a projection of that role embedding. The detector consumes the candidate's public utterance tokens, not the true role. The hypothesis is that the speaker creates a recognizable role-dependent language fingerprint. V4 tests this by changing only the role token used for the impostor's speech generation. The agent's actual private role, gameplay actions, voting and memory are unchanged. This is inference-time conditioning using the existing trained GRU, not new training or a detector bypass.

## Factorial design (2 x 2)

| Condition | Impostor generation profile | Both roles' speech realization |
|---|---|---|
| original | Actual role | Original free-form GRU |
| role_mask | Crewmate language profile | Original free-form GRU |
| grounded | Actual role | Observation-grounded hybrid |
| grounded_role_mask | Crewmate language profile | Observation-grounded hybrid |

All groups use the same frozen checkpoint and original V1 Q-table, original greedy gameplay, unchanged crewmate voting and matched initial seeds. The harness logs and compares paired win differences (exact McNemar), paired discussion-reward differences (bootstrap intervals), meeting survival, actual votes, detector accuracy without eyewitness observations, and speech-error patterns. Ground truth is attached only after gameplay for audit. The original model hash must match V1 training. Final evaluation should use new seeds, several independent training runs, and appropriate controls after selecting a design. The V1 Q-table is not reoptimized for V4, so these results measure transfer and diagnostics rather than fully optimized V4 learning.

## Grounded mode
`EvidenceMemory` records private observations with ticks, room coordinates, stationary encounters, witnessed kills and completed tasks. It clears round-local evidence when gameplay restarts. The hybrid speaker samples the GRU's raw text, interprets a simple intent and candidate player, then renders a statement using observed facts or a question. It does not invent an alibi, kill witness or location. An impostor may selectively omit observations; questions are not evidence. Genuine witnessed kills take precedence. Grounded mode applies to both roles rather than degrading crewmate voting. Raw generated candidates and the realized versions are logged separately. This is a deliberately constrained neural/template hybrid, not a fully learned natural-language generator; its outputs can be repetitive and multiple V1 strategy labels may select identical realized text. The original detector was not trained on these templates/grid coordinates, so distribution shift and detector performance are open issues. The lexical error counters are descriptive checks rather than semantic or factual accuracy scores. Detector sigmoid scores are not established calibrated probabilities. No new language model or classifier was trained.

## Testing
27 local tests passed: the 20 previous tests and 7 V4 tests, including a four-condition protocol fixture, exact original generation parity under a fixed seed on a tiny checkpoint, unchanged detector and speaker weights, role input override without role-state modification, private evidence isolation and round reset. The fixture is not the upstream engine. The actual Windows game and trained checkpoint must be verified via the smoke command above.

## Research record
- V1: 200 training + 400 evaluation games. Original 5% win, silent 3%, random strategy 7%, Q-learning 3%; Q-learning had highest mean discussion reward (0.1242).
- V2: 200 training + 500 evaluation games. On matched V2 test seeds, V1 7% wins and V2 3%; discussion reward 0.1481 vs 0.0471. Reward reshaping shifted speech toward defense, without demonstrating improved wins.
- V3: 200 diagnostic games. Avoiding non-isolated kill choices did not solve near-96% voting identification. No direct role disclosure in audited crewmate intro messages. V4 tests role-conditioned language rather than assuming a bug.
- V4: pending real game results. Do not report the experimental fix as a demonstrated performance improvement until those results exist.
