# Agent layer for SocialDeductionLLM

Use this in the existing project root. This is not a new game engine. It contains original AI-assisted agent code and our earlier custom GRU training pipeline. The upstream game remains unchanged; source: https://github.com/SocialDeductionLLM/SocialDeductionLLM/blob/main/src/string_env.py (GPL-3.0). Retain the upstream LICENSE and attribution; comply with GPL-3.0 when distributing combined/modified software. No RWKV, pretrained LLM, Ollama or API is used. Our checkpoint is produced by supervised training from random initialization on AmongUs-X.

## Layout

```
opensource/string_env.py      # existing upstream file, not in this ZIP
opensource/LICENSE            # existing upstream license, not in this ZIP
dataset/AmongUs-X/            # existing data, not in this ZIP
agents/memory.py              # own private observations and current discussion
agents/policy.py              # movement, speech and voting controllers
model.py                      # earlier custom GRU and classifier, compatible weights
prepare.py                    # earlier custom dataset parser
train.py                      # earlier custom supervised training
run_agents.py                 # upstream adapter and results export
```

Extract the contents into the same folder that contains `opensource` and `dataset`. Keep existing data and checkpoints. If you have the previously trained `models/agent.pt`, copy it into the new project's models directory, or use `--model PATH`. The model architecture is unchanged. The only model change is a mask for nonexistent player IDs at generation time. The original source can alternatively be placed at `src/string_env.py`, `SocialDeductionLLM/src/string_env.py`, or `string_env.py` in the project root.

Windows PowerShell, from the project directory:

```
py -3.13 run_agents.py --mode random --games 1 --out random_smoke.jsonl
```

This mode requires no PyTorch, uses the real upstream engine, uses a fixed heuristic movement policy, random voting, and silent discussion. It tests that the engine interface works. It is not a fully random movement policy.

If no checkpoint exists, run the earlier training pipeline (PyTorch required):

```
py -3.13 prepare.py
py -3.13 train.py --epochs 5
```

If you have the existing checkpoint, skip these steps:

```
py -3.13 run_agents.py --games 1 --model models/agent.pt --out neural_smoke.jsonl
```

This generates dialogue from our learned weights and uses the learned detector plus private eyewitness evidence for voting. Players share model weights but keep separate memories. Output is terminal text and JSONL, not a graphical game window. `--mode silent` uses the same detector without speech. `--impostor-mode silent` changes only the impostor's speech behavior, while crewmates remain neural by default. For matched-seed comparisons use separate output filenames:

```
py -3.13 run_agents.py --games 10 --seed 42 --impostor-mode silent --out silent_impostor.jsonl
py -3.13 run_agents.py --games 10 --seed 42 --impostor-mode neural --out neural_impostor.jsonl
```

These comparisons measure the effect of generated speech, NOT reinforcement learning. Results contain outcome, steps, utterance count, dialogue, and upstream discussion rewards. Survey probabilities are normalized in the upstream seven-color order; no hidden role information is sent to opponents. The runner uses upstream slot 0 only for allocating the single impostor's experimental controller and recording its reward. The model sees each speaker's own role and public conversation. Its private eyewitness observations are used by voting but its private movement history is not yet a trained input to speech. Existing AmongUs-X checkpoints were trained on Skeld-style locations; the upstream grid uses coordinates, so hallucinated locations and inconsistent speech remain possible. Masking nonexistent numbered player IDs does not guarantee factual accuracy. Do not claim successful strategic deception until measured.

## Testing and next step

Four local unit tests passed using a mock protocol and a randomly initialized test checkpoint. Real upstream execution and the user's actual trained checkpoint were not tested in this environment (GitHub raw downloads unavailable). No dataset was downloaded again. The new adapter does not contain Q-learning or a communication-strategy reward optimizer yet; implement and evaluate these after confirming actual engine integration and dialogue quality. Keep the upstream engine unchanged for attribution and reproducibility.
