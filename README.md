# Strategic Communication in Multi-Agent Social Deduction Games

Final Project — CSC 44800: Artificial Intelligence, The City College of New York.

## Dataset

[AmongUs-X](https://huggingface.co/datasets/Among-us-X/AmongUs-X)

Download the dataset and place it in `data/raw/AmongUs-X/`.

## Open-Source Game Engine

[SocialDeductionLLM](https://github.com/SocialDeductionLLM/SocialDeductionLLM)

License: GPL-3.0

## Installation

Python 3.13 is recommended. Open PowerShell in the project folder:

```powershell
py -3.13 -m pip install -r requirements.txt
```

## Gameplay Demonstration

View a saved game:

```powershell
Invoke-Item .\replays\grounded_q_new_71000.html
```

Generate a new game:

```powershell
py -3.13 src/demo_gameplay.py
```

## Evaluation

```powershell
py -3.13 src/evaluate_v5.py --games 300 --seed 70000
```

## Reinforcement Learning

```powershell
py -3.13 src/train_rl_v5.py --episodes 1000 --seed 60000
```

## Dataset Preparation and Supervised Training

```powershell
py -3.13 src/prepare.py
py -3.13 src/train.py --data runs/processed/meetings.jsonl --epochs 5
```