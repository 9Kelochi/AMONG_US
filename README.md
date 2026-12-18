# Strategic Communication in Multi-Agent Social Deduction Games

Final course project — Artificial Intelligence (CSC 44800), The City College of New York.

## Quick start (Windows PowerShell)

Extract into a **new folder**, not on top of the original project. Open PowerShell in `AMONG-US-Final`. Python 3.13 and PyTorch are required for new simulations or training. If your existing Python environment already ran V5, use it; do not reinstall a working GPU build. For a fresh CPU environment:

```powershell
py -3.13 -m pip install -r requirements.txt
```

For GPU acceleration, use the CUDA-enabled PyTorch build compatible with your system from https://pytorch.org/get-started/locally/. The historical exact PyTorch version was not saved; the reorganized system was verified on Python 3.13.5 and PyTorch 2.10.0+cpu.

### View a saved demo (no Python, GPU, or internet required)

```powershell
Invoke-Item .\replays\grounded_q_new_71000.html
```

The second grounded replay (`grounded_q_new_71001.html`) illustrates an eyewitness being voted out. The role-mask and random-strategy replays provide comparisons. Roles and suspicion scores are spectator information; replay instrumentation does not feed them back to the agents.

### Generate a new demo using the existing trained checkpoint

```powershell
py -3.13 src/demo_gameplay.py
```

Use a new seed, or specify another `--out` if the default replay already exists. New replays are placed under `runs/demo_replays/`. For terminal-only generation, add `--no-open`. No new training is required.

### Verify preserved results and run the test suite

```powershell
py -3.13 src/verify_results.py
$env:PYTHONPATH = "src"
py -3.13 -m unittest discover -s src/tests -v
```

The result verifier checks the 6,300 formal games for expected seed sequences, summary counts, win rates, mean discussion rewards and checkpoint metadata. It does not retrain or overwrite the archived results. See `docs/verification/` for the actual organization-stage tests.

### Reproduce the final evaluation (optional)

```powershell
py -3.13 src/evaluate_v5.py --games 300 --seed 70000
```

This reads the archived V5 checkpoints and produces new outputs in `runs/v5_evaluation/`. These are reproductions on the original test seeds, not independent new evidence. To test the pipeline cheaply, use `--games 2 --seed 80000 --out runs/v5_eval_smoke`. The original CPU/GPU environment may produce different numerical samples, so exact replay of all results across hardware is not guaranteed.

### Train new V5 policies (optional)

```powershell
py -3.13 src/train_rl_v5.py --episodes 1000 --seed 60000
py -3.13 src/evaluate_v5.py --games 300 --seed 70000 --training runs/v5_training --out runs/v5_retrained_evaluation
```

The training command creates `runs/v5_training/` with both architectures. If interrupted, repeat the training command with `--resume` and exactly the same settings. Original V5 weights and training logs in `results/v5/training/` are not modified by default. For genuinely independent replication, choose unused train and test seeds and document the new run.

### Earlier experiments (optional)

```powershell
py -3.13 src/run_agents.py --games 1
py -3.13 src/evaluate.py --games 100
py -3.13 src/evaluate_v2.py --games 100
py -3.13 src/diagnose_v3.py --games 100
py -3.13 src/evaluate_v4.py --games 100
```

Original checkpoint files are used by default. All output paths default to `runs/`. For earlier training, `src/train_rl.py` and `src/train_rl_v2.py` write separate checkpoints/logs into `runs/v1/` and `runs/v2/` respectively; pass the newly created Q-table to the evaluator explicitly if needed (`--q` for V1; `--q-v2` for V2).

### Recreate supervised weights (optional)

The processed dataset is already present in `data/processed/meetings.jsonl`; it is sufficient for supervised training. To train a fresh model without touching the original checkpoint:

```powershell
py -3.13 src/train.py --epochs 5
```

Output: `runs/supervised/`. To redo raw preprocessing, first supply your separate copy of the AmongUs-X raw logs under `data/raw/AmongUs-X/`, then:

```powershell
py -3.13 src/prepare.py
py -3.13 src/train.py --data runs/processed/meetings.jsonl --out runs/supervised_reprocessed --epochs 5
```

The original Q-tables are bound to the exact original neural checkpoint hash. New supervised weights require new corresponding RL training rather than silently reusing those Q-tables.

## Attribution and submission notes

- Third-party engine: https://github.com/SocialDeductionLLM/SocialDeductionLLM ; original file `src/string_env.py` in that repository, included here at `opensource/string_env.py`. The accompanying GPL-3.0 license is retained at `opensource/LICENSE.txt`. Follow applicable GPL distribution obligations for the combined software.
- Dataset: AmongUs-X logs. The original source URL, exact dataset version and dataset license are not recorded in the supplied archive; verify and add these details to your final report before submission or redistribution. The original raw data was not in the upload. The processed file contains source-derived utterances: confirm its distribution terms before publishing the archive.
- Original contribution: custom AI-assisted agent layer, supervised model training, Q-learning experiments, diagnostic analysis, language adaptation, and replay interface. The environment and dataset are not original contributions.
- This is a private working/submission-preparation archive, not a declaration that all included third-party data or model artifacts may be publicly redistributed. Review the course's AI-use and source attribution requirements.
