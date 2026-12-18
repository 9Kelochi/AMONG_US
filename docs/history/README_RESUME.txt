V5 checkpoint recovery update
Replace train_rl_v5.py in the existing AMONG-US directory only.
Close other training processes and programs accessing the checkpoint.
Do not delete strategy_q.json.tmp or either training folder.
Run: py -3.13 train_rl_v5.py --episodes 1000 --resume
Use the same seed, episode budget and output directory as the interrupted run.
The newest matching checkpoint (including .tmp) is recovered; an uncommitted
single episode is replayed with the original seed if necessary, with a backup
of the original log. Completed architectures are skipped. The code retries
PermissionError without bypassing atomic file replacement.
After both architectures finish: py -3.13 evaluate_v5.py --games 300
34 tests passed locally, including three recovery tests. Windows file locking
was simulated; the real Windows system and actual trained model were not tested.
