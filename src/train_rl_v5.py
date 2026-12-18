"""Train independent V5 Q-tables, with checkpoint recovery on Windows."""
import argparse, json, time, shutil
from pathlib import Path
from agents.language_v4 import LanguageV4
from agents.q_learning import QLearner
from rl_game_v5 import ROOT, load_engine, ARCHITECTURES, check_seeds, simulate, settings_from_v1
from train_rl import digest


def retry_io(operation):
    """Retry sharing/permission errors without disabling atomic replacement."""
    for attempt in range(9):
        try:
            return operation()
        except PermissionError:
            if attempt == 8:
                raise
            time.sleep(min(.25 * 2**attempt, 2.0))


def recover(out, metadata, alpha, gamma):
    log = out / 'training.jsonl'
    ckpt = out / 'strategy_q.json'
    pending = out / 'strategy_q.json.tmp'
    lines = log.read_text(encoding='utf8').splitlines()
    rows = [json.loads(line) for line in lines]
    for i, row in enumerate(rows):
        if (row.get('episode') != i+1 or row.get('seed') != metadata['seed_start']+i
                or row.get('architecture') != metadata['architecture'] or row.get('condition') != 'train'):
            raise ValueError(f'{log}: training record {i+1} does not match requested experiment')
    if len(rows) > metadata['episodes_requested']:
        raise ValueError('Existing log exceeds requested training budget')
    valid = []
    for path in (ckpt, pending):
        if not path.exists():
            continue
        try:
            q = QLearner.load(path)
            n = q.metadata['episodes_completed']
            if (not isinstance(n, int) or not 1 <= n <= len(rows)
                    or any(q.metadata.get(k) != v for k,v in metadata.items())
                    or q.metadata.get('seed_end') != metadata['seed_start']+n-1
                    or (q.alpha,q.gamma) != (alpha,gamma)
                    or q.updates != rows[n-1]['q_updates'] or len(q.q) != rows[n-1]['q_states']):
                continue
            valid.append((n, path, q))
        except (ValueError, KeyError, TypeError, IndexError, UnicodeError):
            continue
    if valid:
        n, path, q = max(valid, key=lambda x:x[0])  # prefer committed checkpoint for ties
    elif not ckpt.exists() and not pending.exists() and len(rows) <= 1:
        n, path, q = 0, None, QLearner(alpha,gamma)
    else:
        raise ValueError(f'{out}: no valid matching checkpoint; preserve the folder and inspect it before restarting')
    if len(rows)-n > 1:
        raise ValueError('Checkpoint is more than one episode behind the log; refusing automatic recovery')
    if path == pending:
        retry_io(lambda: pending.replace(ckpt))
        print(f'{metadata["architecture"]}: recovered pending checkpoint at episode {n}',flush=True)
    if len(rows)>n:
        # The old launcher writes the log before the Q-table. Back up the log before
        # discarding an uncommitted record, then replay that episode with its original seed.
        backup = log.with_name(f'training.before_resume_{time.time_ns()}.jsonl')
        retry_io(lambda: shutil.copy2(log,backup))
        tmp = log.with_suffix('.resume.tmp')
        retry_io(lambda: tmp.write_text(''.join(line+'\n' for line in lines[:n]),encoding='utf8'))
        retry_io(lambda: tmp.replace(log))
        print(f'{metadata["architecture"]}: will replay uncommitted episode {n+1}; original log backed up to {backup.name}',flush=True)
    return q,n,sum(r['outcome']=='Imposters' for r in rows[:n])


def train(engine, model, architecture, settings, out, episodes, seed, alpha=.2, gamma=.9, resume=False):
    metadata={**settings,'architecture':architecture,'reward_version':'v1',
              'experiment_version':'v5','seed_start':seed,'episodes_requested':episodes,
              'epsilon_start':1.,'epsilon_end':.1,'initialized_from':'empty_q_table'}
    if out.exists():
        if not resume:
            raise FileExistsError(f'{out} exists; use --resume or a new output folder')
        q,start,wins=recover(out,metadata,alpha,gamma)
        print(f'{architecture}: resuming at {start}/{episodes} completed episodes',flush=True)
    else:
        out.mkdir(parents=True,exist_ok=False)
        q=QLearner(alpha,gamma);start=0;wins=0
        (out/'training.jsonl').touch(exist_ok=False)
    if start==episodes:
        print(f'{architecture}: already complete; skipping',flush=True)
        return q
    with (out/'training.jsonl').open('a',encoding='utf8') as f:
        for ep in range(start,episodes):
            eps=max(.1,1.-.9*ep/max(1,episodes-1))
            r=simulate(engine,model,q,seed+ep,settings,architecture,'train',eps)
            wins+=r['outcome']=='Imposters'
            r.pop('audit');r.update(episode=ep+1,epsilon=eps,q_updates=q.updates,q_states=len(q.q))
            f.write(json.dumps(r)+'\n');f.flush()
            retry_io(lambda: q.save(out/'strategy_q.json',**{**metadata,'seed_end':seed+ep,'episodes_completed':ep+1}))
            if ep==0 or (ep+1)%10==0 or ep+1==episodes:
                print(f'{architecture} | {ep+1}/{episodes} | wins {wins}/{ep+1} | epsilon {eps:.2f} | updates {q.updates}',flush=True)
    return q


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--episodes',type=int,default=1000);p.add_argument('--seed',type=int,default=60000)
    p.add_argument('--architecture',choices=['both',*ARCHITECTURES],default='both')
    p.add_argument('--out',type=Path,default=ROOT/'runs/v5_training')
    p.add_argument('--model',type=Path,default=ROOT/'models/agent.pt')
    p.add_argument('--q-v1',type=Path,default=ROOT/'models/strategy_q.json')
    p.add_argument('--device',choices=['auto','cpu','cuda'],default='auto')
    p.add_argument('--resume',action='store_true',help='Recover matching checkpoints and continue unfinished training');a=p.parse_args()
    q1=QLearner.load(a.q_v1);h=digest(a.model)
    try:
        settings=settings_from_v1(q1,h)
        check_seeds(a.seed,a.episodes,[(q1.metadata['seed_start'],q1.metadata['seed_end']),(70000,70299)])
    except (ValueError,KeyError) as e:p.error(str(e))
    selected=list(ARCHITECTURES) if a.architecture=='both' else [a.architecture]
    for arch in selected:
        if (a.out/arch).exists() and not a.resume:p.error(f'{a.out/arch} exists; use --resume or choose a fresh --out')
    engine=load_engine();model=LanguageV4(a.model,a.device)
    try:
        for arch in selected:
            train(engine,model,arch,settings,a.out/arch,a.episodes,a.seed,q1.alpha,q1.gamma,resume=a.resume)
    except PermissionError as e:
        p.exit(1,f'File access still denied after retries: {e}\nClose other training processes and programs accessing these checkpoint files, then use --resume again. Do not delete the .tmp file.\n')
    except (ValueError, KeyError) as e:p.error(str(e))
    if digest(a.model)!=h:raise RuntimeError('Neural checkpoint changed on disk')
    print('Saved:',a.out)

if __name__=='__main__':main()
