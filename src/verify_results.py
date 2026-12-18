"""Check preserved experiment counts, seeds, summaries and model provenance without training."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]

def read_rows(path):
    with path.open(encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]

def require(condition, message):
    if not condition:
        raise ValueError(message)

def verify():
    model_hash = hashlib.sha256((ROOT/'models/agent.pt').read_bytes()).hexdigest()
    records = []
    def add(version, stage, condition, path, start, count, summary=None, arch=''):
        rows = read_rows(path)
        seeds = [r['seed'] for r in rows]
        require(seeds == list(range(start,start+count)), f'{path}: wrong seed range or order')
        wins = sum(r['outcome']=='Imposters' for r in rows)
        reward = mean(r['impostor_discussion_reward'] for r in rows)
        if summary is not None:
            require(summary['games']==count and summary['wins']==wins, f'{path}: summary count mismatch')
            require(math.isclose(summary['win_rate'],wins/count,abs_tol=1e-12), f'{path}: summary rate mismatch')
            require(math.isclose(summary['mean_discussion_reward'],reward,abs_tol=1e-9), f'{path}: summary reward mismatch')
        records.append(dict(version=version,stage=stage,architecture=arch,condition=condition,games=count,wins=wins,win_rate=wins/count,mean_discussion_reward=reward,seed_start=start,seed_end=start+count-1,file=path.relative_to(ROOT).as_posix()))
        return rows
    for version,start,count,model in [('v1',10000,200,'strategy_q.json'),('v2',10000,200,'strategy_q_v2.json')]:
        q=json.loads((ROOT/'models'/model).read_text(encoding='utf-8'))
        require(q['metadata']['model_sha256']==model_hash, f'{version}: checkpoint model hash mismatch')
        require(q['metadata']['episodes_completed']==count, f'{version}: incomplete checkpoint')
        add(version,'training','q',ROOT/'results'/version/'training.jsonl',start,count)
    for version,seed in [('v1',20000),('v2',30000),('v3',40000),('v4',50000)]:
        folder=ROOT/'results'/version/'evaluation'
        s=json.loads((folder/'summary.json').read_text(encoding='utf-8'))
        for name,c in s['conditions'].items():
            add(version,'evaluation',name,folder/(name+'.jsonl'),seed,100,c)
    s=json.loads((ROOT/'results/v5/evaluation/summary.json').read_text(encoding='utf-8'))
    require(s['settings']['model_sha256']==model_hash,'V5 summary neural model mismatch')
    for arch,results in s['architectures'].items():
        folder=ROOT/'results/v5/training'/arch
        q=json.loads((folder/'strategy_q.json').read_text(encoding='utf-8'))
        require(q['metadata']==s['v5_training_metadata'][arch],f'{arch}: summary metadata differs')
        require(q['metadata']['model_sha256']==model_hash and q['metadata']['episodes_completed']==1000,f'{arch}: checkpoint mismatch')
        rows=add('v5','training','q',folder/'training.jsonl',60000,1000,arch=arch)
        require(rows[-1]['q_updates']==q['updates'],f'{arch}: update count mismatch')
        folder=ROOT/'results/v5/evaluation'
        for name,c in results['conditions'].items():
            add('v5','evaluation',name,folder/f'{arch}_{name}.jsonl',70000,300,c,arch)
    n=sum(x['games'] for x in records)
    require(n==6300,f'Expected 6300 formal games, got {n}')
    print(f'PASS: {n} formal games across {len(records)} runs; all seed sequences, win counts, win rates, mean discussion rewards and checked model metadata agree.')
    print(f'Neural model SHA-256: {model_hash}')
    return records

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--csv',type=Path,help='Optional new CSV path for the verified run index')
    a=p.parse_args();rows=verify()
    if a.csv:
        a.csv.parent.mkdir(parents=True,exist_ok=True)
        with a.csv.open('x',encoding='utf-8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
        print('Saved:',a.csv)
if __name__=='__main__':main()
