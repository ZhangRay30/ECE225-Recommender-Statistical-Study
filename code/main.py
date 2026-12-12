import argparse
import csv
import json
import os
import platform
from pathlib import Path
import numpy as np
import torch
from dataloader import MovieLens
from Procedure import train

ROOT = Path(__file__).resolve().parents[1]


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, default=ROOT/'data/ml-latest-small/ratings.csv')
    p.add_argument('--out', type=Path, default=ROOT/'results/main')
    p.add_argument('--seeds', type=int, nargs='+', default=list(range(10)))
    p.add_argument('--methods', nargs='+', choices=['baseline', 'adv'], default=['baseline', 'adv'])
    p.add_argument('--split-seed', type=int, default=225)
    p.add_argument('--threshold', type=float, default=4.)
    p.add_argument('--epochs', type=int, default=60)
    p.add_argument('--warmup', type=int, default=10)
    p.add_argument('--steps', type=int, default=8)
    p.add_argument('--batch-size', type=int, default=2048)
    p.add_argument('--dim', type=int, default=32)
    p.add_argument('--layers', type=int, default=2)
    p.add_argument('--lr', type=float, default=.001)
    p.add_argument('--decay', type=float, default=.0001)
    p.add_argument('--beta', type=float, default=1.)
    p.add_argument('--edge-budget', type=float, default=.01)
    p.add_argument('--attack-lr', type=float, default=1.)
    p.add_argument('--eval-every', type=int, default=5)
    p.add_argument('--k', type=int, default=20)
    p.add_argument('--threads', type=int, default=2)
    p.add_argument('--device', default='cpu')
    p.add_argument('--smoke', action='store_true', help='Correctness run; not report evidence')
    p.add_argument('--resume', action='store_true')
    args = p.parse_args()
    if args.smoke:
        args.epochs, args.warmup, args.steps, args.batch_size, args.seeds = 2, 0, 1, 32, [0, 1]
    if min(args.epochs, args.steps, args.batch_size, args.dim, args.eval_every, args.k, args.threads) < 1:
        p.error('Counts and sizes must be positive')
    if args.layers < 0 or not 0 < args.edge_budget <= .1 or args.beta < 0 or args.warmup < 0:
        p.error('Invalid layer count, budget, beta or warmup')
    if len(set(args.seeds)) != len(args.seeds):
        p.error('Seeds must be distinct')
    return args


def main():
    args = arguments()
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    data = MovieLens(args.data, args.split_seed, args.threshold)
    args.out.mkdir(parents=True, exist_ok=True)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items() if k != 'resume'}
    config['data_summary'] = data.summary
    config['environment'] = dict(python=platform.python_version(), torch=torch.__version__, numpy=np.__version__)
    config_file = args.out/'config.json'
    if config_file.exists():
        if not args.resume or json.loads(config_file.read_text()) != config:
            raise ValueError('Output exists: use new directory or --resume with identical settings.')
    else:
        config_file.write_text(json.dumps(config, indent=2), encoding='utf-8')
    print(json.dumps(data.summary), flush=True)
    for seed in args.seeds:
        for method in args.methods:
            stem = args.out/f'{method}_seed{seed}'
            if args.resume and stem.with_suffix('.json').exists():
                continue
            model, user_metrics, result = train(data, args, seed, method)
            with stem.with_suffix('.csv').open('w', newline='', encoding='utf-8') as f:
                w = csv.writer(f)
                w.writerow(['user_index', 'ndcg', 'recall', 'precision', 'train_count'])
                for u, ndcg, recall, precision in user_metrics:
                    w.writerow([int(u), ndcg, recall, precision, int(data.counts[int(u)])])
            torch.save(model.state_dict(), stem.with_suffix('.pt'))
            temp = stem.with_suffix('.json.tmp')
            temp.write_text(json.dumps(result, indent=2), encoding='utf-8')
            os.replace(temp, stem.with_suffix('.json'))
            print(f'{method} seed={seed}: NDCG={result["ndcg"]:.5f}, epoch={result["best_epoch"]}, {result["seconds"]:.1f}s', flush=True)


if __name__ == '__main__':
    main()
