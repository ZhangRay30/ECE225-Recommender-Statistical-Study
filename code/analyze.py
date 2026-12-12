import argparse
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from utils import paired_summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results', type=Path, required=True)
    p.add_argument('--report-dir', type=Path)
    args = p.parse_args()
    config = json.loads((args.results/'config.json').read_text())
    if config['smoke'] and args.report_dir:
        raise ValueError('Smoke-test metrics cannot populate the report.')
    if args.report_dir:
        expected = dict(seeds=list(range(10)), split_seed=225, threshold=4., epochs=60,
                        warmup=10, steps=8, batch_size=2048, dim=32, layers=2,
                        lr=.001, decay=.0001, beta=1., edge_budget=.01, attack_lr=1.,
                        eval_every=5, k=20)
        changed = [k for k,v in expected.items() if config[k] != v]
        if changed:
            raise ValueError('Report protocol text must be updated for changed settings: '+', '.join(changed))
        if config['data_summary']['ratings_sha256'] != 'aa289ca83157595d0df6aea1be6a4ded676ddc4385472e8313a8ed9805352646':
            raise ValueError('Report describes a different dataset snapshot.')
    seeds = config['seeds']
    if len(seeds) < 2:
        raise ValueError('Inference requires at least two paired seeds')
    records = {m: [json.loads((args.results/f'{m}_seed{s}.json').read_text()) for s in seeds]
               for m in ['baseline', 'adv']}
    summaries = {metric: paired_summary([r[metric] for r in records['baseline']],
                                       [r[metric] for r in records['adv']])
                 for metric in ['ndcg', 'recall', 'precision']}
    (args.results/'summary.json').write_text(json.dumps(summaries, indent=2))
    with (args.results/'seed_metrics.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['seed', 'method', 'ndcg', 'recall', 'precision', 'best_epoch', 'seconds'])
        w.writeheader()
        for method in records:
            for r in records[method]:
                w.writerow({k: r[k] for k in w.fieldnames})
    target = args.report_dir if args.report_dir else args.results/'figures'
    target.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 2.6), layout='constrained')
    a = np.array([r['ndcg'] for r in records['baseline']])
    b = np.array([r['ndcg'] for r in records['adv']])
    for x, y in zip(a, b):
        axes[0].plot([0, 1], [x, y], color='#9ba9b8', alpha=.65)
    axes[0].scatter(np.zeros(len(a)), a, color='#245878', zorder=3)
    axes[0].scatter(np.ones(len(b)), b, color='#c16b30', zorder=3)
    axes[0].set(xticks=[0, 1], xticklabels=['LightGCN', 'Perturbed training'], ylabel='Test NDCG@20', title='Matched seeds')
    s = summaries['ndcg']
    axes[1].axhline(0, color='gray', linewidth=1)
    axes[1].scatter(np.arange(len(seeds)), b-a, color='#245878', label='Seed difference')
    axes[1].errorbar([len(seeds)+1], [s['mean_difference']],
                    yerr=[[s['mean_difference']-s['ci_low']], [s['ci_high']-s['mean_difference']]],
                    fmt='o', capsize=5, color='#c16b30', label='Mean and 95% t CI')
    axes[1].set(xlabel='Seed index; mean at right', ylabel='Variant minus baseline', title='Paired differences')
    axes[1].legend(fontsize=8)
    fig.savefig(target/'paired_results.pdf')
    fig.savefig(target/'paired_results.png', dpi=180)
    plt.close(fig)
    groups = {'Low (<20)': lambda c: c < 20,
              'Medium (20-99)': lambda c: (c >= 20) & (c < 100),
              'High (>=100)': lambda c: c >= 100}
    subgroup = []
    for name, mask_fn in groups.items():
        group_vals = {m: [] for m in records}
        for m in records:
            for seed in seeds:
                rows = np.genfromtxt(args.results/f'{m}_seed{seed}.csv', delimiter=',', names=True)
                mask = mask_fn(rows['train_count'])
                group_vals[m].append(float(rows['ndcg'][mask].mean()))
        if all(np.isfinite(group_vals['baseline'])):
            ss = paired_summary(group_vals['baseline'], group_vals['adv'])
            subgroup.append(dict(group=name, users=int(mask.sum()), **ss))
    (args.results/'subgroups.json').write_text(json.dumps(subgroup, indent=2))
    if args.report_dir:
        d = config['data_summary']
        lines = [r'\newcommand{\NumSeeds}{'+str(len(seeds))+'}',
                 r'\newcommand{\NumUsers}{'+str(d['users'])+'}',
                 r'\newcommand{\NumItems}{'+str(d['rated_items'])+'}',
                 r'\newcommand{\NumTrain}{'+f"{d['train']:,}"+'}',
                 r'\newcommand{\NumVal}{'+f"{d['validation']:,}"+'}',
                 r'\newcommand{\NumTest}{'+f"{d['test']:,}"+'}']
        probabilities = [r['final_attack_probability'] for r in records['adv']]
        lines.append(r'\newcommand{\AttackProbRange}{'+f'{min(probabilities):.6f}--{max(probabilities):.6f}'+'}')
        for name, key in [('MeanDiff','mean_difference'), ('CILow','ci_low'), ('CIHigh','ci_high'),
                          ('TPvalue','paired_t_p'), ('SignPvalue','sign_flip_p')]:
            lines.append('\\newcommand{\\'+name+'}{'+f'{s[key]:.6f}'+'}')
        lines.append(r'\newcommand{\ResultInterpretation}{'+(
            'The primary interval excludes zero on the positive side, supporting a small positive conditional mean difference.' if s['ci_low']>0 else
            'The primary interval excludes zero on the negative side, supporting a small negative conditional mean difference.' if s['ci_high']<0 else
            'The primary interval includes zero; these runs do not establish a nonzero conditional mean difference. This is not proof of equivalence.')+'}')
        lines.append(r'\newcommand{\ResultRows}{')
        for metric, label in [('ndcg','NDCG@20'), ('recall','Recall@20'), ('precision','Precision@20')]:
            q = summaries[metric]
            lines.append(f"{label} & {q['baseline_mean']:.5f} $\\pm$ {q['baseline_sd']:.5f} & {q['variant_mean']:.5f} $\\pm$ {q['variant_sd']:.5f} & {q['mean_difference']:+.5f} \\\\")
        lines.append('}')
        lines.append(r'\newcommand{\GroupRows}{')
        for g in subgroup:
            label = g['group'].replace('<', '$<$').replace('>=', '$\\geq$')
            lines.append(f"{label} & {g['users']} & {g['mean_difference']:+.5f} & [{g['ci_low']:+.5f}, {g['ci_high']:+.5f}] \\\\")
        lines.append('}')
        (target/'results.tex').write_text('\n'.join(lines), encoding='utf-8')
    print(json.dumps(summaries, indent=2))


if __name__ == '__main__':
    main()
