"""Create figures and a results digest from completed experiments only."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .final_experiment import ROOT


def main():
    out=ROOT/'reports'
    r=json.loads((out/'final_results.json').read_text(encoding='utf-8'))
    if not r.get('complete'):
        raise ValueError('Final experiment is not complete')
    labels={'popularity_movie_mean':'Popularity / movie mean','item_knn':'Item-kNN',
            'matrix_factorization':'Matrix factorization','global_mean':'Global mean'}
    metrics=[('ndcg','NDCG@10'),('recall','Recall@10'),('rmse','Rating RMSE')]
    for metric,label in metrics:
        fig,ax=plt.subplots(figsize=(6.5,4))
        for method,name in labels.items():
            if method=='global_mean' and metric!='rmse': continue
            rows=sorted([s for s in r['summary'] if s['method']==method],key=lambda s:s['fraction'])
            ax.errorbar([100*s['fraction'] for s in rows],[s[metric+'_mean'] for s in rows],
                        yerr=[s[metric+'_sd'] for s in rows],marker='o',capsize=3,label=name)
        ax.set(xlabel='Pre-test fitting ratings retained (%)',ylabel=label,xticks=[25,50,100])
        ax.grid(alpha=.25); ax.legend(fontsize=8); fig.tight_layout()
        fig.savefig(out/('sparsity_'+metric+'.png'),dpi=180); plt.close(fig)
    lines=['# Final experiment results','', 'Generated from completed test runs; no synthetic results.',
           '', '## Evaluation coverage','']
    for k,v in r['coverage'].items(): lines.append('- {}: {}'.format(k.replace('_',' '),v))
    lines+=['','## Frozen hyperparameters','', '```json',json.dumps(r['selected'],indent=2),'```', '',
            '## Test results (mean ± sample SD over three seeds)','',
            '| Fit | Method | NDCG@10 | Recall@10 | RMSE |','|---|---|---:|---:|---:|']
    for s in r['summary']:
        cells=[f"{s[m+'_mean']:.4f} ± {s[m+'_sd']:.4f}" if s['method']!='global_mean' or m=='rmse' else '—' for m,_ in metrics]
        lines.append('| {:.0f}% | {} | {} | {} | {} |'.format(100*s['fraction'],labels[s['method']],*cells))
    lines+=['','## Full-data paired 95% bootstrap intervals versus popularity','',
            '| Model | Seed | NDCG difference | 95% interval |','|---|---:|---:|---:|']
    for s in r['runs']:
        if s['fraction']==1 and 'paired_ndcg_vs_popularity' in s:
            ci=s['paired_ndcg_vs_popularity']
            lines.append(f"| {labels[s['method']]} | {s['seed']} | {ci['delta']:.4f} | [{ci['lower']:.4f}, {ci['upper']:.4f}] |")
    lines+=['','Intervals resample users within each seed; they do not capture between-seed training variability.',
            '', '## NDCG@10 by full pre-cutoff history size (100% fit, seed 17)','',
            '| Method | History size | Users | NDCG@10 | Recall@10 |','|---|---|---:|---:|---:|']
    for s in r['runs']:
        if s['fraction']==1 and s['seed']==r['seeds'][0] and s['method']!='global_mean':
            for group,v in s['by_history'].items():
                if v['users']:
                    lines.append(f"| {labels[s['method']]} | {group} | {v['users']} | {v['ndcg']:.4f} | {v['recall']:.4f} |")
    lines+=['','## Interpretation reminders','',
            '- Report the change from 100% to 25% for each method. The best full-data model need not be the most robust.',
            '- Unrated movies are unknown preferences; warm-start results do not generalize to new users or movies.',
            '- At 100% fitting data, popularity and item-kNN are deterministic; their across-seed SD should be zero.',
            '- Inspect data/private_examples.json locally for the greatest and smallest per-user NDCG differences against popularity. These are illustrative extremes, not representative random samples.',
            '- Figures show mean ± one sample standard deviation, not confidence intervals.']
    (out/'final_results_digest.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('Created final_results_digest.md and three figures in reports/')

if __name__=='__main__': main()
