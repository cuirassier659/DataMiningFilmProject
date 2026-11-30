"""Tune on validation, freeze settings, then run the held-out sparsity experiment."""
import argparse
import csv
import hashlib
import itertools
import json
import math
from collections import defaultdict
from pathlib import Path
import numpy as np
from .popularity_baseline import load_ratings_csv, ranking_metrics
from .personalized import Ratings, Baseline, AdjustedCosine, MatrixFactorization

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (17, 42, 83)
FRACTIONS = (0.25, 0.50, 1.0)
KNN_GRID = [dict(k=k, min_support=s, shrinkage=h) for k,s,h in itertools.product((20,40,80),(3,10),(0,20))]
MF_GRID = [dict(factors=f, reg=r, epochs=e, lr=0.005) for f,r,e in itertools.product((20,50),(0.02,0.08),(15,30))]


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def check_order(a, b):
    if not a or not b or max(r[3] for r in a) >= min(r[3] for r in b):
        raise ValueError('Partitions must have strictly increasing timestamps')


def nested_subsets(rows, seed, fractions=FRACTIONS, min_records=100001):
    """Random coverage-preserving prefix; select a cover then fill randomly."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(rows))
    users, movies, cover, rest = set(), set(), [], []
    for idx in order:
        u,i,_,_ = rows[idx]
        if u not in users or i not in movies:
            cover.append(idx)
            users.add(u); movies.add(i)
        else:
            rest.append(idx)
    ordered = np.array(cover + rest)
    out = {}
    for f in fractions:
        n = round(f*len(rows))
        if n < max(len(cover), min_records):
            raise ValueError('Fraction cannot preserve coverage or minimum size')
        # Preserve original row ordering for stable full-data input.
        selected = [rows[j] for j in np.sort(ordered[:n])]
        assert len({r[0] for r in selected}) == len(users)
        assert len({r[1] for r in selected}) == len(movies)
        out[f] = selected
    return out


class Evaluation:
    """Fixed cohort and catalog from FULL pre-cutoff history, not a sampled fit."""
    def __init__(self, history, heldout):
        self.movies = np.array(sorted({r[1] for r in history}))
        self.users = set(r[0] for r in history)
        self.movie_set = set(self.movies.tolist())
        self.seen = defaultdict(set)
        self.ratings = defaultdict(list)
        self.positives = defaultdict(set)
        self.counts = dict(heldout_ratings=len(heldout), warm_ratings=0,
                           unseen_user_only=0, unseen_movie_only=0, both_unseen=0)
        for u,i,_,_ in history:
            self.seen[u].add(i)
        for u,i,r,_ in heldout:
            a,b = u not in self.users, i not in self.movie_set
            if a or b:
                self.counts['both_unseen' if a and b else 'unseen_user_only' if a else 'unseen_movie_only'] += 1
                continue
            if i in self.seen[u]:
                raise ValueError('Held-out pair also appears before cutoff')
            self.ratings[u].append((i,r))
            self.counts['warm_ratings'] += 1
            if r >= 4:
                self.positives[u].add(i)
        self.counts.update(ranking_users=len(self.positives), eligible_positives=sum(map(len,self.positives.values())),
                           fitting_users=len(self.users), candidate_movies=len(self.movies))
        if not self.positives or not self.ratings:
            raise ValueError('No eligible warm-start cohort')
        self.candidates = {u: np.flatnonzero(~np.isin(self.movies, list(self.seen[u]))) for u in self.positives}

    def evaluate(self, model):
        d = model.data
        if not np.array_equal(d.movies, self.movies) or set(d.uid) != self.users:
            raise ValueError('Sample does not preserve full user and movie coverage')
        per_user = {}
        err, n = 0., 0
        for u, pairs in sorted(self.ratings.items()):
            uid = d.uid[u]
            scores = model.scores(uid)
            pred = np.clip(scores, 1, 5) if isinstance(model, MatrixFactorization) else model.predict(uid) if isinstance(model, Baseline) else scores
            ids = [d.mid[i] for i,_ in pairs]
            err += float(np.sum((pred[ids].astype(np.float64)-np.array([r for _,r in pairs]))**2))
            n += len(pairs)
            if u in self.positives:
                cand = self.candidates[u]
                rank = cand[np.lexsort((self.movies[cand], -scores[cand]))[:10]]
                rec = self.movies[rank].tolist()
                ndcg, recall = ranking_metrics(rec, self.positives[u], 10)
                per_user[u] = dict(ndcg=ndcg, recall=recall, history=len(self.seen[u]),
                                   fitted_history=int(d.uc[uid]), recommendations=rec,
                                   positives=sorted(self.positives[u]))
        return dict(ndcg=float(np.mean([r['ndcg'] for r in per_user.values()])),
                    recall=float(np.mean([r['recall'] for r in per_user.values()])),
                    rmse=math.sqrt(err/n), users=per_user)


def metrics(result):
    return {k: result[k] for k in ('ndcg','recall','rmse')}


def paired_ci(a, b, seed=2026, repeats=2000):
    if set(a) != set(b):
        raise ValueError('Bootstrap requires identical users')
    delta = np.array([a[u]['ndcg']-b[u]['ndcg'] for u in sorted(a)])
    rng = np.random.default_rng(seed)
    means = np.array([rng.choice(delta, size=len(delta), replace=True).mean() for _ in range(repeats)])
    return dict(delta=float(delta.mean()), lower=float(np.quantile(means,.025)), upper=float(np.quantile(means,.975)), repeats=repeats)


def tune(splits, out):
    train = load_ratings_csv(splits/'train.csv')
    val = load_ratings_csv(splits/'validation.csv')
    check_order(train,val)
    d, ev = Ratings(train), Evaluation(train,val)
    search = {'item_knn': [], 'matrix_factorization': []}
    baseline = {name:metrics(ev.evaluate(Baseline(d,name))) for name in ('popularity','global_mean')}
    cosine = AdjustedCosine(d)
    for cfg in KNN_GRID:
        r = metrics(ev.evaluate(cosine.model(**cfg)))
        search['item_knn'].append(dict(config=cfg, **r)); print('validation KNN',cfg,r,flush=True)
    del cosine
    for cfg in MF_GRID:
        r = metrics(ev.evaluate(MatrixFactorization(d,seed=SEEDS[0],**cfg)))
        search['matrix_factorization'].append(dict(config=cfg, **r)); print('validation MF',cfg,r,flush=True)
    # Primary ranking metric; RMSE secondary tie-break, then deterministic grid order.
    selected = {name:max(entries,key=lambda r:(r['ndcg'],-r['rmse']))['config'] for name,entries in search.items()}
    frozen = dict(selected=selected, search=search, baseline=baseline, coverage=ev.counts,
                  selection_metric='validation NDCG@10, RMSE tie-break', tuning_seed=SEEDS[0],
                  hashes={name:digest(splits/(name+'.csv')) for name in ('train','validation')})
    save(out/'validation_selection.json',frozen)
    print('Frozen settings:', selected,flush=True)


def history_groups(users):
    groups = {'1-50':[], '51-100':[], '101-200':[], '201+':[]}
    for r in users.values():
        n=r['history']; label='1-50' if n<=50 else '51-100' if n<=100 else '101-200' if n<=200 else '201+'
        groups[label].append(r)
    return {g:dict(users=len(v),ndcg=float(np.mean([r['ndcg'] for r in v])) if v else None,
                   recall=float(np.mean([r['recall'] for r in v])) if v else None) for g,v in groups.items()}


def final(splits,out,min_records=100001):
    frozen = json.loads((out/'validation_selection.json').read_text(encoding='utf-8'))
    for name,h in frozen['hashes'].items():
        if digest(splits/(name+'.csv')) != h:
            raise ValueError('Fitting split changed after tuning: '+name)
    train=load_ratings_csv(splits/'train.csv'); val=load_ratings_csv(splits/'validation.csv')
    test=load_ratings_csv(splits/'test.csv')
    check_order(train,val); check_order(val,test)
    history=train+val; ev=Evaluation(history,test)
    configs=frozen['selected']; results=[]; examples={}
    for seed in SEEDS:
        subsets=nested_subsets(history,seed,min_records=min_records)
        for fraction,rows in subsets.items():
            d=Ratings(rows)
            pop=ev.evaluate(Baseline(d,'popularity'))
            glob=ev.evaluate(Baseline(d,'global_mean'))
            cosine=AdjustedCosine(d)
            knn=ev.evaluate(cosine.model(**configs['item_knn']))
            del cosine
            mf=ev.evaluate(MatrixFactorization(d,seed=seed,**configs['matrix_factorization']))
            for name,r in [('popularity_movie_mean',pop),('global_mean',glob),('item_knn',knn),('matrix_factorization',mf)]:
                record=dict(seed=seed,fraction=fraction,fit_ratings=len(rows),method=name,**metrics(r),
                            by_history=history_groups(r['users']))
                if name in ('item_knn','matrix_factorization'):
                    record['paired_ndcg_vs_popularity']=paired_ci(r['users'],pop['users'])
                    if seed==SEEDS[0] and fraction==1.0:
                        ranked=sorted(r['users'],key=lambda u:(r['users'][u]['ndcg']-pop['users'][u]['ndcg'],u))
                        examples[name]=dict(success=example(r,pop,ranked[-1]),failure=example(r,pop,ranked[0]))
                results.append(record)
                print('test',seed,fraction,name,metrics(r),flush=True)
            # Save intermediate aggregate results; no raw ratings/user ids.
            save(out/'test_progress.json',dict(complete=False,coverage=ev.counts,runs=results))
    summary=[]
    for f in FRACTIONS:
        for name in ('popularity_movie_mean','global_mean','item_knn','matrix_factorization'):
            group=[r for r in results if r['fraction']==f and r['method']==name]
            row=dict(fraction=f,method=name,fit_ratings=group[0]['fit_ratings'])
            for metric in ('ndcg','recall','rmse'):
                row[metric+'_mean']=float(np.mean([r[metric] for r in group])); row[metric+'_sd']=float(np.std([r[metric] for r in group],ddof=1))
            summary.append(row)
    save(out/'final_results.json',dict(complete=True,coverage=ev.counts,selected=configs,seeds=list(SEEDS),runs=results,summary=summary))
    # Examples can contain held-out movie preferences, so keep them under ignored data/.
    save(ROOT/'data'/'private_examples.json',examples)
    with (out/'final_summary.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(summary[0])); w.writeheader(); w.writerows(summary)
    (out/'test_progress.json').unlink()


def example(model,pop,u):
    r=model['users'][u]; b=pop['users'][u]
    return dict(model_recommendations=r['recommendations'],popularity_recommendations=b['recommendations'],
                relevant_movies=r['positives'],model_ndcg=r['ndcg'],popularity_ndcg=b['ndcg'],history=r['history'])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['tune','test'])
    parser.add_argument('--splits',type=Path,default=ROOT/'data'/'splits')
    parser.add_argument('--out',type=Path,default=ROOT/'reports')
    args=parser.parse_args()
    if args.stage=='tune': tune(args.splits,args.out)
    else: final(args.splits,args.out)

if __name__=='__main__': main()
