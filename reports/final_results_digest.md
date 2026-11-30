# Final experiment results

Generated from completed test runs; no synthetic results.

## Evaluation coverage

- heldout ratings: 150032
- warm ratings: 101574
- unseen user only: 48353
- unseen movie only: 93
- both unseen: 12
- ranking users: 1161
- eligible positives: 55003
- fitting users: 5715
- candidate movies: 3669

## Frozen hyperparameters

```json
{
  "item_knn": {
    "k": 20,
    "min_support": 10,
    "shrinkage": 0
  },
  "matrix_factorization": {
    "factors": 20,
    "reg": 0.02,
    "epochs": 30,
    "lr": 0.005
  }
}
```

## Test results (mean ± sample SD over three seeds)

| Fit | Method | NDCG@10 | Recall@10 | RMSE |
|---|---|---:|---:|---:|
| 25% | Popularity / movie mean | 0.2065 ± 0.0006 | 0.0515 ± 0.0019 | 0.9686 ± 0.0007 |
| 25% | Global mean | — | — | 1.0923 ± 0.0001 |
| 25% | Item-kNN | 0.0146 ± 0.0029 | 0.0021 ± 0.0003 | 1.0745 ± 0.0049 |
| 25% | Matrix factorization | 0.0836 ± 0.0100 | 0.0205 ± 0.0014 | 0.9426 ± 0.0018 |
| 50% | Popularity / movie mean | 0.2064 ± 0.0005 | 0.0511 ± 0.0012 | 0.9613 ± 0.0005 |
| 50% | Global mean | — | — | 1.0923 ± 0.0001 |
| 50% | Item-kNN | 0.0052 ± 0.0013 | 0.0007 ± 0.0001 | 1.0193 ± 0.0029 |
| 50% | Matrix factorization | 0.1022 ± 0.0070 | 0.0259 ± 0.0024 | 0.9232 ± 0.0016 |
| 100% | Popularity / movie mean | 0.2059 ± 0.0000 | 0.0505 ± 0.0000 | 0.9572 ± 0.0000 |
| 100% | Global mean | — | — | 1.0923 ± 0.0000 |
| 100% | Item-kNN | 0.0026 ± 0.0000 | 0.0002 ± 0.0000 | 0.9662 ± 0.0000 |
| 100% | Matrix factorization | 0.1338 ± 0.0029 | 0.0359 ± 0.0009 | 0.8934 ± 0.0008 |

## Full-data paired 95% bootstrap intervals versus popularity

| Model | Seed | NDCG difference | 95% interval |
|---|---:|---:|---:|
| Item-kNN | 17 | -0.2033 | [-0.2179, -0.1894] |
| Matrix factorization | 17 | -0.0693 | [-0.0811, -0.0576] |
| Item-kNN | 42 | -0.2033 | [-0.2179, -0.1894] |
| Matrix factorization | 42 | -0.0716 | [-0.0840, -0.0605] |
| Item-kNN | 83 | -0.2033 | [-0.2179, -0.1894] |
| Matrix factorization | 83 | -0.0751 | [-0.0878, -0.0634] |

Intervals resample users within each seed; they do not capture between-seed training variability.

## NDCG@10 by full pre-cutoff history size (100% fit, seed 17)

| Method | History size | Users | NDCG@10 | Recall@10 |
|---|---|---:|---:|---:|
| Popularity / movie mean | 1-50 | 241 | 0.2269 | 0.0432 |
| Popularity / movie mean | 51-100 | 211 | 0.2048 | 0.0572 |
| Popularity / movie mean | 101-200 | 254 | 0.2199 | 0.0617 |
| Popularity / movie mean | 201+ | 455 | 0.1874 | 0.0450 |
| Item-kNN | 1-50 | 241 | 0.0081 | 0.0004 |
| Item-kNN | 51-100 | 211 | 0.0003 | 0.0000 |
| Item-kNN | 101-200 | 254 | 0.0000 | 0.0000 |
| Item-kNN | 201+ | 455 | 0.0021 | 0.0002 |
| Matrix factorization | 1-50 | 241 | 0.1365 | 0.0339 |
| Matrix factorization | 51-100 | 211 | 0.1248 | 0.0424 |
| Matrix factorization | 101-200 | 254 | 0.1283 | 0.0395 |
| Matrix factorization | 201+ | 455 | 0.1467 | 0.0344 |

## Interpretation reminders

- Report the change from 100% to 25% for each method. The best full-data model need not be the most robust.
- Unrated movies are unknown preferences; warm-start results do not generalize to new users or movies.
- At 100% fitting data, popularity and item-kNN are deterministic; their across-seed SD should be zero.
- Inspect data/private_examples.json locally for the greatest and smallest per-user NDCG differences against popularity. These are illustrative extremes, not representative random samples.
- Figures show mean ± one sample standard deviation, not confidence intervals.
