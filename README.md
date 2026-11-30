# Movie Recommendation Under Sparse and Time-Ordered Ratings

COSC 50303 Data Mining — MovieLens 1M. The project compares popularity ranking, movie/global mean rating references, adjusted-cosine item-kNN, and biased regularized matrix factorization.

## Setup (Windows PowerShell, Python 3.11 recommended)

```powershell
conda create -n filmproject python=3.11 -y
conda activate filmproject
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

Use your existing `data/ml-1m/ratings.dat` and `movies.dat`. If absent, download MovieLens 1M from https://grouplens.org/datasets/movielens/1m/ and unzip into `data/`. Do not redistribute the dataset. Acknowledge GroupLens in the report. If your chronological split CSV files are already present, keep them; otherwise recreate them.

```powershell
python scripts/audit_data.py
python scripts/split_data.py
python scripts/popularity_baseline.py
```

## Run the final experiments (from repository root)

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
python -u -m scripts.final_experiment tune
python -u -m scripts.final_experiment test
python -m scripts.make_final_report
```

Tune only on train/validation. Freeze the settings in `reports/validation_selection.json`; do not change them based on test results. The test command checks SHA-256 hashes of the training and validation CSV files before refitting. It runs the predeclared 25/50/100% × 3 seed experiment on the held-out test set. Allow time for CPU calculations. Progress is printed after each model/configuration; `reports/test_progress.json` contains completed test runs if interrupted, but reruns start over. Delete stale final outputs before a fresh experiment if intentionally changing the input splits. No final report is generated until the final experiment completes.

## Methodology

- Global chronological timestamp cutoffs, with ties kept together.
- Item-kNN: compute user means from fitting ratings, center observed values, and compute cosine on co-raters only. Apply minimum support, shrinkage, and retain positive similarities. Predict from up to k most similar items rated by the user; use fitted movie mean if no positive neighbor exists. Clip predictions to 1–5.
- Matrix factorization: fit global mean, user/item biases, and regularized latent factors by shuffled SGD on observed ratings. NumPy/Numba implementation rather than Surprise avoids external build issues. Rank by raw score; clip predictions to 1–5 for RMSE.
- 12 item-kNN and 8 MF configurations; select by validation NDCG@10, then RMSE for ties. Maximum 50 factors.
- Final fitting: train+validation; use seeded coverage-preserving nested samples of 25%, 50%, and 100% (seeds 17,42,83). A greedy coverage set selected in random order ensures each user and movie is present, then fill remaining slots randomly. This is not uniform independent downsampling. Every subset exceeds 100,000 ratings.
- Use the same full pre-cutoff catalog, eligible users, held-out positives (rating >=4), and full observed-history exclusions across fractions. The full history is used only as an evaluation candidate mask, never for model fitting on smaller samples. Rank by descending score, movie ID for ties.
- Binary macro NDCG@10 and Recall@10 for users with positives; RMSE for all warm-start held-out ratings. Popularity ranking uses movie counts; its companion rating baseline uses movie means. Global mean is a rating-only reference; its incidental constant-score ranking is not meaningful and is omitted from the digest.
- Per-seed paired 2,000-resample 95% percentile bootstrap of NDCG differences against popularity on identical users. Between-seed variability is separately summarized with sample SD. History-size groups use the full pre-cutoff history so membership stays fixed.

## Outputs

- `reports/validation_selection.json`: validation grid, baselines, frozen settings and fitting split hashes.
- `reports/final_results.json`: all final aggregate results, coverage, paired intervals, history groups.
- `reports/final_summary.csv`: summary of three runs per method and fraction.
- `reports/final_results_digest.md`: readable results tables.
- `reports/sparsity_ndcg.png`, `sparsity_recall.png`, `sparsity_rmse.png`: final plots.
- `data/private_examples.json`: locally retained relative best/worst user examples. Do not commit this file; use only appropriately summarized examples in the report.

The existing day01–day04 reports are original results. New tests use synthetic data; they do not establish real MovieLens model performance. Cite AI assistance accurately according to course policy; review and understand the implementation before submission.
