# datawrangle-lab

Small, pure-Python data workflow for an AI/ML intern task: load a CSV, clean it, profile it, run a baseline experiment and write the result down honestly.

- `clean`: trims text, normalises city names, drops exact duplicates, fills missing numbers with the median, caps income outliers at the 90th percentile.
- `profile`: row count, min/max/mean, churn rate.
- `majority_baseline` vs `nearest_centroid`: two simple classifiers scored on a fixed-seed split.

All data is synthetic and tiny (3 test rows), so the accuracy numbers say nothing about which method is better. The demo prints that caveat.

Tests: `python -m unittest -v` (10 tests). Demo: `/` and `/api/experiment` on Vercel Hobby.
