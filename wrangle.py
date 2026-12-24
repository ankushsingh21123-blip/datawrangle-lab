"""datawrangle-lab: clean a small tabular dataset, profile it, and compare two baseline classifiers.

Pure standard library, synthetic data only. Written for an AI/ML intern workflow:
prepare and clean data, run a small experiment, interpret the result and write it down.
"""
import csv, io, math, random, statistics

RAW = """age,income,city,churned
23,32000,Bengaluru,0
,41000,Pune,0
35,,Bengaluru,1
41,88000,Delhi,0
29,45000,pune,1
29,45000,pune,1
52,990000,Delhi,0
31,39000,Bengaluru,1
27,36000,Pune,1
45,76000,Delhi,0
38,52000,Bengaluru,0
33,,Pune,1
"""


def load(text):
    return list(csv.DictReader(io.StringIO(text)))


def normalize(rows):
    """Apply only row-local transformations before splitting."""

    seen, out = set(), []
    for r in rows:
        r = {k: (v or "").strip() for k, v in r.items()}
        r["city"] = r["city"].title()
        key = tuple(sorted(r.items()))
        if key in seen:
            continue
        seen.add(key)
        out.append(r)
    return out


def fit_cleaner(rows):
    rules = {}
    for col in ("age", "income"):
        values = sorted(float(r[col]) for r in rows if r[col] != "")
        if not values:
            raise ValueError(f"No observed {col} in the fitting rows")
        cap = values[int(0.9 * (len(values) - 1))] if col == "income" else None
        rules[col] = (statistics.median(values), cap)
    return rules


def transform(rows, rules):
    output = []
    for original in rows:
        row = original.copy()
        for col, (median, cap) in rules.items():
            value = float(row[col]) if row[col] != "" else median
            row[col] = min(value, cap) if cap is not None else value
        row["churned"] = int(row["churned"])
        output.append(row)
    return output


def clean(rows):
    """Describe the entire dataset separately from fitting the classifiers."""
    unique = normalize(rows)
    return transform(unique, fit_cleaner(unique))


def prepare_split(rows, seed=7):
    unique = normalize(rows)
    if len(unique) < 2:
        raise ValueError("At least two distinct records are required")
    train, test = split(unique, seed=seed)
    rules = fit_cleaner(train)
    return transform(train, rules), transform(test, rules)


def profile(rows):
    cols = {}
    for c in ("age", "income"):
        v = [r[c] for r in rows]
        cols[c] = {"min": min(v), "max": max(v), "mean": round(statistics.mean(v), 1)}
    cols["rows"] = len(rows)
    cols["churn_rate"] = round(sum(r["churned"] for r in rows) / len(rows), 3)
    return cols


def majority_baseline(train):
    ones = sum(r["churned"] for r in train)
    label = 1 if ones * 2 > len(train) else 0
    return lambda r: label


def nearest_centroid(train):
    cent = {}
    for lab in (0, 1):
        g = [r for r in train if r["churned"] == lab]
        if not g:
            continue
        cent[lab] = (statistics.mean(r["age"] for r in g), statistics.mean(r["income"] for r in g))
    scale = (max(r["age"] for r in train) - min(r["age"] for r in train) or 1,
             max(r["income"] for r in train) - min(r["income"] for r in train) or 1)

    def predict(r):
        best = min(cent, key=lambda l: ((r["age"] - cent[l][0]) / scale[0]) ** 2 + ((r["income"] - cent[l][1]) / scale[1]) ** 2)
        return best
    return predict


def accuracy(model, rows):
    return sum(1 for r in rows if model(r) == r["churned"]) / len(rows)


def split(rows, seed=7, test_frac=0.34):
    rows = rows[:]
    random.Random(seed).shuffle(rows)
    n = max(1, int(len(rows) * test_frac))
    return rows[n:], rows[:n]


def experiment(text=RAW):
    records = load(text)
    train, test = prepare_split(records)
    res = {
        "profile": profile(clean(records)),
        "train_rows": len(train),
        "preprocessing": "Median fills and the income cap use only training rows for scoring.",
        "majority": round(accuracy(majority_baseline(train), test), 3),
        "centroid": round(accuracy(nearest_centroid(train), test), 3),
        "test_rows": len(test),
    }
    res["note"] = ("Tiny synthetic sample: with %d test rows the accuracies are not evidence that one method is better." % len(test))
    return res
