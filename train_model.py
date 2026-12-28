"""Evaluate and train the PM2.5 model.

Run from the repository root:
    python train_model.py

Neighbouring hours in one city are nearly identical, so a random split flatters
the model. It is therefore also tested on future months and on unseen cities.
"""

import json
import re

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold, train_test_split

from air_quality.data import FEATURES, POLLUTANTS, ROOT, TARGET, load_clean, load_raw, validate

SEED = 42
TRAIN_ROWS = 50_000  # keeps the deployed model file small
FUTURE_DAYS = 60
MODEL_PATH = ROOT / "pm25_model_small.pkl"
METRICS_PATH = ROOT / "reports" / "metrics.json"
README_PATH = ROOT / "README.md"


def forest() -> RandomForestRegressor:
    return RandomForestRegressor(
        n_estimators=30, max_depth=12, min_samples_leaf=5, random_state=SEED, n_jobs=-1
    )


def fit_and_score(model, features, train: pd.DataFrame, test: pd.DataFrame) -> dict:
    sample = train.sample(min(TRAIN_ROWS, len(train)), random_state=SEED)
    model.fit(sample[features], sample[TARGET])
    prediction = model.predict(test[features])
    return {
        "mae": round(mean_absolute_error(test[TARGET], prediction), 2),
        "r2": round(r2_score(test[TARGET], prediction), 3),
    }


def evaluate(df: pd.DataFrame) -> dict:
    train, test = train_test_split(df, test_size=0.2, random_state=SEED)
    results = {
        "random_split": {
            "random_forest": fit_and_score(forest(), FEATURES, train, test),
            "linear_regression": fit_and_score(LinearRegression(), POLLUTANTS, train, test),
        }
    }

    cutoff = df["Timestamp"].max() - pd.Timedelta(days=FUTURE_DAYS)
    past, future = df[df["Timestamp"] < cutoff], df[df["Timestamp"] >= cutoff]
    results["future_months"] = {
        "random_forest": fit_and_score(forest(), FEATURES, past, future),
        "linear_regression": fit_and_score(LinearRegression(), POLLUTANTS, past, future),
    }

    folds = []
    for train_idx, test_idx in GroupKFold(5).split(df, groups=df["City"]):
        seen, unseen = df.iloc[train_idx], df.iloc[test_idx]
        folds.append({
            "cities": sorted(unseen["City"].unique()),
            "random_forest": fit_and_score(forest(), FEATURES, seen, unseen),
            "linear_regression": fit_and_score(LinearRegression(), POLLUTANTS, seen, unseen),
        })
    results["unseen_cities"] = {
        name: {
            "mae": round(sum(f[name]["mae"] for f in folds) / len(folds), 2),
            "r2": round(sum(f[name]["r2"] for f in folds) / len(folds), 3),
        }
        for name in ("random_forest", "linear_regression")
    }
    results["unseen_city_folds"] = folds
    return results


def results_markdown(results: dict) -> str:
    rows = [
        ("Random 80/20 split (optimistic)", "random_split"),
        (f"Last {FUTURE_DAYS} days, trained on earlier data", "future_months"),
        ("Cities never seen in training (5-fold mean)", "unseen_cities"),
    ]
    lines = [
        "| Test | Random Forest MAE | Random Forest R² | Linear Regression MAE |",
        "|---|---:|---:|---:|",
    ]
    for label, key in rows:
        rf, lr = results[key]["random_forest"], results[key]["linear_regression"]
        lines.append(f"| {label} | {rf['mae']:.2f} | {rf['r2']:.3f} | {lr['mae']:.2f} |")
    worst = max(results["unseen_city_folds"], key=lambda f: f["random_forest"]["mae"])
    lines += [
        "",
        f"MAE is in µg/m³. The hardest group of unseen cities ({', '.join(worst['cities'])}) "
        f"has an MAE of {worst['random_forest']['mae']:.2f}.",
    ]
    return "\n".join(lines)


def update_readme(markdown: str) -> None:
    """Refresh the results block so the README cannot drift from the model."""
    text = README_PATH.read_text(encoding="utf-8")
    block = f"<!-- RESULTS:START -->\n{markdown}\n<!-- RESULTS:END -->"
    text = re.sub(
        r"<!-- RESULTS:START -->.*<!-- RESULTS:END -->", lambda _: block, text, flags=re.S
    )
    README_PATH.write_text(text, encoding="utf-8")


def main() -> None:
    checks = validate(load_raw())
    for name, ok in checks.items():
        print(f"[{'PASS' if ok else 'FAIL'}] {name}")
    if not all(checks.values()):
        raise SystemExit("Data validation failed; model was not trained.")

    df = load_clean()
    results = evaluate(df)
    markdown = results_markdown(results)
    print(markdown)

    sample = df.sample(TRAIN_ROWS, random_state=SEED)
    joblib.dump(forest().fit(sample[FEATURES], sample[TARGET]), MODEL_PATH, compress=3)
    METRICS_PATH.parent.mkdir(exist_ok=True)
    report = {"rows": len(df), "cities": int(df["City"].nunique()), "features": FEATURES,
              "validation": checks, "results": results}
    METRICS_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    update_readme(markdown)


if __name__ == "__main__":
    main()
