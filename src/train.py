"""Train and compare Linear Regression, Random Forest, and XGBoost models
for predicting public transport arrival delay (minutes).

Split strategy: chronological (train on the first 80% of days, test on the
last 20%), not a random shuffle. The brief asks for time-based analysis, and
a random split would let the model see trips from the same day/route pattern
in both train and test, which overstates how well it'd generalize forward.
"""

import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

from data_prep import load_clean_data
from features import BINARY_FEATURES, CATEGORICAL_FEATURES, NUMERIC_FEATURES, build_feature_table

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
FIG_DIR = ROOT / "reports" / "figures"
METRICS_PATH = ROOT / "reports" / "metrics.json"


def chronological_split(df: pd.DataFrame, X: pd.DataFrame, y: pd.Series, test_frac: float = 0.2):
    cutoff_idx = int(len(df) * (1 - test_frac))
    dates_sorted = df["date"].sort_values()
    cutoff_date = dates_sorted.iloc[cutoff_idx]

    train_mask = df["date"] < cutoff_date
    test_mask = ~train_mask

    print(f"Train: {train_mask.sum()} rows ({df.loc[train_mask, 'date'].min().date()} to "
          f"{df.loc[train_mask, 'date'].max().date()})")
    print(f"Test:  {test_mask.sum()} rows ({df.loc[test_mask, 'date'].min().date()} to "
          f"{df.loc[test_mask, 'date'].max().date()})")

    return X[train_mask], X[test_mask], y[train_mask], y[test_mask]


def make_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
            ("bin", "passthrough", BINARY_FEATURES),
        ]
    )


def evaluate(name: str, y_true, y_pred) -> dict:
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    print(f"{name:20s}  MAE={mae:6.3f}  RMSE={rmse:6.3f}  R2={r2:7.4f}")
    return {"model": name, "mae": mae, "rmse": rmse, "r2": r2}


def feature_names_after_preprocessing(preprocessor: ColumnTransformer) -> list[str]:
    cat_encoder = preprocessor.named_transformers_["cat"]
    cat_names = list(cat_encoder.get_feature_names_out(CATEGORICAL_FEATURES))
    return NUMERIC_FEATURES + cat_names + BINARY_FEATURES


def plot_predicted_vs_actual(y_test, y_pred, name: str) -> None:
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    ax.scatter(y_test, y_pred, alpha=0.3, s=15)
    lims = [min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())]
    ax.plot(lims, lims, "r--", linewidth=1)
    ax.set_xlabel("Actual arrival delay (min)")
    ax.set_ylabel("Predicted arrival delay (min)")
    ax.set_title(f"Predicted vs actual — {name}")
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"predicted_vs_actual_{name.lower().replace(' ', '_')}.png",
                bbox_inches="tight", dpi=120)
    plt.close(fig)


def plot_feature_importance(importances: np.ndarray, names: list[str], name: str) -> None:
    order = np.argsort(importances)[::-1][:15]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh([names[i] for i in order][::-1], importances[order][::-1])
    ax.set_title(f"Top feature importances — {name}")
    fig.tight_layout()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"feature_importance_{name.lower().replace(' ', '_')}.png",
                bbox_inches="tight", dpi=120)
    plt.close(fig)


def main() -> None:
    df = load_clean_data()
    X, y = build_feature_table(df)
    X_train, X_test, y_train, y_test = chronological_split(df, X, y)

    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    results = []

    # Baseline: always predict the training mean. Anything that doesn't
    # beat this isn't learning anything useful from the features.
    baseline = DummyRegressor(strategy="mean").fit(X_train, y_train)
    results.append(evaluate("Baseline (mean)", y_test, baseline.predict(X_test)))

    preprocessor = make_preprocessor()

    lr_pipe = Pipeline([("prep", preprocessor), ("model", LinearRegression())])
    lr_pipe.fit(X_train, y_train)
    results.append(evaluate("Linear Regression", y_test, lr_pipe.predict(X_test)))
    plot_predicted_vs_actual(y_test, lr_pipe.predict(X_test), "Linear Regression")

    rf_grid = {
        "model__n_estimators": [200, 400],
        "model__max_depth": [4, 8, None],
        "model__min_samples_leaf": [1, 5],
    }
    rf_pipe = Pipeline([("prep", preprocessor), ("model", RandomForestRegressor(random_state=42))])
    rf_search = GridSearchCV(rf_pipe, rf_grid, cv=cv, scoring="neg_mean_absolute_error", n_jobs=-1)
    rf_search.fit(X_train, y_train)
    rf_best = rf_search.best_estimator_
    print(f"Random Forest best params: {rf_search.best_params_}")
    results.append(evaluate("Random Forest", y_test, rf_best.predict(X_test)))
    plot_predicted_vs_actual(y_test, rf_best.predict(X_test), "Random Forest")

    xgb_grid = {
        "model__n_estimators": [200, 400],
        "model__max_depth": [3, 5],
        "model__learning_rate": [0.05, 0.1],
    }
    xgb_pipe = Pipeline([("prep", preprocessor),
                          ("model", XGBRegressor(random_state=42, verbosity=0))])
    xgb_search = GridSearchCV(xgb_pipe, xgb_grid, cv=cv, scoring="neg_mean_absolute_error", n_jobs=-1)
    xgb_search.fit(X_train, y_train)
    xgb_best = xgb_search.best_estimator_
    print(f"XGBoost best params: {xgb_search.best_params_}")
    results.append(evaluate("XGBoost", y_test, xgb_best.predict(X_test)))
    plot_predicted_vs_actual(y_test, xgb_best.predict(X_test), "XGBoost")

    feat_names = feature_names_after_preprocessing(rf_best.named_steps["prep"])
    plot_feature_importance(rf_best.named_steps["model"].feature_importances_, feat_names, "Random Forest")
    plot_feature_importance(xgb_best.named_steps["model"].feature_importances_, feat_names, "XGBoost")

    best = min(results[1:], key=lambda r: r["mae"])
    print(f"\nBest model by test MAE: {best['model']}")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    trained_pipes = {"Linear Regression": lr_pipe, "Random Forest": rf_best, "XGBoost": xgb_best}
    for model_name, pipe in trained_pipes.items():
        filename = model_name.lower().replace(" ", "_") + ".joblib"
        joblib.dump(pipe, MODELS_DIR / filename)
    joblib.dump(trained_pipes[best["model"]], MODELS_DIR / "best_model.joblib")

    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.write_text(json.dumps(results, indent=2))
    print(f"Saved metrics -> {METRICS_PATH}")
    print(f"Saved best model ({best['model']}) -> {MODELS_DIR / 'best_model.joblib'}")


if __name__ == "__main__":
    main()
