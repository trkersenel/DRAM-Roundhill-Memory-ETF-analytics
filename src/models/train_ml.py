"""Train and evaluate the classical ML model zoo.

Targets
-------
H1  : next-day log-return  -> reconstructed next-day price
H5  : next-week log-return -> reconstructed next-week price
H21 : next-month direction (classification, up/down)

We model *returns*, not raw prices: price levels are non-stationary and a
naive persistence forecast looks deceptively good. Metrics are reported on
the reconstructed price so they stay interpretable (MAE/RMSE/MAPE/R2), and a
persistence baseline is always included for honesty.

Split: chronological 80/20 (no shuffling, no leakage).
Outputs -> data/processed/: model_metrics.csv, trend_metrics.csv,
predictions_H{1,5}.parquet, trend_predictions.parquet,
feature_importance.csv, shap_summary.csv
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRegressor
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (accuracy_score, f1_score, mean_absolute_error,
                             mean_squared_error, r2_score)
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier, XGBRegressor

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config import DATA_PROCESSED, RANDOM_STATE, TEST_FRACTION

warnings.filterwarnings("ignore")

EXCLUDE = {"Open", "High", "Low", "Volume", "TARGET_H1", "TARGET_H5",
           "TARGET_H21_UP", "OBV"}  # OBV is a raw cumsum -> non-stationary


def load() -> tuple[pd.DataFrame, list[str]]:
    ds = pd.read_parquet(DATA_PROCESSED / "model_dataset.parquet")
    # normalise price-level features into ratios vs close (stationarity)
    close = ds["Close"]
    for col in [c for c in ds.columns if c.startswith(("SMA_", "EMA_", "BB_MID",
                "BB_UPPER", "BB_LOWER", "VWAP"))]:
        ds[col] = ds[col] / close - 1
    features = [c for c in ds.columns if c not in EXCLUDE and c != "Close"]
    return ds, features


def regression_models():
    return {
        "LinearRegression": LinearRegression(),
        "RandomForest": RandomForestRegressor(n_estimators=300, max_depth=8,
                                              min_samples_leaf=5, n_jobs=-1,
                                              random_state=RANDOM_STATE),
        "XGBoost": XGBRegressor(n_estimators=400, max_depth=4, learning_rate=0.03,
                                subsample=0.8, colsample_bytree=0.8,
                                random_state=RANDOM_STATE, verbosity=0),
        "LightGBM": LGBMRegressor(n_estimators=400, max_depth=4, learning_rate=0.03,
                                  subsample=0.8, colsample_bytree=0.8,
                                  random_state=RANDOM_STATE, verbose=-1),
        "CatBoost": CatBoostRegressor(iterations=400, depth=4, learning_rate=0.03,
                                      random_seed=RANDOM_STATE, verbose=0),
    }


def classification_models():
    return {
        "LogisticRegression": LogisticRegression(max_iter=2000),
        "RandomForest": RandomForestClassifier(n_estimators=300, max_depth=8,
                                               min_samples_leaf=5, n_jobs=-1,
                                               random_state=RANDOM_STATE),
        "XGBoost": XGBClassifier(n_estimators=400, max_depth=4, learning_rate=0.03,
                                 subsample=0.8, colsample_bytree=0.8,
                                 random_state=RANDOM_STATE, verbosity=0),
        "LightGBM": LGBMClassifier(n_estimators=400, max_depth=4, learning_rate=0.03,
                                   subsample=0.8, colsample_bytree=0.8,
                                   random_state=RANDOM_STATE, verbose=-1),
        "CatBoost": CatBoostClassifier(iterations=400, depth=4, learning_rate=0.03,
                                       random_seed=RANDOM_STATE, verbose=0),
    }


def price_metrics(y_true_price, y_pred_price) -> dict:
    return {
        "MAE": mean_absolute_error(y_true_price, y_pred_price),
        "RMSE": np.sqrt(mean_squared_error(y_true_price, y_pred_price)),
        "MAPE_pct": 100 * np.mean(np.abs((y_true_price - y_pred_price) / y_true_price)),
        "R2": r2_score(y_true_price, y_pred_price),
    }


def run_regression(ds, features, horizon: int, tag: str):
    target_col = f"TARGET_H{horizon}"
    data = ds.dropna(subset=[target_col])
    X = data[features]
    log_ret = np.log(data[target_col] / data["Close"])
    split = int(len(data) * (1 - TEST_FRACTION))
    X_tr, X_te = X.iloc[:split], X.iloc[split:]
    y_tr, y_te = log_ret.iloc[:split], log_ret.iloc[split:]
    close_te = data["Close"].iloc[split:]
    price_te = data[target_col].iloc[split:]

    scaler = StandardScaler().fit(X_tr)
    X_tr_s = pd.DataFrame(scaler.transform(X_tr), index=X_tr.index, columns=features)
    X_te_s = pd.DataFrame(scaler.transform(X_te), index=X_te.index, columns=features)

    rows, preds = [], {"actual": price_te}
    # persistence baseline: tomorrow's price = today's price
    rows.append({"horizon": tag, "model": "Baseline (persistence)",
                 **price_metrics(price_te, close_te),
                 "dir_accuracy_pct": np.nan})
    for name, model in regression_models().items():
        Xtr = X_tr_s if name == "LinearRegression" else X_tr
        Xte = X_te_s if name == "LinearRegression" else X_te
        model.fit(Xtr, y_tr)
        pred_price = close_te * np.exp(model.predict(Xte))
        dir_acc = 100 * float((np.sign(model.predict(Xte)) == np.sign(y_te)).mean())
        rows.append({"horizon": tag, "model": name,
                     **price_metrics(price_te, pred_price),
                     "dir_accuracy_pct": dir_acc})
        preds[name] = pred_price
        if name == "XGBoost":
            fitted_xgb = model
    pd.DataFrame(preds).to_parquet(DATA_PROCESSED / f"predictions_H{horizon}.parquet")
    return rows, fitted_xgb, X_te


def run_trend(ds, features):
    data = ds.dropna(subset=["TARGET_H21_UP"])
    X, y = data[features], data["TARGET_H21_UP"].astype(int)
    split = int(len(data) * (1 - TEST_FRACTION))
    X_tr, X_te = X.iloc[:split], X.iloc[split:]
    y_tr, y_te = y.iloc[:split], y.iloc[split:]

    scaler = StandardScaler().fit(X_tr)
    X_tr_s = pd.DataFrame(scaler.transform(X_tr), index=X_tr.index, columns=features)
    X_te_s = pd.DataFrame(scaler.transform(X_te), index=X_te.index, columns=features)

    rows, preds = [], {"actual_up": y_te}
    rows.append({"model": "Baseline (always up)",
                 "accuracy_pct": 100 * y_te.mean(), "f1": np.nan})
    for name, model in classification_models().items():
        Xtr = X_tr_s if name == "LogisticRegression" else X_tr
        Xte = X_te_s if name == "LogisticRegression" else X_te
        model.fit(Xtr, y_tr)
        p = model.predict(Xte)
        rows.append({"model": name,
                     "accuracy_pct": 100 * accuracy_score(y_te, p),
                     "f1": f1_score(y_te, p)})
        preds[name] = pd.Series(model.predict_proba(Xte)[:, 1], index=X_te.index)
    pd.DataFrame(preds).to_parquet(DATA_PROCESSED / "trend_predictions.parquet")
    return rows


def explain(model, X_te, features):
    import shap
    imp = pd.DataFrame({"feature": features,
                        "importance": model.feature_importances_})
    imp.sort_values("importance", ascending=False).to_csv(
        DATA_PROCESSED / "feature_importance.csv", index=False)

    explainer = shap.TreeExplainer(model)
    sample = X_te.iloc[-min(250, len(X_te)):]
    sv = explainer.shap_values(sample)
    shap_df = pd.DataFrame({
        "feature": features,
        "mean_abs_shap": np.abs(sv).mean(axis=0),
    }).sort_values("mean_abs_shap", ascending=False)
    shap_df.to_csv(DATA_PROCESSED / "shap_summary.csv", index=False)
    # store raw values for the beeswarm-style dashboard plot
    pd.DataFrame(sv, index=sample.index, columns=features).to_parquet(
        DATA_PROCESSED / "shap_values.parquet")
    sample.to_parquet(DATA_PROCESSED / "shap_sample.parquet")


def main() -> None:
    ds, features = load()
    print(f"dataset {ds.shape}, {len(features)} features")

    all_rows = []
    for horizon, tag in ((1, "next_day"), (5, "next_week")):
        rows, xgb_model, X_te = run_regression(ds, features, horizon, tag)
        all_rows += rows
        print(pd.DataFrame(rows).round(3).to_string(index=False))
    pd.DataFrame(all_rows).round(4).to_csv(DATA_PROCESSED / "model_metrics.csv", index=False)

    trend_rows = run_trend(ds, features)
    pd.DataFrame(trend_rows).round(3).to_csv(DATA_PROCESSED / "trend_metrics.csv", index=False)
    print(pd.DataFrame(trend_rows).round(3).to_string(index=False))

    explain(xgb_model, X_te, features)   # H5 XGBoost explanations
    print("feature importance + SHAP written")


if __name__ == "__main__":
    main()
