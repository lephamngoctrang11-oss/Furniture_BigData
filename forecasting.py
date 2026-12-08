from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder
from scipy.sparse import csr_matrix
from xgboost import XGBRegressor

KEYS = ["material_id", "unit"]
LAGS = [f"lag_{offset}" for offset in range(1, 9)]
CATEGORIES = KEYS + ["material_group"]
FEATURES = CATEGORIES + LAGS + [
    "mean_4", "mean_8", "std_8", "min_8", "max_8", "active_ratio", "month", "week_sin", "week_cos",
]
WINDOW = 4
VALIDATION_WEEKS = 3
BASELINE = "Mean4"
FOREST = "RandomForest"
BOOST = "XGBoost"
METHODS = (BASELINE, FOREST, BOOST)
MODEL_PARAMETERS = {
    FOREST: {
        "n_estimators": 90, "max_depth": 12, "max_samples": 0.6, "min_samples_leaf": 3,
        "random_state": 42, "n_jobs": 4,
    },
    BOOST: {
        "objective": "reg:squarederror", "tree_method": "hist", "n_estimators": 200, "max_depth": 5,
        "learning_rate": 0.05, "subsample": 0.9, "colsample_bytree": 0.85, "random_state": 42, "n_jobs": 4,
    },
}


def feature_frame(frame, active_ratio):
    frame = frame.copy()
    rolling = frame[LAGS]
    week = frame["week"].dt.isocalendar().week.astype(float)
    frame["month"] = frame["week"].dt.month
    frame["week_sin"] = np.sin(2 * np.pi * (week - 1) / 52.18)
    frame["week_cos"] = np.cos(2 * np.pi * (week - 1) / 52.18)
    frame["mean_4"] = rolling[LAGS[:WINDOW]].mean(axis=1)
    frame["mean_8"] = rolling.mean(axis=1)
    frame["std_8"] = rolling.std(axis=1, ddof=0)
    frame["min_8"] = rolling.min(axis=1)
    frame["max_8"] = rolling.max(axis=1)
    frame["active_ratio"] = active_ratio
    frame[LAGS] = rolling.fillna(-1.0)
    return frame


def explicit_numeric_values(frame):
    values = np.asarray(frame, dtype=np.float32)
    rows, columns = values.shape
    # XGBoost treats omitted sparse entries as missing. Keep observed numerical zeros stored.
    return csr_matrix((values.ravel(), np.tile(np.arange(columns), rows), np.arange(rows + 1) * columns),
                      shape=values.shape)


def train(history):
    frame = history.sort_values("week").copy()
    grouped = frame.groupby(KEYS)["quantity"]
    for offset, name in enumerate(LAGS, 1):
        frame[name] = grouped.shift(offset)
    active = frame["quantity"].gt(0).astype(int).groupby([frame[key] for key in KEYS])
    previous_count = active.cumcount()
    ratio = (active.cumsum() - frame["quantity"].gt(0)) / previous_count.replace(0, np.nan)
    frame = frame.dropna(subset=LAGS[:WINDOW])
    if frame.empty:
        raise ValueError("Thiếu chuỗi có ít nhất 5 tuần để huấn luyện mô hình.")
    frame = feature_frame(frame, ratio.loc[frame.index])
    models = {}
    for name, estimator in ((FOREST, RandomForestRegressor), (BOOST, XGBRegressor)):
        encoder = OneHotEncoder(handle_unknown="ignore", dtype=np.float32)
        numeric = [field for field in FEATURES if field not in CATEGORIES]
        model = make_pipeline(
            ColumnTransformer([("series", encoder, CATEGORIES),
                               ("numeric", FunctionTransformer(explicit_numeric_values), numeric)], sparse_threshold=1),
            estimator(**MODEL_PARAMETERS[name]),
        )
        models[name] = model.fit(frame[FEATURES], frame["quantity"])
        print(f"Trained {name}: {len(frame):,} weekly rows", flush=True)
    return models


def predict(history, models, weeks):
    grouped = history.sort_values("week").groupby(KEYS)
    rows = []
    for key, group in grouped:
        if len(group) >= WINDOW:
            values = group["quantity"].tail(len(LAGS)).tolist()[::-1]
            rows.append({
                **dict(zip(KEYS, key, strict=True)),
                **dict(zip(LAGS, values)),
                "material_group": group["material_group"].iloc[-1],
                "active_ratio": group["quantity"].gt(0).mean(),
            })
    features = pd.DataFrame(rows, columns=CATEGORIES + LAGS + ["active_ratio"])
    if features.empty:
        raise ValueError("Không có chuỗi vật tư đủ 4 tuần để dự báo.")
    predictions = []
    for name in METHODS:
        rolling = features.copy()
        for week in weeks:
            step = feature_frame(rolling.assign(week=week), rolling["active_ratio"])
            quantity = step["mean_4"].to_numpy() if name == BASELINE else np.maximum(
                0, models[name].predict(step[FEATURES])
            )
            predictions.append(rolling[KEYS + ["active_ratio"]].assign(week=week, prediction=quantity, model=name))
            rolling[LAGS[1:]] = rolling[LAGS[:-1]].to_numpy()
            rolling[LAGS[0]] = quantity
    return pd.concat(predictions, ignore_index=True)


def select_predictions(predictions, method_by_unit):
    methods = predictions["unit"].map(method_by_unit).fillna(BASELINE)
    return predictions.loc[predictions["model"].eq(methods)].copy()


def evaluation(history, weeks, gap, selected=None):
    training = history.loc[history["week"] < weeks[0]]
    actual = history.loc[history["week"].isin(weeks[gap:]), KEYS + ["week", "quantity"]]
    predictions = predict(training, train(training), weeks)
    results = [
        actual.assign(model=name).merge(
            predictions.loc[predictions["model"].eq(name)], on=KEYS + ["week", "model"], how="left",
        )
        for name in METHODS
    ]
    if selected is not None:
        automatic = select_predictions(predictions, selected).rename(columns={"model": "selected_method"})
        results.append(actual.merge(automatic, on=KEYS + ["week"], how="left").assign(model="Selected"))
    return pd.concat(results, ignore_index=True)


def metrics(results, groups):
    valid = results.dropna(subset=["prediction"]).copy()
    valid["absolute_error"] = (valid["quantity"] - valid["prediction"]).abs()
    valid["squared_error"] = valid["absolute_error"] ** 2
    nonzero = valid["quantity"].where(valid["quantity"].gt(0))
    valid["percent_error"] = 100 * valid["absolute_error"] / nonzero
    summary = valid.groupby(groups, as_index=False).agg(
        MAE=("absolute_error", "mean"), MSE=("squared_error", "mean"),
        observations=("absolute_error", "size"),
        MAPE=("percent_error", "mean"), mape_observations=("percent_error", "count"),
    )
    return summary.assign(RMSE=np.sqrt(summary.pop("MSE")))


def build_forecasts(history, observed_through, horizon, output):
    history = history.copy()
    history["week"] = pd.to_datetime(history["week"])
    if "material_group" not in history:
        history["material_group"] = "Chưa phân nhóm"
    history["material_group"] = history["material_group"].fillna("Chưa phân nhóm").astype(str)
    weeks = pd.DatetimeIndex(sorted(history["week"].unique()))
    gap = int(observed_through.weekday() != 6)
    span = VALIDATION_WEEKS + gap
    if len(weeks) < 7 + 2 * span:
        raise ValueError(f"Cần ít nhất {7 + 2 * span} tuần đầy đủ để tách huấn luyện, chọn mô hình và kiểm tra.")
    tuning = evaluation(history, weeks[-2 * span:-span], gap)
    tuning_scores = metrics(tuning, ["unit", "model"])
    if tuning_scores.empty:
        raise ValueError("Không có dự báo hợp lệ trong giai đoạn chọn mô hình.")
    winners = tuning_scores.sort_values(["MAE", "model"]).drop_duplicates("unit")
    selected = dict(zip(winners["unit"], winners["model"], strict=True))
    holdout = evaluation(history, weeks[-span:], gap, selected)
    holdout["demand_pattern"] = pd.Series(pd.NA, index=holdout.index, dtype="string")
    covered = holdout["active_ratio"].notna()
    holdout.loc[covered, "demand_pattern"] = np.where(
        holdout.loc[covered, "active_ratio"].ge(0.75), "regular", "intermittent",
    )
    holdout_scores = metrics(holdout, ["unit", "model"])
    series_scores = metrics(holdout, KEYS + ["model"])
    tuning_scores.to_csv(output / "validation_metrics.csv", index=False, encoding="utf-8-sig")
    holdout_scores.to_csv(output / "holdout_metrics.csv", index=False, encoding="utf-8-sig")
    series_scores.to_csv(output / "series_metrics.csv", index=False, encoding="utf-8-sig")
    metrics(holdout, ["unit", "demand_pattern", "model"]).to_csv(
        output / "frequency_metrics.csv", index=False, encoding="utf-8-sig"
    )

    models = train(history)
    future = pd.date_range(weeks[-1] + pd.Timedelta(weeks=1), periods=horizon + gap, freq="W-MON")
    alternatives = predict(history, models, future)
    alternatives["partial_week"] = alternatives["week"].eq(future[0]) & bool(gap)
    forecast = select_predictions(alternatives, selected)
    for name, frame in (("forecast", forecast), ("forecast_by_method", alternatives),
                        ("holdout_predictions", holdout)):
        frame.to_csv(output / f"{name}.csv", index=False, encoding="utf-8-sig")
        frame.to_parquet(output / f"{name}.parquet", index=False, compression="snappy")
    joblib.dump({"model": models[FOREST], "models": models, "method_by_unit": selected,
                 "feature_columns": FEATURES},
                output / "forecast_model.joblib")
    scored = holdout.loc[holdout["model"].eq("Selected"), "prediction"].notna().sum()
    actual_rows = holdout.loc[:, KEYS + ["week"]].drop_duplicates().shape[0]
    patterns = holdout.loc[covered, KEYS + ["demand_pattern"]].drop_duplicates()["demand_pattern"]
    return {
        "methods_by_unit": selected, "history_weeks": len(weeks),
        "selection_start": str(weeks[-2 * span + gap].date()),
        "selection_end": str(weeks[-span - 1].date()),
        "holdout_start": str(weeks[-span + gap].date()), "holdout_end": str(weeks[-1].date()),
        "holdout_rows": actual_rows, "holdout_scored_rows": int(scored),
        "candidate_methods": list(METHODS),
        "feature_columns": FEATURES,
        "holdout_demand_patterns": {key: int(value) for key, value in patterns.value_counts().items()},
        "model_parameters": MODEL_PARAMETERS,
        "partial_week_excluded": bool(gap), "horizon": horizon,
        "forecast_series": len(forecast[KEYS].drop_duplicates()),
    }
