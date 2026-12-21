#!/usr/bin/env python3
"""Train a GPS + vehicle-history SAFER fuel model from the trip CSV.

Install:
    pip install numpy pandas scikit-learn xgboost joblib

Run:
    python train_safer_fuel_history.py --input fuel_trips.csv

This is a *trip-level* fuel prediction baseline, NOT a fuel optimizer.
Uses GPS, distance, duration and earlier completed trips for vehicle history. No OBD required.
Recorded fuel_consumption must be independently verified for provenance.

Outputs (under --output):
    model.joblib, metrics.json, feature_importance.csv,
    trip_features.csv, split_manifest.csv,
    validation_predictions.csv, test_predictions.csv

Defaults are based on the supplied dataset and need unit verification:
    mileage * 0.001 = km; GPS speed * 0.036 = km/h.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor


INPUT_COLUMNS = [
    "trip_id", "driver_id", "vehicle_id", "start_time", "end_time",
    "mileage", "fuel_consumption", "gps_aggregated_data",
]
META_COLUMNS = {
    "trip_id", "driver_id", "vehicle_id", "fuel_l", "fuel_l_per_100km",
    "start_time", "end_time",
}


def as_float(value):
    try:
        result = float(value)
        return result if np.isfinite(result) else np.nan
    except (TypeError, ValueError):
        return np.nan


def extract_gps_features(raw_json, speed_scale: float, max_gap: float):
    """Summarize time-ordered GPS observations for a single trip."""
    try:
        points = json.loads(raw_json) if isinstance(raw_json, str) else raw_json
    except (TypeError, ValueError):
        return None
    if not isinstance(points, list):
        return None

    rows = []
    for p in points:
        if not isinstance(p, dict):
            continue
        timestamp = as_float(p.get("dt"))
        if np.isfinite(timestamp):
            rows.append((
                timestamp,
                as_float(p.get("speed")),
                as_float(p.get("speed_limit")),
                str(p.get("road_type")) if p.get("road_type") is not None else "",
            ))
    if len(rows) < 3:
        return None

    gps = pd.DataFrame(rows, columns=["time", "speed", "speed_limit", "road_type"])
    gps = gps.sort_values("time").drop_duplicates("time", keep="last")
    if len(gps) < 3:
        return None

    t = gps["time"].to_numpy(dtype=float)
    speed = gps["speed"].to_numpy(dtype=float) * speed_scale
    limit = gps["speed_limit"].to_numpy(dtype=float)
    roads = gps["road_type"].to_numpy()
    valid_speed = np.isfinite(speed) & (speed >= 0) & (speed <= 250)
    if valid_speed.sum() < 3:
        return None

    dt = np.diff(t)
    valid_pairs = (
        (dt > 0) & (dt <= max_gap)
        & valid_speed[:-1] & valid_speed[1:]
    )
    acceleration = (speed[1:] - speed[:-1]) / 3.6 / np.maximum(dt, 1e-8)
    acceleration = acceleration[valid_pairs]
    accelerating = acceleration[acceleration > 0.2]
    braking = -acceleration[acceleration < -0.2]
    observed_speeds = speed[valid_speed]
    valid_limit = valid_speed & np.isfinite(limit) & (limit > 0)

    def average(values):
        return float(np.mean(values)) if len(values) else 0.0

    def p95(values):
        return float(np.percentile(values, 95)) if len(values) else 0.0

    features = {
        "gps_points": int(len(gps)),
        "gps_span_seconds": float(t[-1] - t[0]),
        "gps_covered_seconds": float(dt[valid_pairs].sum()),
        "speed_mean_kmh": average(observed_speeds),
        "speed_p95_kmh": p95(observed_speeds),
        "speed_max_kmh": float(np.max(observed_speeds)),
        "speed_std_kmh": float(np.std(observed_speeds)),
        "stopped_fraction": float(np.mean(observed_speeds <= 1)),
        "slow_fraction": float(np.mean(observed_speeds <= 10)),
        "acceleration_mean_mps2": average(accelerating),
        "acceleration_p95_mps2": p95(accelerating),
        "braking_mean_mps2": average(braking),
        "braking_p95_mps2": p95(braking),
        "hard_acceleration_fraction": float(np.mean(acceleration > 0.8)) if len(acceleration) else 0.0,
        "hard_braking_fraction": float(np.mean(acceleration < -0.8)) if len(acceleration) else 0.0,
        "speed_limit_coverage": float(np.mean(valid_limit)),
        "overspeed_fraction": float(np.mean(speed[valid_limit] > limit[valid_limit] * 1.1)) if valid_limit.any() else np.nan,
    }
    for code in ("1", "2", "3", "4"):
        features[f"road_type_{code}_fraction"] = float(np.mean(roads == code))
    return features


def load_trips(args):
    """Read the original CSV and reject only bad trip/fuel/GPS records."""
    df = pd.read_csv(args.input, usecols=INPUT_COLUMNS, low_memory=False)
    rejected = Counter()
    records = []

    for row in df.itertuples(index=False):
        distance = as_float(row.mileage) * args.mileage_scale
        fuel = as_float(row.fuel_consumption)
        duration = as_float(row.end_time) - as_float(row.start_time)
        if (
            not np.isfinite(distance) or distance < args.min_distance
            or not np.isfinite(fuel) or fuel <= 0
            or not np.isfinite(duration) or duration <= 0
            or pd.isna(row.vehicle_id)
        ):
            rejected["invalid_trip"] += 1
            continue
        fuel_l100 = 100.0 * fuel / distance
        if not (args.min_l100 <= fuel_l100 <= args.max_l100):
            rejected["implausible_consumption"] += 1
            continue

        features = extract_gps_features(row.gps_aggregated_data, args.speed_scale, args.max_gap)
        if features is None:
            rejected["insufficient_gps"] += 1
            continue
        # Coverage = valid, short GPS intervals divided by full trip duration.
        # This does not treat long gaps as observed driving.
        coverage = min(1.0, features["gps_covered_seconds"] / duration)
        if coverage < args.min_gps_coverage:
            rejected["low_gps_coverage"] += 1
            continue
        features.pop("gps_span_seconds")
        features.pop("gps_covered_seconds")
        records.append({
            "trip_id": row.trip_id,
            "start_time": as_float(row.start_time),
            "end_time": as_float(row.end_time),
            "driver_id": row.driver_id,
            "vehicle_id": row.vehicle_id,
            "distance_km": distance,
            "duration_seconds": duration,
            "gps_coverage": coverage,
            "fuel_l": fuel,
            "fuel_l_per_100km": fuel_l100,
            **features,
        })
    return pd.DataFrame(records), dict(rejected), len(df)


def chronological_split(data: pd.DataFrame, train_fraction: float = 0.70,
                        validation_fraction: float = 0.15):
    """Chronological holdout with a purge for trips crossing period boundaries."""
    data = data.sort_values(["start_time", "end_time", "trip_id"]).reset_index(drop=True)
    n = len(data)
    train_cut = float(data.iloc[int(n * train_fraction)]["start_time"])
    test_cut = float(data.iloc[int(n * (train_fraction + validation_fraction))]["start_time"])
    train = data[(data.start_time < train_cut) & (data.end_time <= train_cut)].copy()
    validation = data[(data.start_time >= train_cut) & (data.start_time < test_cut)
                      & (data.end_time <= test_cut)].copy()
    test = data[data.start_time >= test_cut].copy()
    if min(map(len, (train, validation, test))) == 0:
        raise ValueError("Empty chronological partition; check input timestamps")
    return train, validation, test, {"train_cut": train_cut, "test_cut": test_cut,
                                    "purged_trips": n - len(train) - len(validation) - len(test)}


def add_vehicle_history(train, validation, test, min_history_trips=1):
    """Attach past-only vehicle consumption, with strictly prior trip end times.

    Training: causal per-vehicle history from prior finished training trips.
    Validation/test: history frozen at train cutoff, no held-out fuel targets used.
    """
    train = train.sort_values(["start_time", "end_time", "trip_id"]).copy()
    validation = validation.copy()
    test = test.copy()
    global_l100 = 100 * train.fuel_l.sum() / train.distance_km.sum()

    # Each query's history excludes any trip not completed before its start.
    by_vehicle = {}
    for vehicle, part in train.groupby("vehicle_id"):
        part = part.sort_values("end_time")
        by_vehicle[vehicle] = (
            part.end_time.to_numpy(float),
            np.cumsum(part.fuel_l.to_numpy(float)),
            np.cumsum(part.distance_km.to_numpy(float)),
        )

    def populate(part, strictly_prior):
        levels, counts = [], []
        for row in part.itertuples(index=False):
            history = by_vehicle.get(row.vehicle_id)
            if history is None:
                count, fuel, distance = 0, 0.0, 0.0
            else:
                ends, fuels, distances = history
                # End time must be strictly earlier than trip start time.
                count = int(np.searchsorted(ends, row.start_time, side="left")) if strictly_prior else len(ends)
                fuel = float(fuels[count-1]) if count else 0.0
                distance = float(distances[count-1]) if count else 0.0
            levels.append(100 * fuel / distance if count >= min_history_trips and distance > 0
                          else global_l100)
            counts.append(count)
        part["vehicle_historical_l100km"] = levels
        part["vehicle_history_trip_count"] = counts
        return part

    return (populate(train, True), populate(validation, False),
            populate(test, False), global_l100)


def evaluate(actual, predicted, distance):
    y = np.asarray(actual, dtype=float)
    pred = np.maximum(np.asarray(predicted, dtype=float), 0.0)
    d = np.asarray(distance, dtype=float)
    error = np.abs(y - pred)
    return {
        "mae_l": float(mean_absolute_error(y, pred)),
        "wape_pct": float(100 * error.sum() / y.sum()),
        "r2": float(r2_score(y, pred)) if len(y) > 1 else None,
        "rmse_l": float(np.sqrt(mean_squared_error(y, pred))),
        "mae_l_per_100km": float(np.mean(100 * error / d)),
        "aggregate_error_pct": float(100 * (pred.sum() - y.sum()) / y.sum()),
        "actual_total_l": float(y.sum()),
        "predicted_total_l": float(pred.sum()),
    }


def make_model(args):
    return XGBRegressor(
        objective="reg:squarederror", n_estimators=args.trees, max_depth=6,
        learning_rate=0.03, subsample=0.8, colsample_bytree=0.8,
        min_child_weight=2, reg_lambda=1.0, tree_method="hist",
        random_state=args.seed, n_jobs=args.jobs,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("../datasets/input/fuel_trips.csv"))
    parser.add_argument("--output", type=Path, default=Path("fuel_model"))
    parser.add_argument("--speed-scale", type=float, default=0.036)
    parser.add_argument("--mileage-scale", type=float, default=0.001)
    parser.add_argument("--min-distance", type=float, default=0.5)
    parser.add_argument("--min-l100", type=float, default=1.0)
    parser.add_argument("--max-l100", type=float, default=80.0)
    parser.add_argument("--max-gap", type=float, default=30.0)
    parser.add_argument("--min-gps-coverage", type=float, default=0.5)
    parser.add_argument("--min-history-trips", type=int, default=1)
    parser.add_argument("--trees", type=int, default=800)
    parser.add_argument("--jobs", type=int, default=-1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    data, rejected, count = load_trips(args)
    if len(data) < 100:
        raise RuntimeError(f"Only {len(data)} usable trips; rejected: {rejected}")

    train, validation, test, split_info = chronological_split(data)
    train, validation, test, global_l100 = add_vehicle_history(
        train, validation, test, args.min_history_trips
    )
    features = [c for c in data.columns if c not in META_COLUMNS]
    features += ["vehicle_historical_l100km", "vehicle_history_trip_count"]
    args.output.mkdir(parents=True, exist_ok=True)

    print(f"Loaded {count:,} trips; usable {len(data):,} across {data.vehicle_id.nunique()} vehicles")
    print(f"Usable distance: {data.distance_km.sum():,.1f} km; rejected: {rejected}")
    print(f"Chronological split: {len(train)} train / {len(validation)} validation / {len(test)} test; purged: {split_info['purged_trips']}")
    print("Training GPS + vehicle history XGBoost ...", flush=True)
    model = make_model(args)
    model.fit(train[features], train.fuel_l,
              eval_set=[(validation[features], validation.fuel_l)], verbose=False)

    results = {}
    for name, part in (("validation", validation), ("test", test)):
        distance = part.distance_km.to_numpy(float)
        predictions = {
            "xgboost": np.maximum(model.predict(part[features]), 0),
            "vehicle_historical_baseline": distance * part.vehicle_historical_l100km.to_numpy(float) / 100,
        }
        results[name] = {
            "trips": len(part), "vehicles": int(part.vehicle_id.nunique()),
            "distance_km": float(distance.sum()),
            "vehicles_without_training_history": int(part.loc[part.vehicle_history_trip_count == 0, "vehicle_id"].nunique()),
            "models": {key: evaluate(part.fuel_l, pred, distance) for key, pred in predictions.items()},
        }
        table = part[["trip_id", "vehicle_id", "start_time", "distance_km", "fuel_l",
                      "vehicle_historical_l100km", "vehicle_history_trip_count"]].copy()
        for key, pred in predictions.items():
            table[key + "_predicted_l"] = pred
        table.to_csv(args.output / f"{name}_predictions.csv", index=False)

    bundle = {
        "model": model, "features": features,
        "speed_scale": args.speed_scale, "mileage_scale": args.mileage_scale,
        "vehicle_history_l100km": dict(zip(train.groupby("vehicle_id").fuel_l.sum().index,
            (100 * train.groupby("vehicle_id").fuel_l.sum() / train.groupby("vehicle_id").distance_km.sum()).values)),
        "fleet_history_l100km": global_l100,
        "history_requires_prior_completed_trips": True,
    }
    joblib.dump(bundle, args.output / "model.joblib")
    pd.DataFrame({"feature": features, "importance": model.feature_importances_}).sort_values(
        "importance", ascending=False).to_csv(args.output / "feature_importance.csv", index=False)
    pd.concat([part.assign(split=name) for name, part in
               (("train", train), ("validation", validation), ("test", test))],
              ignore_index=True).to_csv(args.output / "trip_features.csv", index=False)
    pd.concat([part[["trip_id", "vehicle_id", "start_time", "end_time"]].assign(split=name)
               for name, part in (("train", train), ("validation", validation), ("test", test))]
             ).to_csv(args.output / "split_manifest.csv", index=False)
    summary = {
        "raw_trips": count, "usable_trips": len(data),
        "usable_distance_km": float(data.distance_km.sum()),
        "vehicles": int(data.vehicle_id.nunique()), "rejected": rejected,
        "seed": args.seed, "split": split_info,
        "features": features,
        "historical_feature_policy": "Train: completed trips ending before current start. Validation/test: frozen training-only history, excluding held-out targets.",
        "results": results,
        "caveat": "Fuel target provenance unverified; predicts trip fuel, not counterfactual savings.",
    }
    (args.output / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    for name, item in results.items():
        print(f"\n{name.upper()}: {item['trips']} trips / {item['vehicles']} vehicles")
        for label, metric in item["models"].items():
            print(f"  {label:<29} WAPE={metric['wape_pct']:6.2f}%  MAE={metric['mae_l']:.4f} L")
    print(f"Saved to {args.output}")


if __name__ == "__main__":
    main()
