#!/usr/bin/env python3
"""SAFER driver fuel batch optimizer: Fuzzy rules propose, the fuel model evaluates.

Requires train_safer_fuel.py and the matching model's trip_features.csv.
Database credentials are db.user, db.password, db.host, db.port, db.database
in fuel.properties in the working directory. Batch writes one JSON report with per-trip strategies
and per-trip evaluations.
"""
from __future__ import annotations
from functools import partial
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
from typing import Any, Literal

import joblib
import pandas as pd
from pydantic import BaseModel, Field

@dataclass
class Settings:
    properties: dict[str, str] = field(repr=False)
    model: Path
    source_table: str
    results_table: str
    organization_id: int
    training_script: Path
    history: Path | None
    end_date: str | None
    obd_speed_scale: float
    max_gap: float
    min_coverage: float
    output: Path


def load_settings(path=Path("fuel.properties")):
    properties = {}
    for number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith(("#", "!")):
            continue
        key, separator, value = line.partition("=")
        if not separator or not key.strip():
            raise ValueError(f"{path}:{number}: expected key=value")
        properties[key.strip()] = value.strip()

    def required(key):
        value = properties.get(key)
        if not value:
            raise ValueError(f"{path}: missing value for {key}")
        return value

    model = properties.get("fuel.model")
    model_path = Path(model) if model else Path(required("fuel.model.output.dir")) / "model.joblib"
    history = properties.get("fuel.history")
    settings = Settings(
        properties=properties,
        model=model_path.expanduser().resolve(),
        source_table=required("fuel.source_table"),
        results_table=required("fuel.results_table"),
        organization_id=int(required("fuel.organization_id")),
        training_script=Path(required("fuel.training_script")).expanduser(),
        history=Path(history).expanduser() if history else None,
        end_date=properties.get("fuel.end_date") or None,
        obd_speed_scale=float(required("fuel.obd_speed_scale")),
        max_gap=float(required("fuel.max_gap")),
        min_coverage=float(required("fuel.min_coverage")),
        output=Path(required("fuel.output")).expanduser(),
    )
    if settings.results_table == settings.source_table:
        raise ValueError("Results table must differ from the source table")
    for key in ("obd_speed_scale", "max_gap"):
        value = getattr(settings, key)
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"fuel.{key} must be finite and positive")
    if not 0 <= settings.min_coverage <= 1:
        raise ValueError("fuel.min_coverage must be between 0 and 1")
    return settings



class Constraints(BaseModel):
    max_extra_time_pct: float = Field(default=10, ge=0, le=100)
    max_duration_seconds: float | None = Field(default=None, gt=0)
    speed_limit_kmh: float | None = Field(default=None, gt=0, le=160)
    driver_hours_remaining_seconds: float | None = Field(default=None, ge=0)
    delivery_time_remaining_seconds: float | None = Field(default=None, ge=0)


class Proposal(BaseModel):
    action: Literal["reduce_idling", "smooth_acceleration", "cap_speed"]
    # Percent reduction for reduce_idling and smooth_acceleration.
    reduction_pct: float | None = Field(default=None, ge=0, le=100)
    # Cap in km/h for cap_speed.
    target_kmh: float | None = Field(default=None, gt=0, le=160)
    reason: str = Field(default="", max_length=500)
    fuzzy: dict[str, Any] = Field(default_factory=dict)


def load_model(path):
    if not path.is_file():
        raise FileNotFoundError(f"Missing trained model: {path}")
    bundle = joblib.load(path)
    if not isinstance(bundle, dict) or not {"model", "features", "fleet_history_l100km"} <= bundle.keys():
        raise ValueError("Expected training bundle with model, features and fleet history")
    return bundle


def predict(features: dict[str, float | None], bundle) -> float:
    columns = bundle["features"]
    missing = [name for name in columns if name not in features]
    if missing:
        raise ValueError(f"Missing model features: {missing}")
    frame = pd.DataFrame([{name: features[name] for name in columns}], columns=columns, dtype=float)
    fuel = float(bundle["model"].predict(frame)[0])
    if not math.isfinite(fuel):
        raise ValueError("Fuel predictor returned nonfinite output")
    return max(0.0, fuel)


# Starting policy values, not learned fuel-saving percentages. Tune for the fleet.
# Each input has low/medium/high anchors and corresponding singleton outputs.
FUZZY_RULES = {
    "reduce_idling": ((0.02, 0.10, 0.25), (0.0, 15.0, 35.0)),
    "smooth_acceleration": ((0.01, 0.05, 0.15), (0.0, 15.0, 35.0)),
    "cap_speed": ((60.0, 90.0, 120.0), (0.0, 5.0, 15.0)),
}
FUZZY_POLICY_VERSION = "sugeno-v1"


def fuzzy_output(value, anchors, outputs):
    """Zero-order Sugeno inference with shoulder/triangular memberships.

    Low and high saturate outside the anchors. Medium peaks at the middle
    anchor. Adjacent memberships overlap and sum to one, so the weighted
    output changes continuously across the input range.
    """
    low, middle, high = anchors
    low_degree = max(0.0, min(1.0, (middle - value) / (middle - low)))
    high_degree = max(0.0, min(1.0, (value - middle) / (high - middle)))
    medium_degree = 1.0 - low_degree - high_degree
    memberships = {"low": low_degree, "medium": medium_degree, "high": high_degree}
    output = sum(degree * consequent for degree, consequent in zip(memberships.values(), outputs))
    return output, memberships


def recommend_strategies(features, constraints=None):
    """Generate bounded proposals from observed trip metrics without network calls."""
    constraints = constraints or Constraints()
    for key, value in features.items():
        if value is not None and not math.isfinite(float(value)):
            raise ValueError(f"Feature {key} must be finite or missing")
    duration = features.get("duration_seconds")
    distance = features.get("distance_km")
    if duration is None or duration <= 0 or distance is None or distance <= 0:
        raise ValueError("duration_seconds and distance_km must be positive")

    coverage = features.get("gps_coverage")
    idle_seconds = features.get("engine_on_idle_seconds")
    idle_fraction = None
    if coverage is not None and 0 < coverage <= 1 and idle_seconds is not None:
        idle_fraction = min(1.0, max(0.0, idle_seconds / (duration * coverage)))
    inputs = {
        "reduce_idling": ("observed_idle_fraction", idle_fraction),
        "smooth_acceleration": ("hard_acceleration_fraction", features.get("hard_acceleration_fraction")),
        "cap_speed": ("speed_p95_kmh", features.get("speed_p95_kmh")),
    }
    proposals = []
    for action, (input_name, value) in inputs.items():
        if value is None or value < 0:
            continue
        anchors, outputs = FUZZY_RULES[action]
        amount, memberships = fuzzy_output(value, anchors, outputs)
        if amount <= 0:
            continue
        evidence = {
            "policy_version": FUZZY_POLICY_VERSION,
            "input": input_name, "value": value,
            "memberships": memberships, "output_pct": amount,
        }
        if action == "cap_speed":
            maximum = features.get("speed_max_kmh")
            target = max(50.0, min(160.0, value * (1 - amount / 100)))
            if constraints.speed_limit_kmh is not None:
                target = min(target, constraints.speed_limit_kmh)
            if target < 50 or maximum is None or maximum <= target:
                continue
            proposals.append(Proposal(
                action=action, target_kmh=target, fuzzy=evidence,
                reason=f"95th-percentile speed is {value:.1f} km/h; evaluate a {target:.1f} km/h cap through trip replay.",
            ))
        else:
            if action == "reduce_idling":
                if not features.get("stopped_fraction"):
                    continue
                reason = (f"Engine-on idle time is {value:.1%} of observed time; "
                          f"evaluate reducing avoidable idling by {amount:.1f}%.")
            else:
                if value > 1:
                    raise ValueError("hard_acceleration_fraction must be between zero and one")
                reason = (f"Hard acceleration fraction is {value:.1%}; "
                          f"evaluate reducing it by {amount:.1f}%.")
            proposals.append(Proposal(action=action, reduction_pct=amount, reason=reason, fuzzy=evidence))
    return proposals


def scenario(original: dict[str, float], proposals: list[Proposal], constraints: Constraints, replay_cap=None):
    """Apply bounded heuristic changes to summary metrics, checking time limits.

    Speed caps use the observed trip trace when supplied. Other changes are
    exploratory adjustments to aggregate features.
    """
    x = dict(original)
    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    initial_duration = x["duration_seconds"]
    if initial_duration <= 0 or x["distance_km"] <= 0:
        raise ValueError("distance_km and duration_seconds must be positive")

    max_duration = initial_duration * (1 + constraints.max_extra_time_pct / 100)
    for limit in (constraints.max_duration_seconds,
                  constraints.driver_hours_remaining_seconds,
                  constraints.delivery_time_remaining_seconds):
        if limit is not None:
            max_duration = min(max_duration, limit)

    def reject(p: Proposal, why: str):
        rejected.append({"proposal": p.model_dump(exclude_none=True), "reason": why})

    # Replay first so later aggregate actions use the capped driving profile.
    for p in sorted(proposals, key=lambda item: item.action != "cap_speed"):
        if p.action in ("reduce_idling", "smooth_acceleration"):
            if p.reduction_pct is None or not (0 < p.reduction_pct <= 40):
                reject(p, "Must specify reduction_pct in (0, 40]")
                continue
            frac = p.reduction_pct / 100
            if p.action == "reduce_idling":
                stopped = x.get("stopped_fraction") or 0.0
                if stopped <= 0:
                    reject(p, "No observed stopped_fraction")
                    continue
                # As an exploratory proxy, shorten trip duration by reduced stopped time.
                # Other speed metrics are not modified since GPS sample weights are unknown.
                idle_seconds = x.get("engine_on_idle_seconds", x["duration_seconds"] * stopped)
                if not idle_seconds:
                    reject(p, "No observed engine-on idle time")
                    continue
                removed = min(idle_seconds, x["duration_seconds"] * stopped) * frac
                x["duration_seconds"] -= removed
                x["stopped_fraction"] = max(0.0, (initial_duration * stopped - removed) / x["duration_seconds"])
                x["slow_fraction"] = max(x["stopped_fraction"],
                                          (x.get("slow_fraction") or 0.0) * (1 - frac * 0.5))
            else:
                hard = x.get("hard_acceleration_fraction") or 0.0
                if hard <= 0:
                    reject(p, "No hard accelerations in trip summary")
                    continue
                x["hard_acceleration_fraction"] = hard * (1 - frac)
                # Do NOT invent changes to mean/p95 acceleration without original samples.
        elif p.action == "cap_speed":
            cap = p.target_kmh
            if cap is None or cap < 50:
                reject(p, "Specify a speed cap >= 50 km/h")
                continue
            if constraints.speed_limit_kmh is not None and cap > constraints.speed_limit_kmh:
                reject(p, "Requested cap exceeds supplied speed limit")
                continue
            maximum = x.get("speed_max_kmh") or 0
            if maximum <= cap:
                reject(p, "Maximum recorded speed already below cap")
                continue
            if replay_cap is None:
                reject(p, "Trip readings unavailable for speed-cap replay")
                continue
            try:
                capped = replay_cap(cap)
            except ValueError as exc:
                reject(p, str(exc))
                continue
            if capped["duration_seconds"] > max_duration + 1e-9:
                reject(p, "Speed cap would exceed the trip time allowance")
                continue
            x = capped
        else:
            reject(p, "Unsupported action")
            continue
        accepted.append(p.model_dump(exclude_none=True))

    if x["duration_seconds"] > max_duration + 1e-9:
        raise ValueError("Trip duration violates operational time constraints")
    return x, accepted, rejected


def load_training_module(path):
    import importlib.util

    spec = importlib.util.spec_from_file_location("fuel_training", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def database_engine(settings):
    from sqlalchemy import create_engine
    from sqlalchemy.engine import URL

    properties = settings.properties
    return create_engine(URL.create(
        "mysql+pymysql", username=properties["db.user"],
        password=properties["db.password"], host=properties["db.host"],
        port=int(properties.get("db.port", 3306)),
        database=properties["db.database"], query={"charset": "utf8mb4"},
    ))


def read_database_trips(settings, start, end):
    from sqlalchemy import MetaData, Table, select

    engine = database_engine(settings)
    schema, separator, name = settings.source_table.partition(".")
    if not separator:
        schema, name = None, schema
    try:
        with engine.connect() as connection:
            table = Table(name, MetaData(), schema=schema, autoload_with=connection)
            query = select(table).where(
                table.c.organization_id == settings.organization_id,
                table.c.dt >= start.date(), table.c.dt < end.date(),
            ).order_by(table.c.dt, table.c.trip_id)
            return pd.read_sql(query, connection)
    finally:
        engine.dispose()


def telemetry_objects(value):
    """Normalize a JSON object, list or encoded JSON into dictionary records."""
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            return [], 1
    if isinstance(value, dict):
        return [value], 0
    if value is None:
        return [], 0
    if not isinstance(value, list):
        return [], 1

    objects = []
    malformed = 0
    for item in value:
        if isinstance(item, str):
            try:
                item = json.loads(item)
            except ValueError:
                malformed += 1
                continue
        if isinstance(item, dict):
            objects.append(item)
        else:
            malformed += 1
    return objects, malformed


def trip_readings(row):
    """Parse and order timestamped readings from one source row."""

    records, malformed = telemetry_objects(row["data"])
    points = []
    for record in records:
        if record.get("type") != "pid":
            continue
        readings, invalid_readings = telemetry_objects(record.get("data"))
        malformed += invalid_readings
        for reading in readings:
            timestamp = reading.get("dt")
            if timestamp is None:
                timestamp = record.get("dt")
            points.append({
                "dt": timestamp,
                "speed": reading.get("obdSpeed"),
                "rpm": reading.get("rpm"),
                "speed_limit": record.get("speed_limit"),
                "road_type": record.get("road_type"),
            })
    if malformed:
        print(f"Trip {row['id']}: skipped {malformed} malformed telemetry entries", flush=True)
    if len(points) < 3:
        raise ValueError(f"Fewer than three PID readings ({len(points)} parsed, {malformed} malformed entries)")
    frame = pd.DataFrame(points)
    for column in ["dt", "speed", "rpm"]:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame = frame.dropna(subset=["dt"]).sort_values("dt").drop_duplicates("dt", keep="last")
    if len(frame) < 3:
        raise ValueError("Fewer than three timestamped PID readings")
    return frame


def capped_readings(frame, settings, cap):
    """Preserve each observed interval's trapezoidal distance under capped endpoint speeds."""
    records = frame.to_dict("records")
    scale = settings.obd_speed_scale
    elapsed = records[0]["dt"]
    output = []
    previous = None
    delayed = False
    for record in records:
        speed = record["speed"] * scale
        valid = math.isfinite(speed) and 0 <= speed <= 250
        clipped = min(speed, cap) if valid else speed
        if previous is not None:
            dt = record["dt"] - previous["dt"]
            duration = dt
            if last_valid and valid and dt <= settings.max_gap and last_speed + speed > 0:
                duration = dt * ((last_speed + speed) / (last_clipped + clipped))
                delayed |= duration > dt
                # Subdivide stretched valid intervals to preserve the extractor's gap rule.
                parts = max(1, math.ceil(duration / settings.max_gap))
                for index in range(1, parts):
                    fraction = index / parts
                    output.append({**previous, "dt": elapsed + duration * fraction,
                                   "speed": (last_clipped + fraction * (clipped - last_clipped)) / scale})
            elapsed += duration
        output.append({**record, "dt": elapsed, "speed": clipped / scale})
        previous = record
        last_valid, last_speed, last_clipped = valid, speed, clipped
    if not delayed:
        raise ValueError("No observed driving interval exceeds the proposed cap")
    return pd.DataFrame(output)


def trip_features(row, settings, training, history, bundle, frame=None):
    import numpy as np

    if frame is None:
        frame = trip_readings(row)
    times = frame.dt.to_numpy(float)
    if len(history) and times[0] <= history.end_time.max():
        raise ValueError("Trip overlaps training history; use trips after model training for savings evaluation")
    duration = float(times[-1] - times[0])
    features = training.extract_gps_features(frame.to_dict("records"), settings.obd_speed_scale, settings.max_gap)
    if features is None or duration <= 0:
        raise ValueError("Insufficient valid speed observations")
    coverage = min(1.0, features.pop("gps_covered_seconds") / duration)
    features.pop("gps_span_seconds")
    if coverage < settings.min_coverage:
        raise ValueError(
            f"Observed coverage {coverage:.1%} below required {settings.min_coverage:.1%}; "
            f"{len(frame)} readings across {duration / 3600:.2f} hours, "
            f"{coverage * duration:.0f} observed seconds with max_gap={settings.max_gap:g}s"
        )

    speed = frame.speed.to_numpy(float) * settings.obd_speed_scale
    intervals = np.diff(times)
    valid = (intervals > 0) & (intervals <= settings.max_gap)
    valid &= np.isfinite(speed[:-1]) & np.isfinite(speed[1:])
    valid &= (speed[:-1] >= 0) & (speed[1:] >= 0) & (speed[:-1] <= 250) & (speed[1:] <= 250)
    # Distance covers observed intervals only; coverage is reported with every trip.
    distance = float(np.sum((speed[:-1][valid] + speed[1:][valid]) / 2 * intervals[valid]) / 3600)
    if distance <= 0:
        raise ValueError("No observed driving distance")
    rpm = frame.rpm.to_numpy(float)
    idle = valid & (speed[:-1] <= 1) & (speed[1:] <= 1) & (rpm[:-1] > 0) & (rpm[1:] > 0)
    idle_seconds = float(intervals[idle].sum())
    if frame.road_type.isna().all():
        for code in ("1", "2", "3", "4"):
            features[f"road_type_{code}_fraction"] = None
    # This file is emitted by the supplied training script. Held-out targets are excluded.
    prior = history[(history.vehicle_id == row["vehicle_id"]) & (history.end_time < times[0])]
    historical_distance = prior.distance_km.sum()
    historical_l100 = (
        100 * prior.fuel_l.sum() / historical_distance
        if len(prior) and historical_distance > 0
        else bundle["fleet_history_l100km"]
    )
    features.update(
        distance_km=distance, duration_seconds=duration, gps_coverage=coverage,
        vehicle_historical_l100km=float(historical_l100),
        vehicle_history_trip_count=len(prior),
        engine_on_idle_seconds=idle_seconds,
    )
    features = {key: None if value is None or pd.isna(value) else float(value)
                for key, value in features.items()}
    return features


def speed_cap_features(cap, *, frame, row, settings, training, history, bundle):
    replay = capped_readings(frame, settings, cap)
    return trip_features(row, settings, training, history, bundle, frame=replay)


def evaluate_strategy(features, proposals, bundle, replay_cap=None):
    baseline = predict(features, bundle)
    modified, accepted, rejected = scenario(features, proposals, Constraints(), replay_cap)
    revised = predict(modified, bundle) if accepted else baseline
    return {
        "baseline_fuel_l": baseline, "scenario_fuel_l": revised,
        "observed_distance_km": features["distance_km"],
        "observed_coverage": features["gps_coverage"],
        "estimated_savings_l": baseline - revised,
        "scenario_duration_seconds": modified["duration_seconds"],
        "duration_change_seconds": modified["duration_seconds"] - features["duration_seconds"],
        "accepted": accepted, "not_evaluated": rejected,
    }


def run_driver_batch(settings):
    bundle = load_model(settings.model)
    end = pd.Timestamp(settings.end_date or pd.Timestamp.now(tz="UTC").date()).normalize()
    start = end - pd.Timedelta(days=30)
    training = load_training_module(settings.training_script)
    history_path = settings.history or settings.model.parent / "trip_features.csv"
    history = pd.read_csv(history_path)
    history = history.loc[history["split"] == "train"].copy()
    for column in ["end_time", "distance_km", "fuel_l"]:
        history[column] = pd.to_numeric(history[column], errors="raise")
    if history[["end_time", "distance_km", "fuel_l"]].isna().any().any():
        raise ValueError("Training history contains missing timestamps, distance or fuel")
    trips = read_database_trips(settings, start, end)
    report = {
        "organization_id": settings.organization_id,
        "period_start": str(start.date()), "period_end_exclusive": str(end.date()),
        "evaluation_status": "EXPLORATORY_AGGREGATE_FEATURE_WHAT_IF",
        "recommendation_engine": FUZZY_POLICY_VERSION,
        "assumptions": {
            "obd_speed_scale": settings.obd_speed_scale,
            "distance": "Speed integrated over observed intervals only",
            "missing_road_features": "Passed as missing values to XGBoost",
            "history": "Prior completed training trips from the supplied history file",
            "scope": "Vehicle IDs in the model history must belong to the selected organization",
            "interpretation": "Model-estimated changes; actual savings require validation",
        },
        "drivers": [],
    }
    for (organization_id, driver_id), group in trips.groupby(["organization_id", "driver_id"], dropna=False):
        driver = {
            "organization_id": int(organization_id),
            "driver_id": None if pd.isna(driver_id) else int(driver_id),
            "trips_total": len(group), "trips_evaluated": 0,
            "skipped_trips": [], "strategies": [],
        }
        prepared = []
        trip_status = {}
        errors = {}
        for row in group.to_dict("records"):
            trip_id = int(row["trip_id"])
            try:
                if pd.isna(driver_id):
                    raise ValueError("Missing driver_id")
                frame = trip_readings(row)
                features = trip_features(row, settings, training, history, bundle, frame=frame)
                baseline = predict(features, bundle)
            except (ValueError, KeyError, TypeError) as exc:
                trip_status[trip_id] = "skipped"
                errors[trip_id] = str(exc)
                driver["skipped_trips"].append({"trip_id": trip_id, "reason": str(exc)})
                continue

            prepared.append((trip_id, features))
            driver["baseline_fuel_l"] = driver.get("baseline_fuel_l", 0) + baseline
            driver["observed_distance_km"] = driver.get("observed_distance_km", 0) + features["distance_km"]
            try:
                proposals = recommend_strategies(features)
                scenarios = [(p.action, [p]) for p in proposals]
                if len(proposals) > 1:
                    scenarios.append(("combined", proposals))
                strategies = []
                replay_cap = partial(speed_cap_features, frame=frame, row=row, settings=settings,
                                     training=training, history=history, bundle=bundle)
                for name, actions in scenarios:
                    result = evaluate_strategy(features, actions, bundle, replay_cap)
                    savings = result["estimated_savings_l"]
                    strategies.append({
                        "trip_id": trip_id, "strategy": name,
                        "recommendations": [p.model_dump(exclude_none=True) for p in actions],
                        "baseline_fuel_l": baseline, "scenario_fuel_l": result["scenario_fuel_l"],
                        "estimated_savings_l": savings,
                        "estimated_savings_pct": 100 * savings / baseline if baseline else None,
                        "trips_with_accepted_actions": int(bool(result["accepted"])),
                        "trips": [{"trip_id": trip_id, **result}],
                    })
                driver["strategies"].extend(strategies)
                trip_status[trip_id] = "evaluated" if proposals else "no_recommendations"
                driver["trips_evaluated"] += 1
            except (RuntimeError, ValueError) as exc:
                trip_status[trip_id] = "failed"
                errors[trip_id] = str(exc)
                print(f"Driver {driver_id}, trip {trip_id}: {exc}", flush=True)

        statuses = set(trip_status.values())
        if statuses == {"skipped"}:
            driver["status"] = "no_usable_trips"
        elif len(statuses) == 1:
            driver["status"] = next(iter(statuses))
        else:
            driver["status"] = "mixed"
        driver["trip_statuses"] = [
            {"trip_id": key, "status": status, "reason": errors.get(key)}
            for key, status in trip_status.items()
        ]
        report["drivers"].append(driver)
        save_report(settings.output, report)
        rows = trip_result_rows(group, driver, prepared, bundle, trip_status, errors)
        persist_trip_results(settings, rows)
        print(f"Driver {driver_id}: {driver['status']} ({driver['trips_evaluated']}/{len(group)} trips)", flush=True)
        save_report(settings.output, report)
    save_report(settings.output, report)


def trip_result_rows(group, driver, prepared, bundle, trip_status, errors):
    features_by_trip = dict(prepared)
    strategies_by_trip = {}
    for strategy in driver["strategies"]:
        for result in strategy["trips"]:
            strategies_by_trip.setdefault(result["trip_id"], []).append({
                "strategy": strategy["strategy"],
                "recommendations": strategy["recommendations"],
                **result,
            })
    rows = []
    for source in group.to_dict("records"):
        trip_id = int(source["trip_id"])
        features = features_by_trip.get(trip_id)
        strategies = strategies_by_trip.get(trip_id, [])
        # Combined is explicitly evaluated; individual savings are never added.
        selected = next((item for item in strategies if item["strategy"] == "combined"),
                        strategies[0] if strategies else None)
        baseline = predict(features, bundle) if features is not None else None
        scenario_fuel = savings = savings_pct = None
        status = trip_status[trip_id]
        if status == "evaluated":
            if selected and selected["accepted"]:
                scenario_fuel = selected["scenario_fuel_l"]
                savings = baseline - scenario_fuel
                savings_pct = 100 * savings / baseline if baseline else None
            else:
                status = "unscored"
        elif status == "no_recommendations":
            scenario_fuel, savings = baseline, 0.0
            savings_pct = 0.0 if baseline else None
        rows.append({
            "organization_id": int(source["organization_id"]),
            "trip_id": trip_id,
            "driver_id": driver["driver_id"],
            "vehicle_id": None if pd.isna(source["vehicle_id"]) else int(source["vehicle_id"]),
            "dt": pd.Timestamp(source["dt"]).date(),
            "trip_info": rounded({
                "distance_km": features.get("distance_km") if features else None,
                "duration_seconds": features.get("duration_seconds") if features else None,
                "observed_coverage": features.get("gps_coverage") if features else None,
                "engine_on_idle_seconds": features.get("engine_on_idle_seconds") if features else None,
            }),
            "recommendations": rounded({
                "engine": FUZZY_POLICY_VERSION,
                "selected_strategy": selected["strategy"] if selected else None,
                "strategies": strategies,
                "reason": errors.get(trip_id),
            }),
            "initial_fuel_l": rounded(baseline),
            "expected_fuel_l": rounded(scenario_fuel),
            "expected_savings_l": rounded(savings),
            "expected_savings_pct": rounded(savings_pct),
            "status": status,
        })
    return rows


def persist_trip_results(settings, rows):
    from sqlalchemy import MetaData, Table, func
    from sqlalchemy.dialects.mysql import insert

    if not rows:
        return
    schema, separator, name = settings.results_table.partition(".")
    if not separator:
        schema, name = None, schema
    engine = database_engine(settings)
    try:
        with engine.begin() as connection:
            table = Table(name, MetaData(), schema=schema, autoload_with=connection)
            statement = insert(table)
            updates = {column.name: statement.inserted[column.name]
                       for column in table.columns
                       if not column.primary_key and column.name != "updated_at"}
            updates["updated_at"] = func.current_timestamp()
            connection.execute(statement.on_duplicate_key_update(**updates), rows)
    finally:
        engine.dispose()


def rounded(value):
    if isinstance(value, float):
        return round(value, 3) if math.isfinite(value) else None
    if isinstance(value, dict):
        return {key: rounded(item) for key, item in value.items()}
    if isinstance(value, list):
        return [rounded(item) for item in value]
    return value


def save_report(path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(rounded(report), indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


if __name__ == "__main__":
    run_driver_batch(load_settings())

