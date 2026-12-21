# SAFER daily fuel optimizer

The optimizer uses GPS data and vehicle history to estimate how proposed driving changes could affect fuel consumption. It groups trip recommendations by driver. Estimated savings are model predictions, not measured outcomes.

## Set up

Run these commands from the repository root with Python 3.11 or newer.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
```

## Prepare the model

If you already have a trusted model, place `model.joblib` and `trip_features.csv` from the same training run in `models/`. Otherwise, train on a trip CSV with these columns.

```csv
trip_id,driver_id,vehicle_id,start_time,end_time,mileage,fuel_consumption,gps_aggregated_data
```

Verify the fuel measurements and check the mileage and speed scales against your data before training.

```sh
python train_safer_fuel.py --input /path/to/fuel_trips.csv --output models
```

Review `models/metrics.json` for validation and test results. The optimizer uses the training rows in `trip_features.csv` for vehicle history.

## Configure and run the daily batch

For a new installation, copy the template once.

```sh
cp -n fuel.properties.example fuel.properties
```

Fill in the blank values in `fuel.properties`. Set the MySQL connection details, organization ID and two distinct table names. Both tables must already exist. The account needs read access to the source and insert and update access to the results table. See `read_database_trips` and `trip_result_rows` in `fuel_optimizer.py` for the query and output fields.

By default, the batch reads the previous 30 complete days, excluding today in UTC. To choose another exclusive end date, add a line such as `fuel.end_date=2026-01-31`.

**Check the destination before running.** The batch inserts results and updates rows on duplicate keys as each driver finishes. An interrupted run can leave partial results.

```sh
python fuel_optimizer.py
```

The default report is `fuel_results/driver_fuel_recommendations.json`. Check each driver's `trip_statuses` for skipped trips and reasons. Each run replaces the report at the configured path.


