"""Leakage-safe hourly windows for Task 2; source timezone is an explicit assumption (Europe/Paris by default)."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

ROOT = Path(__file__).resolve().parent
PRED_COLUMN = "Production"
CALENDAR_COLUMNS = ["hour_sin", "hour_cos", "doy_sin", "doy_cos"]
FEATURE_COLUMNS = [PRED_COLUMN, *CALENDAR_COLUMNS]


@dataclass
class PreparedData:
    data: pd.DataFrame
    scaled: pd.DataFrame
    windows: dict[str, dict[str, np.ndarray]]
    target_scaler: MinMaxScaler
    metadata: dict
    ambiguous_rows: pd.DataFrame


def resolve_data_path(path: str | Path | None = None) -> Path:
    if path is not None:
        candidate = Path(path)
        if not candidate.is_absolute():
            candidate = ROOT / candidate
        if not candidate.is_file():
            raise FileNotFoundError(candidate)
        return candidate
    for candidate in [ROOT / "Energy Production Dataset.csv", ROOT / "Data/Energy Production Dataset.csv"]:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError("Energy Production Dataset.csv: expected in project root or Data/")


def clean_hourly(raw: pd.DataFrame, timezone: str = "Europe/Paris"):
    """Do not infer the order of shuffled fall-back hours or fabricate labels.

    The source timezone is an explicit assumption, not proven provenance. Rows
    with ambiguous local times are exported for audit. Their UTC slots stay NaN;
    every window containing a missing input OR target is excluded later.
    """
    required = {"Date", "Start_Hour", PRED_COLUMN}
    if not required.issubset(raw.columns):
        raise ValueError(f"Missing columns: {required - set(raw.columns)}")
    hour = pd.to_numeric(raw["Start_Hour"], errors="raise")
    if not (hour.between(0, 23) & hour.eq(np.floor(hour))).all():
        raise ValueError("Start_Hour must contain integers from 0 to 23")
    dates = pd.to_datetime(raw["Date"], format="%m/%d/%Y", errors="raise")
    local = pd.DatetimeIndex(dates + pd.to_timedelta(hour, unit="h"))
    if local.isna().any():
        raise ValueError("Missing dates")
    production = pd.to_numeric(raw[PRED_COLUMN], errors="raise").astype(float)
    if not np.isfinite(production).all() or (production < 0).any():
        raise ValueError("Production must be finite and nonnegative")
    # Raise on nonexistent local times rather than silently shifting timestamps.
    localized = local.tz_localize(timezone, ambiguous="NaT", nonexistent="raise")
    ambiguous = localized.isna()
    ambiguous_rows = raw.loc[ambiguous].copy()
    ambiguous_rows["local_timestamp"] = local[ambiguous].astype(str)
    ambiguous_rows["reason"] = "ambiguous_DST_order_without_UTC_offset"
    index = localized[~ambiguous].tz_convert("UTC")
    if index.has_duplicates:
        raise ValueError("Duplicate timestamps outside ambiguous DST hours; inspect source")
    observed = pd.DataFrame({PRED_COLUMN: production.to_numpy()[~ambiguous]}, index=index).sort_index()
    if observed.empty:
        raise ValueError("No unambiguous observations")
    data = observed.asfreq("h")
    data.index.name = "timestamp"
    data["target_observed"] = data[PRED_COLUMN].notna()
    calendar = data.index.tz_convert(timezone)
    hour_phase = calendar.hour.to_numpy() / 24
    # Leap years and fractional days handled explicitly; phase resets each year.
    year_length = np.where(calendar.is_leap_year, 366.0, 365.0)
    year_phase = (calendar.dayofyear.to_numpy() - 1 + hour_phase) / year_length
    data["hour_sin"] = np.sin(2 * np.pi * hour_phase)
    data["hour_cos"] = np.cos(2 * np.pi * hour_phase)
    data["doy_sin"] = np.sin(2 * np.pi * year_phase)
    data["doy_cos"] = np.cos(2 * np.pi * year_phase)
    audit = {
        "raw_rows": len(raw),
        "timezone_assumption": timezone,
        "time_axis": "UTC, hourly elapsed time; calendar features in source timezone",
        "ambiguous_raw_rows_excluded": int(ambiguous.sum()),
        "hourly_rows": len(data),
        "missing_UTC_slots": int((~data["target_observed"]).sum()),
        "missing_policy": "keep NaN; exclude any window with missing input or target; no imputation",
    }
    return data, ambiguous_rows, audit


def make_windows(data, scaled, start, stop, lookback=24, horizon=5):
    """Targets [t, ..., t+4] stay inside [start, stop); history ends at t-1.

    Validation/test use observed history available at each rolling origin,
    including history in a previous split. This is rolling evaluation, not one
    fixed-origin forecast covering the entire test period.
    """
    if lookback < 1 or horizon < 1 or not 0 <= start < stop <= len(data):
        raise ValueError("Invalid window/split configuration")
    features = scaled[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
    target = scaled[PRED_COLUMN].to_numpy(dtype=np.float32)
    eligible = np.arange(max(start, lookback), stop - horizon + 1, dtype=np.int64)
    # Prefix sums check a whole history+target span without allocating all windows.
    invalid = ~np.isfinite(features).all(axis=1)
    missing_prefix = np.r_[0, np.cumsum(invalid)]
    valid = missing_prefix[eligible + horizon] == missing_prefix[eligible - lookback]
    starts = eligible[valid]
    if not len(starts):
        raise ValueError("No valid windows in split")
    history_positions = starts[:, None] + np.arange(-lookback, 0)
    target_positions = starts[:, None] + np.arange(horizon)
    timestamps = data.index.tz_convert(None).to_numpy(dtype="datetime64[ns]")
    return {
        "X": features[history_positions],
        "y": target[target_positions, None],
        "future_calendar": scaled[CALENDAR_COLUMNS].to_numpy(dtype=np.float32)[target_positions],
        "forecast_start": timestamps[starts],
        "input_end": timestamps[starts - 1],
        "target_timestamps": timestamps[target_positions],
        "start_positions": starts,
        "candidate_count": np.array(len(eligible)),
        "excluded_count": np.array((~valid).sum()),
    }


def prepare(path=None, *, timezone="Europe/Paris", lookback=24, horizon=5,
            train_ratio=0.70, val_ratio=0.15):
    if lookback < 1 or horizon < 1:
        raise ValueError("Lookback and horizon must be positive")
    if not (0 < train_ratio < 1 and 0 < val_ratio < 1 - train_ratio):
        raise ValueError("Invalid split ratios")
    path = resolve_data_path(path)
    raw = pd.read_csv(path)
    data, ambiguous_rows, audit = clean_hourly(raw, timezone)
    n = len(data)
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))
    boundaries = {"train": (0, train_end), "validation": (train_end, val_end), "test": (val_end, n)}
    data["split"] = "test"
    data.iloc[:train_end, data.columns.get_loc("split")] = "train"
    data.iloc[train_end:val_end, data.columns.get_loc("split")] = "validation"
    observed_train = data.iloc[:train_end].loc[lambda x: x["target_observed"], [PRED_COLUMN]]
    target_scaler = MinMaxScaler().fit(observed_train)
    scaled = data.copy()
    # Keep calendar sin/cos in [-1,1]; only Production needs a fitted transform.
    scaled[PRED_COLUMN] = target_scaler.transform(data[[PRED_COLUMN]]).ravel()
    windows = {
        name: make_windows(data, scaled, start, stop, lookback, horizon)
        for name, (start, stop) in boundaries.items()
    }
    split_report = {}
    for name, (start, stop) in boundaries.items():
        w = windows[name]
        positions = w["start_positions"]
        assert (positions >= start).all() and (positions + horizon <= stop).all()
        assert (w["input_end"] < w["target_timestamps"][:, 0]).all()
        assert np.isfinite(w["X"]).all() and np.isfinite(w["y"]).all()
        split_report[name] = {
            "start_position": start, "stop_position_exclusive": stop,
            "start_UTC": str(data.index[start]), "end_UTC": str(data.index[stop - 1]),
            "rows": stop - start, "windows": len(w["X"]),
            "excluded_missing_windows": int(w["excluded_count"]),
            "X_shape": list(w["X"].shape), "y_shape": list(w["y"].shape),
        }
    metadata = {
        **audit, "csv_file": path.name,
        "csv_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "pred_column": PRED_COLUMN, "feature_columns": FEATURE_COLUMNS,
        "future_calendar_columns": CALENDAR_COLUMNS,
        "lookback": lookback, "horizon": horizon,
        "alignment": "input [t-lookback,...,t-1]; output [t,...,t+horizon-1]",
        "evaluation": "rolling origin; observed history available before every forecast; stride=1",
        "target_unit": "MWh assumed from original notebook; confirm with dataset documentation",
        "scaling": "MinMaxScaler fit only on observed train Production; calendar unchanged; no clipping",
        "train_target_min": float(target_scaler.data_min_[0]),
        "train_target_max": float(target_scaler.data_max_[0]),
        "splits": split_report,
    }
    return PreparedData(data, scaled, windows, target_scaler, metadata, ambiguous_rows)


def inverse_target(values, scaler):
    values = np.asarray(values)
    restored = scaler.inverse_transform(values.reshape(-1, 1)).reshape(values.shape)
    return restored


def save_prepared(prepared: PreparedData, output_dir=ROOT / "outputs/preprocesstask2_khoi"):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    prepared.data.to_csv(output_dir / "hourly_unscaled.csv", index_label="timestamp")
    for name, windows in prepared.windows.items():
        frame = prepared.scaled.loc[prepared.scaled["split"].eq(name)].copy()
        frame["Production_MWh"] = prepared.data.loc[frame.index, PRED_COLUMN]
        frame.to_csv(output_dir / f"{name}.csv", index_label="timestamp")
        np.savez_compressed(output_dir / f"{name}_windows.npz", **windows)
    joblib.dump(prepared.target_scaler, output_dir / "target_scaler.joblib")
    prepared.ambiguous_rows.to_csv(output_dir / "ambiguous_DST_rows.csv", index=False)
    (output_dir / "preprocessing_metadata.json").write_text(
        json.dumps(prepared.metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )


# Shared evaluation helpers, calculated after inverse scaling.
def _as_matrix(values):
    values = np.asarray(values, dtype=np.float64)
    if values.ndim == 3 and values.shape[-1] == 1:
        values = values[..., 0]
    if values.ndim != 2 or not values.size or not np.isfinite(values).all():
        raise ValueError("Expected finite nonempty (N,H) or (N,H,1) arrays")
    return values


def _scores(truth, prediction):
    error = prediction - truth
    sst = np.sum((truth - truth.mean()) ** 2)
    # NSE equals predictive R² for the same observations/weights/aggregation.
    efficiency = 1 - np.sum(error ** 2) / sst if truth.size > 1 and sst > 0 else np.nan
    return {"R2": efficiency, "NSE": efficiency,
            "MAE": np.mean(np.abs(error)), "RMSE": np.sqrt(np.mean(error ** 2)),
            "Bias": np.mean(error)}


def sequence_metrics(y_true, y_pred):
    """Call AFTER inverse scaling. Never calculate R² separately on each 5-point sample.

    pooled_pairs counts overlapping target times once per origin/horizon pair;
    macro_horizons is the arithmetic mean of individual horizon metrics. These
    aggregations are distinct, particularly for RMSE and R²/NSE.
    """
    truth, prediction = _as_matrix(y_true), _as_matrix(y_pred)
    if truth.shape != prediction.shape:
        raise ValueError("Truth and prediction shapes differ")
    rows = {f"h{h + 1}": _scores(truth[:, h], prediction[:, h]) for h in range(truth.shape[1])}
    result = pd.DataFrame.from_dict(rows, orient="index")
    result.loc["macro_horizons"] = result.mean(axis=0, skipna=False)
    result.loc["pooled_pairs"] = _scores(truth.ravel(), prediction.ravel())
    result.index.name = "aggregation"
    return result


def baseline_predictions(X, horizon=5, season=24):
    """Scaled predictions; inverse-transform with the same target scaler as y."""
    X = np.asarray(X)
    if X.ndim != 3 or not np.isfinite(X).all() or horizon < 1:
        raise ValueError("Expected finite (N,lookback,features), positive horizon")
    if X.shape[1] < season or not 1 <= horizon <= season:
        raise ValueError("Seasonal baseline requires lookback>=season>=horizon>=1")
    return {
        "persistence": np.repeat(X[:, -1:, 0], horizon, axis=1)[..., None],
        f"seasonal_{season}h": X[:, -season: -season + horizon if horizon < season else None, :1],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=None)
    parser.add_argument("--timezone", default="Europe/Paris")
    parser.add_argument("--lookback", type=int, default=24)
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/preprocesstask2_khoi")
    args = parser.parse_args()
    prepared = prepare(args.data, timezone=args.timezone, lookback=args.lookback, horizon=args.horizon)
    save_prepared(prepared, args.output)
    print(json.dumps(prepared.metadata, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
