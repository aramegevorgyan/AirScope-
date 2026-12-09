"""Calendar alignment shared by the training notebooks, research replay and Flask."""
from pathlib import Path
import csv
import gzip
import zipfile
import numpy as np
import pandas as pd

ZONE = "Asia/Yerevan"
START = "2024-07-29"
HIST_END = "2026-11-28"
FINAL_END = "2026-12-08"
STATIONS = {"2960639": ("Aram", 10141051), "2960665": ("Rubinyants", 10141046),
            "2960645": ("Arshakunyats", 10141068)}
PREDICTORS = ["persistence_ug_m3", "hours_through_22", "pm25_lag_1d", "pm25_lag_2d",
              "pm25_lag_7d", "pm25_past_7d_mean", "valid_days_past_7d", "target_season_sin",
              "target_season_cos", "target_is_weekend"]
TARGET = "target_pm25_ug_m3"


def features_from_daily(daily):
    """Use local midnight index; reindex all dates before applying any shift."""
    daily = daily.sort_index().asfreq("D")
    issue = daily.index
    target = issue + pd.Timedelta(days=1)
    values = daily["pm25_daily_ug_m3"]
    past = values.shift(1)
    frame = pd.DataFrame(index=issue)
    frame.index.name = "issue_date"
    frame["issue_time"] = (issue + pd.Timedelta(hours=23)).tz_localize(ZONE)
    frame["target_date"] = target
    frame["target_period_end"] = (target + pd.Timedelta(days=1)).tz_localize(ZONE)
    frame["persistence_ug_m3"] = daily["pm25_through_22_ug_m3"]
    frame["hours_through_22"] = daily["valid_hours_through_22"]
    for lag in (1, 2, 7):
        frame[f"pm25_lag_{lag}d"] = values.shift(lag)
    frame["pm25_past_7d_mean"] = past.rolling(7, min_periods=3).mean()
    frame["valid_days_past_7d"] = past.notna().rolling(7, min_periods=1).sum().astype(int)
    phase = 2 * np.pi * (target.dayofyear - 1) / np.where(target.is_leap_year, 366, 365)
    frame["target_season_sin"] = np.sin(phase)
    frame["target_season_cos"] = np.cos(phase)
    frame["target_is_weekend"] = (target.dayofweek >= 5).astype(int)
    frame[TARGET] = values.shift(-1)
    return frame


def daily_from_hours(hourly, start, end):
    """Hourly means indexed by local interval start; empty calendar days remain explicit."""
    if not hourly.index.is_unique or hourly.index.tz is None:
        raise ValueError("Expected unique timezone-aware hourly means")
    local = hourly.tz_convert(ZONE)
    calendar = pd.date_range(start, end, freq="D")
    def aggregate(series, threshold):
        grouped = series.groupby(series.index.tz_localize(None).normalize())
        counts = grouped.count().reindex(calendar, fill_value=0)
        return counts, grouped.mean().reindex(calendar).where(counts >= threshold)
    n, y = aggregate(local, 18)
    k, x = aggregate(local[local.index.hour < 22], 17)
    return pd.DataFrame({"valid_hours": n, "pm25_daily_ug_m3": y,
                         "valid_hours_through_22": k, "pm25_through_22_ug_m3": x})


def archive_rows(station_id, root=Path("data/raw")):
    records = []
    with zipfile.ZipFile(root / f"{station_id}.zip") as archive:
        for name in sorted(archive.namelist()):
            with archive.open(name) as blob, gzip.open(blob, "rt", encoding="utf-8") as stream:
                for row in csv.DictReader(stream):
                    if (row["location_id"] == station_id and row["parameter"] == "pm25" and
                            (row.get("sensors_id") or row.get("sensor_id")) == str(STATIONS[station_id][1])):
                        records.append((row["datetime"], row["units"], row["value"], name))
    return pd.DataFrame(records, columns=["timestamp", "units", "value", "source_file"])


def clean_archive(records, start=START, end=HIST_END):
    raw = records.copy()
    offsets = raw.timestamp.str.contains(r"(?:Z|[+-]\d\d:\d\d)$", na=False)
    stamp = pd.to_datetime(raw.timestamp.where(offsets), format="mixed", utc=True, errors="coerce")
    value = pd.to_numeric(raw.value, errors="coerce")
    hour = (stamp - pd.Timedelta(microseconds=1)).dt.floor("h").dt.tz_convert(ZONE)
    inside = hour.between(pd.Timestamp(start, tz=ZONE), pd.Timestamp(end, tz=ZONE) + pd.Timedelta(hours=23))
    matched = inside | stamp.isna()
    valid = inside & raw.units.eq("µg/m³") & np.isfinite(value) & value.ge(0)
    candidates = pd.DataFrame({"stamp": stamp[valid], "value": value[valid], "hour": hour[valid]})
    unique = candidates.drop_duplicates(["stamp", "value"])
    conflict = unique.stamp.duplicated(keep=False)
    clean = unique.loc[~conflict]
    audit = {"matched_rows": int(matched.sum()), "invalid_timestamps": int(stamp.isna().sum()),
             "wrong_units": int((inside & raw.units.ne("µg/m³")).sum()),
             "nonfinite": int((inside & ~np.isfinite(value)).sum()), "negative": int((inside & value.lt(0)).sum()),
             "exact_duplicates": len(candidates)-len(unique), "conflict_rows": int(conflict.sum()),
             "conflict_timestamps": int(unique.loc[conflict, "stamp"].nunique()), "retained_records": len(clean)}
    return clean.groupby("hour").value.mean(), audit


def temporal_folds(train):
    from sklearn.model_selection import TimeSeriesSplit
    folds = []
    for earlier, later in TimeSeriesSplit(n_splits=3).split(train):
        cutoff = pd.Timestamp(train.iloc[later[0]].issue_time)
        ends = pd.to_datetime(train.iloc[earlier].target_period_end)
        eligible = earlier[(ends <= cutoff).to_numpy()]
        assert len(eligible) and pd.to_datetime(train.iloc[eligible].target_period_end).max() <= cutoff
        folds.append((eligible, later))
    return folds
