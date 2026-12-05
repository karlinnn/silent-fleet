"""Part 0: Merge 1.x CSVs and 2.x parquet, clean, flag, reconcile with devices.csv, and log."""

from pathlib import Path
import numpy as np
import pandas as pd

RAW_DIR = Path("data/raw")
CLEAN_DIR = Path("data/clean")
ASSUMPTIONS_PATH = Path("ASSUMPTIONS.md")

FW_1X_UNITS = [
    "SV-0001", "SV-0006", "SV-0016", "SV-0020", "SV-0022", "SV-0023",
    "SV-0029", "SV-0032", "SV-0033", "SV-0036", "SV-0046", "SV-0048",
]

TARGET_COLS = [
    "device_id", "timestamp", "grid_voltage_v", "grid_power_w", "pv_power_w",
    "load_power_w", "battery_voltage_v", "battery_current_a", "battery_soc_pct",
    "battery_soh_pct", "battery_temp_c", "cell_imbalance_mv", "battery_status",
    "fault_code", "cycle_count",
]

STATE_MAP = {"CHG": "charging", "DSG": "discharging", "IDLE": "idle"}


def map_err_code(series: pd.Series) -> tuple[pd.Series, int]:
    """Map integer 0..6 to 'E00'..'E06'; other non-null values to 'UNKNOWN'."""
    out = pd.Series(pd.NA, index=series.index, dtype="string")
    non_null = series.notna()
    unknown_count = 0
    if non_null.any():
        num = pd.to_numeric(series[non_null], errors="coerce")
        valid = num.notna() & (num % 1 == 0) & (num >= 0) & (num <= 6)
        out.loc[num.index[valid]] = num[valid].astype(int).map(lambda x: f"E{x:02d}")
        invalid_idx = num.index[~valid]
        unknown_count = len(invalid_idx)
        if unknown_count > 0:
            out.loc[invalid_idx] = "UNKNOWN"
    return out, unknown_count


def load_1x_csvs() -> tuple[pd.DataFrame, int]:
    """Load and convert the 12 fw 1.x CSVs to the 2.x schema."""
    frames = []
    unknown_err_total = 0
    for unit in FW_1X_UNITS:
        df = pd.read_csv(RAW_DIR / "telemetry" / f"{unit}.csv")
        fault_code, unk_cnt = map_err_code(df["err"])
        unknown_err_total += unk_cnt

        conv = pd.DataFrame({
            "device_id": df["unit"].astype(str).str.replace(r"^(SV)(\d+)$", r"\1-\2", regex=True),
            "timestamp": pd.to_datetime(df["ts"], unit="s") + pd.Timedelta(hours=5, minutes=30),
            "grid_voltage_v": df["vac_in"],
            "grid_power_w": df["p_grid"],
            "pv_power_w": df["p_pv"],
            "load_power_w": df["p_out"],
            "battery_voltage_v": df["vbat"],
            "battery_current_a": -df["ibat"],
            "battery_soc_pct": df["soc"],
            "battery_soh_pct": df["soh"],
            "battery_temp_c": (df["tbat"] - 32.0) * 5.0 / 9.0,
            "cell_imbalance_mv": df["dv_cell"],
            "battery_status": df["state"].map(STATE_MAP).astype("string"),
            "fault_code": fault_code,
            "cycle_count": df["cyc"],
            "source_fw": "1.x",
        })
        frames.append(conv)
    return pd.concat(frames, ignore_index=True), unknown_err_total


def detect_stuck_sensors(df: pd.DataFrame) -> tuple[pd.Series, list[str]]:
    """Flag runs > 288 identical non-null readings while not idle-at-100%."""
    stuck_mask = pd.Series(False, index=df.index)
    details = []
    not_idle_100 = ~((df["battery_status"] == "idle") & (df["battery_soc_pct"] == 100))

    for col in ["battery_voltage_v", "battery_temp_c", "battery_soc_pct"]:
        # Group consecutive identical non-null values per device
        vals = df[col]
        new_run = (
            (df["device_id"] != df["device_id"].shift(1))
            | (vals != vals.shift(1))
            | vals.isna()
            | vals.shift(1).isna()
        )
        run_id = new_run.cumsum()
        # Only consider non-null values where unit is not idle-at-100%
        valid = vals.notna() & not_idle_100
        run_lengths = valid.groupby(run_id).transform("sum")
        col_stuck = valid & (run_lengths > 288)
        if col_stuck.any():
            stuck_mask |= col_stuck
            units = sorted(df.loc[col_stuck, "device_id"].unique().tolist())
            details.append(f"{col}: {int(col_stuck.sum())} rows across {units}")
    return stuck_mask, details


def main() -> None:
    CLEAN_DIR.mkdir(parents=True, exist_ok=True)

    # STEP 1 & 2: Load 1.x and 2.x, concatenate, sort
    df_1x, unknown_err_total = load_1x_csvs()
    df_2x = pd.read_parquet(RAW_DIR / "telemetry" / "all_devices.parquet")
    df_2x["source_fw"] = "2.x"
    df_2x["timestamp"] = pd.to_datetime(df_2x["timestamp"])

    df = pd.concat([df_2x, df_1x], ignore_index=True)
    df = df.sort_values(["device_id", "timestamp"]).reset_index(drop=True)

    log_rows = []
    if unknown_err_total > 0:
        log_rows.append({"rule": "1x_unknown_err_mapped", "rows_affected": unknown_err_total})

    # STEP 3a: Drop out-of-range timestamps
    ts_min = pd.Timestamp("2025-05-01 00:00:00")
    ts_max = pd.Timestamp("2026-04-30 23:55:00")
    bad_ts = (df["timestamp"] < ts_min) | (df["timestamp"] > ts_max)
    n_bad_ts = int(bad_ts.sum())
    df = df.loc[~bad_ts].reset_index(drop=True)
    log_rows.append({"rule": "drop_out_of_range_timestamps", "rows_affected": n_bad_ts})

    # STEP 3b: Drop exact duplicates on (device_id, timestamp)
    dups = df.duplicated(subset=["device_id", "timestamp"], keep="first")
    n_dups = int(dups.sum())
    df = df.loc[~dups].reset_index(drop=True)
    log_rows.append({"rule": "drop_duplicate_device_timestamp", "rows_affected": n_dups})

    # STEP 3c: SOC > 100 or < 0 -> NaN, flag_soc
    bad_soc = df["battery_soc_pct"].notna() & ((df["battery_soc_pct"] > 100) | (df["battery_soc_pct"] < 0))
    n_bad_soc = int(bad_soc.sum())
    df["flag_soc"] = bad_soc
    df.loc[bad_soc, "battery_soc_pct"] = np.nan
    log_rows.append({"rule": "flag_and_null_invalid_soc", "rows_affected": n_bad_soc})

    # STEP 3d: Temp == -40 or outside -10..80 -> NaN, flag_temp
    bad_temp = df["battery_temp_c"].notna() & (
        (df["battery_temp_c"] == -40) | (df["battery_temp_c"] < -10) | (df["battery_temp_c"] > 80)
    )
    n_bad_temp = int(bad_temp.sum())
    df["flag_temp"] = bad_temp
    df.loc[bad_temp, "battery_temp_c"] = np.nan
    log_rows.append({"rule": "flag_and_null_invalid_temp", "rows_affected": n_bad_temp})

    # STEP 3e: Stuck sensors (>288 identical non-null readings, not idle-at-100%)
    flag_stuck, stuck_details = detect_stuck_sensors(df)
    n_stuck = int(flag_stuck.sum())
    df["flag_stuck"] = flag_stuck
    log_rows.append({"rule": "flag_stuck_sensors", "rows_affected": n_stuck})

    # STEP 4: Reconcile with devices.csv
    devices = pd.read_csv(RAW_DIR / "devices.csv")
    agg = df.groupby("device_id", as_index=False).agg(
        has_pv_observed=("pv_power_w", lambda s: bool((s > 0).any())),
        pv_max_observed_w=("pv_power_w", "max"),
        load_max_observed_w=("load_power_w", "max"),
    )
    devices_clean = devices.merge(agg, on="device_id", how="left")
    devices_clean["load_vs_rated"] = devices_clean["load_max_observed_w"] / devices_clean["rated_w"]
    devices_clean["pv_vs_capacity"] = np.where(
        devices_clean["pv_capacity_wp"].fillna(0) > 0,
        devices_clean["pv_max_observed_w"] / devices_clean["pv_capacity_wp"],
        np.nan,
    )

    no_pv_listed = devices_clean["pv_capacity_wp"].fillna(0) == 0
    mismatch_pv_unlisted = no_pv_listed & devices_clean["has_pv_observed"].fillna(False)
    mismatch_pv_missing = (~no_pv_listed) & (~devices_clean["has_pv_observed"].fillna(False))
    mismatch_load = devices_clean["load_vs_rated"] > 1.2
    devices_clean["flag_mismatch"] = mismatch_pv_unlisted | mismatch_pv_missing | mismatch_load

    # STEP 5: Write outputs
    df.to_parquet(CLEAN_DIR / "telemetry_clean.parquet", index=False)
    devices_clean.to_csv(CLEAN_DIR / "devices_clean.csv", index=False)
    log_df = pd.DataFrame(log_rows)
    log_df.to_csv(CLEAN_DIR / "cleaning_log.csv", index=False)

    # Update ASSUMPTIONS.md
    mismatches = devices_clean.loc[
        devices_clean["flag_mismatch"],
        ["device_id", "system_type", "rated_w", "load_max_observed_w", "pv_capacity_wp", "pv_max_observed_w", "has_pv_observed"],
    ]
    assumptions_lines = [
        "# Assumptions & Data Cleaning Log\n",
        "## Data cleaning rules\n",
        f"- Unknown 1.x `err` codes mapped to `UNKNOWN`: {unknown_err_total}\n",
        f"- Dropped out-of-range timestamps (< 2025-05-01 or > 2026-04-30 23:55): {n_bad_ts}\n",
        f"- Dropped exact duplicates on `(device_id, timestamp)` (keep first): {n_dups}\n",
        f"- Invalid `battery_soc_pct` (< 0 or > 100) set to NaN (`flag_soc`): {n_bad_soc}\n",
        f"- Invalid `battery_temp_c` (== -40 or outside -10..80 C) set to NaN (`flag_temp`): {n_bad_temp}\n",
        f"- Stuck sensor runs (> 288 identical non-null readings, not idle-at-100%) flagged (`flag_stuck`): {n_stuck}\n",
    ]
    for detail in stuck_details:
        assumptions_lines.append(f"  - {detail}\n")
    assumptions_lines.append("\n## Device metadata mismatches (`flag_mismatch`)\n")
    if mismatches.empty:
        assumptions_lines.append("- None observed.\n")
    else:
        for _, row in mismatches.iterrows():
            assumptions_lines.append(
                f"- `{row['device_id']}` ({row['system_type']}): rated_w={row['rated_w']}, "
                f"load_max={row['load_max_observed_w']}, pv_cap={row['pv_capacity_wp']}, "
                f"pv_max={row['pv_max_observed_w']}, has_pv={row['has_pv_observed']}\n"
            )
    ASSUMPTIONS_PATH.write_text("".join(assumptions_lines), encoding="utf-8")

    # Print summary
    counts = df.groupby("device_id").size()
    print(f"Total rows: {len(df):,}")
    print(f"Units: {df['device_id'].nunique()}")
    print(f"Rows per unit: min={counts.min():,}, max={counts.max():,}")
    print("\nCleaning log:")
    print(log_df.to_string(index=False))


if __name__ == "__main__":
    main()
