"""Stage 3: Compute per-unit features for Parts 2 and 3."""

from pathlib import Path
import numpy as np
import pandas as pd

CLEAN_DIR = Path("data/clean")
ASSUMPTIONS_PATH = Path("ASSUMPTIONS.md")
SEC_PER_MONTH = 30.4375 * 86400.0


def linear_slope_per_month(ts: pd.Series, vals: pd.Series) -> float:
    """Compute OLS slope per 30.4375-day month."""
    valid = vals.notna()
    if valid.sum() < 2:
        return np.nan
    x = (ts[valid] - ts[valid].iloc[0]).dt.total_seconds().to_numpy() / SEC_PER_MONTH
    if x[-1] == 0:
        return np.nan
    y = vals[valid].to_numpy(dtype=float)
    return float(np.polyfit(x, y, 1)[0])


def count_overload_events(is_over: pd.Series) -> int:
    """Count runs of >= 3 consecutive True values."""
    arr = is_over.fillna(False).to_numpy(dtype=bool)
    if not arr.any():
        return 0
    padded = np.concatenate(([False], arr, [False]))
    diffs = np.diff(padded.astype(np.int8))
    starts = np.where(diffs == 1)[0]
    ends = np.where(diffs == -1)[0] - 1
    return int(((ends - starts + 1) >= 3).sum())


def main() -> None:
    df = pd.read_parquet(CLEAN_DIR / "telemetry_clean.parquet")
    devices = pd.read_csv(CLEAN_DIR / "devices_clean.csv")
    outages = pd.read_csv(CLEAN_DIR / "outage_events.csv")
    gaps = pd.read_csv(CLEAN_DIR / "gap_events.csv")

    # Exclude flag_stuck from ALL SOC-based features
    df["soc_valid"] = np.where(df["flag_stuck"], np.nan, df["battery_soc_pct"])
    df["date"] = df["timestamp"].dt.date
    df["hour"] = df["timestamp"].dt.hour
    df["hour_frac"] = df["timestamp"].dt.hour + df["timestamp"].dt.minute / 60.0

    # Pre-aggregate outages & gaps per unit
    outages["ran_out"] = outages["fault_codes"].fillna("").str.contains("E03") | (outages["soc_end"] < 5)
    out_agg = outages.groupby("device_id").agg(
        out_count=("duration_min", "size"),
        out_hours=("duration_min", lambda s: s.sum() / 60.0),
        out_median_min=("duration_min", "median"),
        out_ran_out=("ran_out", "sum"),
    )
    gap_off = gaps[gaps["gap_class"] == "device_offline"].groupby("device_id").size().rename("device_offline_gaps")

    # Precompute fleet p90 temperature per system_type
    sys_map = devices.set_index("device_id")["system_type"].to_dict()
    df["system_type"] = df["device_id"].map(sys_map)
    p90_temp_by_type = df.groupby("system_type")["battery_temp_c"].quantile(0.90).to_dict()

    neg_cycle_units = []
    rows = []

    for dev in devices.itertuples(index=False):
        u = dev.device_id
        g = df[df["device_id"] == u]
        span_days = (g["timestamp"].max() - g["timestamp"].min()).total_seconds() / 86400.0
        months_obs = max(span_days / 30.4375, 1e-6)
        years_obs = max(span_days / 365.25, 1e-6)

        row = {
            "device_id": u,
            "system_type": dev.system_type,
            "battery_chemistry": dev.battery_chemistry,
            "area": dev.area,
            "area_type": dev.area_type,
            "rated_w": dev.rated_w,
            "pv_capacity_wp": dev.pv_capacity_wp,
        }

        # --- Battery stress ---
        soc = g["soc_valid"]
        if soc.notna().any():
            daily_min_soc = g.groupby("date")["soc_valid"].min().dropna()
            row["mean_daily_dod"] = float((100.0 - daily_min_soc).mean())
            row["share_days_min_soc_lt20"] = float((daily_min_soc < 20.0).mean())
            row["share_time_soc_lt20"] = float((soc.dropna() < 20.0).mean())
        else:
            row["mean_daily_dod"] = np.nan
            row["share_days_min_soc_lt20"] = np.nan
            row["share_time_soc_lt20"] = np.nan

        cyc = g["cycle_count"].dropna()
        if len(cyc) >= 2:
            cdiff = cyc.diff().dropna()
            if (cdiff < 0).any():
                neg_cycle_units.append((u, int((cdiff < 0).sum())))
            row["cycles_per_month"] = float(cdiff.clip(lower=0).sum() / months_obs)
        else:
            row["cycles_per_month"] = np.nan

        temp = g["battery_temp_c"].dropna()
        if len(temp) > 0:
            row["temp_mean_c"] = float(temp.mean())
            row["temp_p95_c"] = float(np.percentile(temp, 95))
            row["temp_max_c"] = float(temp.max())
            hot = g["battery_temp_c"] > p90_temp_by_type.get(dev.system_type, np.nan)
            n_hot = int(hot.sum())
            row["hours_above_fleet_p90_temp"] = float(n_hot * 5.0 / 60.0)
            row["share_hot_hours_12_18"] = (
                float(((g.loc[hot, "hour"] >= 12) & (g.loc[hot, "hour"] < 18)).mean())
                if n_hot > 0 else np.nan
            )
        else:
            row["temp_mean_c"] = np.nan
            row["temp_p95_c"] = np.nan
            row["temp_max_c"] = np.nan
            row["hours_above_fleet_p90_temp"] = np.nan
            row["share_hot_hours_12_18"] = np.nan

        # --- Health (LFP only) ---
        soh = g["battery_soh_pct"].dropna()
        if str(dev.battery_chemistry).lower() == "lfp" and len(soh) > 0:
            row["soh_start"] = float(soh.iloc[0])
            row["soh_end"] = float(soh.iloc[-1])
            row["soh_slope_per_month"] = linear_slope_per_month(g["timestamp"], g["battery_soh_pct"])
        else:
            row["soh_start"] = np.nan
            row["soh_end"] = np.nan
            row["soh_slope_per_month"] = np.nan

        dv = g["cell_imbalance_mv"].dropna()
        if str(dev.battery_chemistry).lower() == "lfp" and len(dv) > 0:
            row["cell_imbalance_mean_mv"] = float(dv.mean())
            row["cell_imbalance_p95_mv"] = float(np.percentile(dv, 95))
            row["cell_imbalance_slope_per_month"] = linear_slope_per_month(g["timestamp"], g["cell_imbalance_mv"])
        else:
            row["cell_imbalance_mean_mv"] = np.nan
            row["cell_imbalance_p95_mv"] = np.nan
            row["cell_imbalance_slope_per_month"] = np.nan

        # --- Faults ---
        fc = g["fault_code"].value_counts()
        for code in ["E01", "E02", "E03", "E04", "E05", "E06", "UNKNOWN"]:
            row[f"fault_{code}"] = int(fc.get(code, 0))

        # --- Load ---
        load = g["load_power_w"].dropna()
        if len(load) > 0:
            row["load_median_w"] = float(load.median())
            row["load_p95_w"] = float(np.percentile(load, 95))
            row["share_above_rated"] = float((load > dev.rated_w).mean())
            row["share_above_115_rated"] = float((load > 1.15 * dev.rated_w).mean())
            row["overload_events"] = count_overload_events(g["load_power_w"] > dev.rated_w)
        else:
            row["load_median_w"] = np.nan
            row["load_p95_w"] = np.nan
            row["share_above_rated"] = np.nan
            row["share_above_115_rated"] = np.nan
            row["overload_events"] = np.nan

        # --- Outages ---
        if g["grid_voltage_v"].notna().any():
            if u in out_agg.index:
                oa = out_agg.loc[u]
                row["outage_events_per_year"] = float(oa["out_count"] / years_obs)
                row["outage_hours_per_year"] = float(oa["out_hours"] / years_obs)
                row["outage_median_min"] = float(oa["out_median_min"])
                row["outage_ran_out_count"] = int(oa["out_ran_out"])
            else:
                row["outage_events_per_year"] = 0.0
                row["outage_hours_per_year"] = 0.0
                row["outage_median_min"] = 0.0
                row["outage_ran_out_count"] = 0
        else:
            row["outage_events_per_year"] = np.nan
            row["outage_hours_per_year"] = np.nan
            row["outage_median_min"] = np.nan
            row["outage_ran_out_count"] = np.nan

        row["device_offline_gaps"] = int(gap_off.get(u, 0))

        # --- Solar (solar_hybrid and grid_tie_solar) ---
        if dev.system_type in ("solar_hybrid", "grid_tie_solar") and pd.notna(dev.pv_capacity_wp) and dev.pv_capacity_wp > 0:
            pv = g["pv_power_w"].fillna(0.0)
            pv_kwh_total = float(pv.sum() * 5.0 / 60.0 / 1000.0)
            kwp = dev.pv_capacity_wp / 1000.0
            row["pv_kwh_per_kwp_per_month"] = float(pv_kwh_total / kwp / months_obs)
            pv_10_15 = float(pv[(g["hour"] >= 10) & (g["hour"] < 15)].sum() * 5.0 / 60.0 / 1000.0)
            row["pv_share_10_15"] = float(pv_10_15 / pv_kwh_total) if pv_kwh_total > 0 else np.nan

            if dev.system_type == "solar_hybrid" and soc.notna().any():
                daily_pv_peak = g.groupby("date")["pv_power_w"].max()
                sunny_dates = set(daily_pv_peak[daily_pv_peak > 0.5 * dev.pv_capacity_wp].index)
                full_rows = g[g["soc_valid"] >= 99.0]
                first_full = full_rows.groupby("date")["hour_frac"].min()
                sunny_full = first_full[first_full.index.isin(sunny_dates)]
                row["sunny_first_soc99_hour"] = float(sunny_full.median()) if len(sunny_full) > 0 else np.nan

                # Curtailment proxy: full before 12:00 while pv_power_w > 50% of that day's peak
                curt_mask = (
                    (g["soc_valid"] >= 99.0)
                    & (g["hour"] < 12)
                    & (g["pv_power_w"] > 0.5 * g["date"].map(daily_pv_peak))
                )
                curt_days = g.loc[curt_mask, "date"].nunique()
                total_days = g["date"].nunique()
                row["curtailment_proxy_share_days"] = float(curt_days / total_days) if total_days > 0 else np.nan
            else:
                row["sunny_first_soc99_hour"] = np.nan
                row["curtailment_proxy_share_days"] = np.nan

            gp = g["grid_power_w"].dropna()
            row["grid_import_kwh_per_month"] = float(gp.clip(lower=0).sum() * 5.0 / 60.0 / 1000.0 / months_obs) if len(gp) > 0 else np.nan
            row["grid_export_kwh"] = float((-gp).clip(lower=0).sum() * 5.0 / 60.0 / 1000.0) if len(gp) > 0 else np.nan
        else:
            row["pv_kwh_per_kwp_per_month"] = np.nan
            row["pv_share_10_15"] = np.nan
            row["sunny_first_soc99_hour"] = np.nan
            row["curtailment_proxy_share_days"] = np.nan
            row["grid_import_kwh_per_month"] = np.nan
            row["grid_export_kwh"] = np.nan

        rows.append(row)

    feat_df = pd.DataFrame(rows)
    feat_df.to_csv(CLEAN_DIR / "unit_features.csv", index=False)

    # Log to ASSUMPTIONS.md under Part 2 assumptions
    text = ASSUMPTIONS_PATH.read_text(encoding="utf-8") if ASSUMPTIONS_PATH.exists() else ""
    part2_block = (
        "\n## Part 2 assumptions\n"
        "- Energy approximated from 5-min power snapshots: `Energy (kWh) = sum(W) * 5/60 / 1000`.\n"
        "- `flag_stuck == True` rows excluded from all SOC-based features.\n"
        "- `cycles_per_month` sums positive `diff(cycle_count)` only (negative jumps ignored).\n"
        "- `hours_above_fleet_p90_temp` counts readings with `battery_temp_c` above the within-`system_type` fleet p90 temperature * 5/60 (replaced `hours_above_40c`); `share_hot_hours_12_18` is share of those hot hours in 12:00-17:55.\n"
        "- `soh_slope_per_month` and `cell_imbalance_slope_per_month` use OLS slope per 30.4375-day month (LFP only).\n"
        "- `overload_events` = runs of >= 3 consecutive readings with `load_power_w > rated_w`.\n"
        "- `sunny_first_soc99_hour` = median hour_frac of first `SOC >= 99` on sunny days (`daily_pv_peak > 0.5 * pv_capacity_wp`).\n"
        "- `curtailment_proxy_share_days` = share of days where `SOC >= 99` before 12:00 while `pv_power_w > 0.5 * daily_pv_peak`.\n"
    )
    if "## Part 2 assumptions" in text:
        text = text.split("## Part 2 assumptions")[0].rstrip("\n") + "\n" + part2_block
    else:
        text = text.rstrip("\n") + "\n" + part2_block
    ASSUMPTIONS_PATH.write_text(text, encoding="utf-8")

    print(f"Saved {len(feat_df)} units x {feat_df.shape[1]} columns to data/clean/unit_features.csv")
    print(f"Units with negative cycle_count jumps: {neg_cycle_units}")

    # Missing features summary (beyond expected device-type blanks)
    print("\nMissing feature counts (non-expected or partial):")
    na_counts = feat_df.isna().sum()
    print(na_counts[na_counts > 0].head(10).to_string())


if __name__ == "__main__":
    main()
