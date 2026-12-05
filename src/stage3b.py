"""Stage 3B: Battery swaps, ran-out redefinition, and Stage 2C area/gap/sag tables."""

from pathlib import Path
import numpy as np
import pandas as pd

CLEAN_DIR = Path("data/clean")
ASSUMPTIONS_PATH = Path("ASSUMPTIONS.md")
SWAP_UNITS = ["SV-0004", "SV-0035", "SV-0037", "SV-0054"]
SEC_PER_MONTH = 30.4375 * 86400.0


def analyze_swaps(df: pd.DataFrame, uf: pd.DataFrame, dev: pd.DataFrame) -> None:
    print("=== 1. BATTERY SWAPS ===")
    swap_dates = {}
    pre_post_rows = []
    for u in SWAP_UNITS:
        g = df[df["device_id"] == u].sort_values("timestamp")
        cyc_drop = g[g["cycle_count"].diff() < 0]
        soh_jump = g[g["battery_soh_pct"].diff() > 1.0]
        t_cyc = cyc_drop["timestamp"].iloc[0] if len(cyc_drop) else pd.NaT
        t_soh = soh_jump["timestamp"].iloc[0] if len(soh_jump) else pd.NaT
        swap_dates[u] = t_cyc
        print(f"{u}: cycle_drop={t_cyc} | soh_jump={t_soh} | coincide={t_cyc == t_soh}")

        for phase, sub in [("pre", g[g["timestamp"] < t_cyc]), ("post", g[g["timestamp"] >= t_cyc])]:
            soh_s = sub["battery_soh_pct"].dropna()
            x = (sub.loc[soh_s.index, "timestamp"] - sub.loc[soh_s.index, "timestamp"].iloc[0]).dt.total_seconds().to_numpy() / SEC_PER_MONTH
            slope = float(np.polyfit(x, soh_s.to_numpy(float), 1)[0]) if len(x) >= 2 and x[-1] > 0 else np.nan
            soc = np.where(sub["flag_stuck"], np.nan, sub["battery_soc_pct"])
            sub_soc = pd.Series(soc, index=sub.index)
            daily_min = sub_soc.groupby(sub["timestamp"].dt.date).min().dropna()
            dod = float((100.0 - daily_min).mean()) if len(daily_min) else np.nan
            t_p95 = float(np.percentile(sub["battery_temp_c"].dropna(), 95)) if sub["battery_temp_c"].notna().any() else np.nan
            pre_post_rows.append({
                "device_id": u, "phase": phase, "n_rows": len(sub),
                "soh_slope_mo": round(slope, 3), "mean_dod": round(dod, 2), "temp_p95": round(t_p95, 2),
            })

    print("\nPre vs Post swap summary:")
    print(pd.DataFrame(pre_post_rows).to_string(index=False))

    # Update unit_features.csv
    uf["swap_date"] = uf["device_id"].map(lambda x: str(swap_dates[x].date()) if x in swap_dates and pd.notna(swap_dates[x]) else "")
    b_inst = dev.set_index("device_id")["battery_install_date"].to_dict()
    end_dt = pd.Timestamp("2026-04-30")
    ages = []
    for u in uf["device_id"]:
        start_dt = swap_dates[u] if u in swap_dates and pd.notna(swap_dates[u]) else pd.to_datetime(b_inst.get(u))
        ages.append(round((end_dt - start_dt).total_seconds() / SEC_PER_MONTH, 2) if pd.notna(start_dt) else np.nan)
    uf["battery_age_months_at_end_real"] = ages
    uf.to_csv(CLEAN_DIR / "unit_features.csv", index=False)

    # 12 weeks before swap vs hybrid fleet median
    hyb_ids = set(dev[dev["system_type"] == "solar_hybrid"]["device_id"])
    hyb = df[df["device_id"].isin(hyb_ids)].copy()
    hyb["week"] = hyb["timestamp"].dt.to_period("W").apply(lambda r: r.start_time)
    hyb["is_e03"] = (hyb["fault_code"] == "E03").astype(int)
    hyb["is_e04"] = (hyb["fault_code"] == "E04").astype(int)
    wk_unit = hyb.groupby(["device_id", "week"], as_index=False).agg(
        temp=("battery_temp_c", "mean"),
        dv=("cell_imbalance_mv", "mean"),
        e03=("is_e03", "sum"),
        e04=("is_e04", "sum"),
        soh=("battery_soh_pct", "mean"),
    )
    fleet_med = wk_unit.groupby("week", as_index=False).median(numeric_only=True)

    comp_rows = []
    for u in SWAP_UNITS:
        sw = swap_dates[u]
        w_start = sw - pd.Timedelta(weeks=12)
        u_wk = wk_unit[(wk_unit["device_id"] == u) & (wk_unit["week"] >= w_start) & (wk_unit["week"] < sw)]
        m = u_wk.merge(fleet_med, on="week", suffixes=("_unit", "_fleet"))
        comp_rows.append({
            "device_id": u,
            "temp_diff": round((m["temp_unit"] - m["temp_fleet"]).mean(), 2),
            "dv_diff_mv": round((m["dv_unit"] - m["dv_fleet"]).mean(), 2),
            "e03_12wk": int(m["e03_unit"].sum()),
            "e04_12wk": int(m["e04_unit"].sum()),
            "soh_mean": round(m["soh_unit"].mean(), 2),
            "soh_fleet": round(m["soh_fleet"].mean(), 2),
        })
    print("\n12-week pre-swap vs hybrid fleet median:")
    print(pd.DataFrame(comp_rows).to_string(index=False))


def redefine_ran_out(df: pd.DataFrame, outages: pd.DataFrame, gaps: pd.DataFrame, dev: pd.DataFrame) -> pd.DataFrame:
    print("\n=== 2. RAN-OUT REDEFINITION ===")
    outages["start_dt"] = pd.to_datetime(outages["start"])
    outages["end_dt"] = pd.to_datetime(outages["end"])
    gaps["start_dt"] = pd.to_datetime(gaps["start"])

    # Pre-index load==0 while grid_voltage_v < 100
    lz = df[(df["grid_voltage_v"] < 100) & (df["load_power_w"] == 0)][["device_id", "timestamp"]]
    lz_by_u = {u: g["timestamp"].to_numpy() for u, g in lz.groupby("device_id")}
    gaps_by_u = {u: g["start_dt"].to_numpy() for u, g in gaps.groupby("device_id")}

    flags, reasons = [], []
    for row in outages.itertuples(index=False):
        r = []
        if "E03" in str(row.fault_codes):
            r.append("E03")
        u_lz = lz_by_u.get(row.device_id)
        if u_lz is not None:
            cnt = ((u_lz >= np.datetime64(row.start_dt)) & (u_lz <= np.datetime64(row.end_dt))).sum()
            if cnt >= 2:
                r.append("load_zero")
        u_gp = gaps_by_u.get(row.device_id)
        if u_gp is not None:
            end_plus = np.datetime64(row.end_dt + pd.Timedelta(minutes=5))
            if ((u_gp >= np.datetime64(row.start_dt)) & (u_gp <= end_plus)).any():
                r.append("gap_during_outage")
        flags.append(len(r) > 0)
        reasons.append(",".join(r))

    outages["runout_flag"] = flags
    outages["runout_reason"] = reasons
    outages.drop(columns=["start_dt", "end_dt"]).to_csv(CLEAN_DIR / "outage_events.csv", index=False)

    m = outages.merge(dev[["device_id", "system_type", "battery_chemistry"]], on="device_id", how="left")
    print("By system_type:")
    print(m.groupby("system_type")["runout_flag"].agg(["size", "sum"]).to_string())
    print("\nBy battery_chemistry:")
    print(m.groupby("battery_chemistry")["runout_flag"].agg(["size", "sum"]).to_string())
    print("\nBy area (top 12):")
    print(m.groupby("area")["runout_flag"].agg(["size", "sum"]).sort_values("sum", ascending=False).head(12).to_string())

    # Lowest SOC reached during outages per home_ups unit
    hu = m[m["system_type"] == "home_ups"].groupby("device_id")["soc_end"].min().sort_values().head(15)
    print("\nLowest SOC during outages (home_ups, top 15):")
    print(hu.to_string())
    return m


def stage2c_tables(df: pd.DataFrame, outages: pd.DataFrame, gaps: pd.DataFrame, dev: pd.DataFrame) -> None:
    print("\n=== 3. STAGE 2C REMAINING TABLES ===")
    unit_area = dev.groupby("area")["device_id"].nunique().rename("units")
    unit_hrs = outages.groupby(["area", "device_id"])["duration_min"].sum().div(60.0).reset_index()
    med_u_hrs = unit_hrs.groupby("area")["duration_min"].median().rename("median_unit_hours")
    a = outages.groupby("area").agg(
        events=("duration_min", "size"),
        total_hours=("duration_min", lambda s: s.sum() / 60.0),
        p90_min=("duration_min", lambda s: np.percentile(s, 90)),
    ).join(unit_area).join(med_u_hrs)
    a["events_per_unit"] = (a["events"] / a["units"]).round(1)
    a["hours_per_unit"] = (a["total_hours"] / a["units"]).round(2)
    a["median_unit_hours"] = a["median_unit_hours"].round(2)
    a["p90_min"] = a["p90_min"].round(1)
    print(a[["units", "events_per_unit", "hours_per_unit", "median_unit_hours", "p90_min"]].sort_values("hours_per_unit", ascending=False).to_string())

    print("\nTop 8 units by device_offline gaps:")
    off = gaps[gaps["gap_class"] == "device_offline"].groupby("device_id").agg(
        gap_count=("duration_min", "size"),
        gap_hours=("duration_min", lambda s: round(s.sum() / 60.0, 2)),
    ).sort_values("gap_hours", ascending=False).head(8)
    print(off.to_string())

    print("\nVoltage sags (100-200V) and E05 count per area:")
    df_a = df.merge(dev[["device_id", "area"]], on="device_id", how="left")
    df_a["is_sag"] = (df_a["grid_voltage_v"] >= 100) & (df_a["grid_voltage_v"] < 200)
    df_a["is_e05"] = df_a["fault_code"] == "E05"
    sag_e05 = df_a.groupby("area").agg(sags_100_200v=("is_sag", "sum"), e05_count=("is_e05", "sum")).sort_values("sags_100_200v", ascending=False)
    print(sag_e05.to_string())


def main() -> None:
    df = pd.read_parquet(CLEAN_DIR / "telemetry_clean.parquet")
    dev = pd.read_csv(CLEAN_DIR / "devices_clean.csv")
    uf = pd.read_csv(CLEAN_DIR / "unit_features.csv")
    outages = pd.read_csv(CLEAN_DIR / "outage_events.csv")
    gaps = pd.read_csv(CLEAN_DIR / "gap_events.csv")

    analyze_swaps(df, uf, dev)
    redefine_ran_out(df, outages, gaps, dev)
    stage2c_tables(df, outages, gaps, dev)

    text = ASSUMPTIONS_PATH.read_text(encoding="utf-8") if ASSUMPTIONS_PATH.exists() else ""
    block = (
        "\n## Stage 3B assumptions\n"
        "- Battery swap detected at `cycle_count.diff() < 0` (coincides with SOH jump > 1%) for SV-0004, SV-0035, SV-0037, SV-0054; `battery_age_months_at_end_real` measured from swap date (or `battery_install_date`) to 2026-04-30.\n"
        "- Outage `runout_flag` is True if ANY of: `E03` in `fault_codes`, `load_power_w == 0` while `grid_voltage_v < 100` for >=2 readings, or a telemetry gap starts inside `[start, end + 5min]`.\n"
    )
    if "## Stage 3B assumptions" in text:
        text = text.split("## Stage 3B assumptions")[0].rstrip("\n") + "\n" + block
    else:
        text = text.rstrip("\n") + "\n" + block
    ASSUMPTIONS_PATH.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
