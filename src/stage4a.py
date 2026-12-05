"""Stage 4A: Stuck-SOC vs swaps, SOH loss drivers, ran-out comparison, Rohan's complaints."""

from pathlib import Path
import numpy as np
import pandas as pd

CLEAN_DIR = Path("data/clean")
ASSUMPTIONS_PATH = Path("ASSUMPTIONS.md")
SEC_PER_MONTH = 30.4375 * 86400.0


def part1_stuck_vs_swaps(df: pd.DataFrame, uf: pd.DataFrame) -> pd.DataFrame:
    print("=== 1. STUCK-SOC VS SWAPS ===")
    stuck_rows = df[df["flag_stuck"]].sort_values(["device_id", "timestamp"])
    # Add stuck_soc_hours to unit_features.csv
    stuck_hrs = (stuck_rows.groupby("device_id").size() * 5.0 / 60.0).round(2).to_dict()
    uf["stuck_soc_hours"] = uf["device_id"].map(lambda u: stuck_hrs.get(u, 0.0))
    uf.to_csv(CLEAN_DIR / "unit_features.csv", index=False)

    # Gap in days between end of each flag_stuck run and swap_date for SV-0004, SV-0035, SV-0054
    swap_map = uf.set_index("device_id")["swap_date"].to_dict()
    gap_rows = []
    for u in ["SV-0004", "SV-0035", "SV-0054"]:
        sub = stuck_rows[stuck_rows["device_id"] == u]
        if sub.empty:
            continue
        dt = sub["timestamp"].diff()
        run_id = (dt > pd.Timedelta(minutes=10)).cumsum()
        runs = sub.groupby(run_id).agg(start=("timestamp", "min"), end=("timestamp", "max"))
        sw_dt = pd.Timestamp(swap_map[u])
        for r in runs.itertuples(index=False):
            gap_rows.append({
                "device_id": u,
                "run_end": r.end,
                "swap_date": sw_dt.date(),
                "gap_days": round((sw_dt - r.end).total_seconds() / 86400.0, 2),
            })
    print(pd.DataFrame(gap_rows).to_string(index=False))
    return uf


def part2_soh_drivers(df: pd.DataFrame, uf: pd.DataFrame) -> None:
    print("\n=== 2. DRIVERS OF SOH LOSS (25 LFP units; post-swap for 4 swapped) ===")
    lfp = uf[uf["soh_start"].notna()].copy()
    swap_map = lfp.set_index("device_id")["swap_date"].to_dict()

    # Recompute post-swap soh_slope, cell_imbalance_slope, mean_daily_dod, share_time_soc_lt20, temp_p95_c
    for idx, row in lfp.iterrows():
        u = row["device_id"]
        sw = swap_map.get(u)
        if pd.notna(sw) and str(sw) != "":
            g = df[(df["device_id"] == u) & (df["timestamp"] >= pd.Timestamp(sw))].copy()
            for col_name, src_col in [("soh_slope_per_month", "battery_soh_pct"), ("cell_imbalance_slope_per_month", "cell_imbalance_mv")]:
                v = g[src_col].dropna()
                if len(v) >= 2:
                    x = (g.loc[v.index, "timestamp"] - g.loc[v.index, "timestamp"].iloc[0]).dt.total_seconds().to_numpy() / SEC_PER_MONTH
                    lfp.loc[idx, col_name] = float(np.polyfit(x, v.to_numpy(float), 1)[0]) if x[-1] > 0 else np.nan
            soc = pd.Series(np.where(g["flag_stuck"], np.nan, g["battery_soc_pct"]), index=g.index)
            dmin = soc.groupby(g["timestamp"].dt.date).min().dropna()
            lfp.loc[idx, "mean_daily_dod"] = float((100.0 - dmin).mean()) if len(dmin) else np.nan
            lfp.loc[idx, "share_time_soc_lt20"] = float((soc.dropna() < 20.0).mean()) if soc.notna().any() else np.nan
            lfp.loc[idx, "temp_p95_c"] = float(np.percentile(g["battery_temp_c"].dropna(), 95))

    feats = ["mean_daily_dod", "share_time_soc_lt20", "cycles_per_month", "temp_p95_c", "outage_hours_per_year", "overload_events", "fault_E04"]
    corr_rows = []
    for f in feats:
        sub1 = lfp[["soh_slope_per_month", f]].dropna()
        sub2 = lfp[["cell_imbalance_slope_per_month", f]].dropna()
        corr_rows.append({
            "feature": f,
            "n": len(sub1),
            "rho_soh_slope": round(sub1["soh_slope_per_month"].corr(sub1[f], method="spearman"), 3),
            "rho_dv_slope": round(sub2["cell_imbalance_slope_per_month"].corr(sub2[f], method="spearman"), 3),
        })
    print(pd.DataFrame(corr_rows).to_string(index=False))

    lfp_sorted = lfp.sort_values("soh_slope_per_month")
    worst8 = lfp_sorted.head(8)[["soh_slope_per_month"] + feats].mean().round(3)
    best8 = lfp_sorted.tail(8)[["soh_slope_per_month"] + feats].mean().round(3)
    comp = pd.DataFrame({"worst_8_mean": worst8, "best_8_mean": best8})
    print("\nWorst 8 vs Best 8 means:")
    print(comp.to_string())


def part3_ran_out(outages: pd.DataFrame, dev: pd.DataFrame) -> None:
    print("\n=== 3. RAN-OUT (excluding grid_tie_solar) ===")
    m = outages.merge(dev[["device_id", "system_type"]], on="device_id", how="left")
    m = m[m["system_type"] != "grid_tie_solar"].copy()
    print("Runout rate by reason (among all non-grid-tie outages):")
    reasons = m["runout_reason"].fillna("").replace("", "none")
    print(reasons.value_counts().head(10).to_string())

    m["dur_bucket"] = pd.cut(m["duration_min"], bins=[0, 15, 45, 1e9], labels=["<15m", "15-45m", ">45m"], right=False)
    comp = m.groupby(["area", "dur_bucket", "system_type"], observed=True)["runout_flag"].agg(
        events="size", runouts="sum", rate="mean"
    ).reset_index()
    piv = comp.pivot(index=["area", "dur_bucket"], columns="system_type", values="rate").dropna()
    piv["diff_ups_minus_hyb"] = (piv["home_ups"] - piv["solar_hybrid"]).round(3)
    print("\nHybrid vs home_ups runout rate (areas with both, top 15):")
    print(piv.round(3).head(15).to_string())


def part4_rohan(uf: pd.DataFrame, dev: pd.DataFrame) -> None:
    print("\n=== 4. ROHAN'S COMPLAINTS (Top 5 each) ===")
    m = uf.merge(dev[["device_id", "output_priority"]], on="device_id", how="left")

    # (a) beeping = overload_events + fault_E01
    m["a_beeping"] = m["overload_events"].fillna(0) + m["fault_E01"].fillna(0)
    print("(a) Beeping (overload_events + E01):")
    print(m.nlargest(5, "a_beeping")[["device_id", "system_type", "overload_events", "fault_E01", "a_beeping"]].to_string(index=False))

    # (b) backup finished = outage_ran_out_count (note: from stage 2b/3b)
    print("\n(b) Backup finished (ran-out events):")
    print(m.nlargest(5, "outage_ran_out_count")[["device_id", "system_type", "area", "outage_ran_out_count"]].to_string(index=False))

    # (c) panels but no bill change: solar units with highest grid_import_kwh_per_month
    sol = m[m["system_type"].isin(["solar_hybrid", "grid_tie_solar"])].copy()
    print("\n(c) Panels but high grid import (with output_priority):")
    print(sol.nlargest(5, "grid_import_kwh_per_month")[["device_id", "system_type", "output_priority", "pv_kwh_per_kwp_per_month", "grid_import_kwh_per_month"]].to_string(index=False))

    # (d) battery full before noon while PV is still high
    print("\n(d) Battery full before noon while PV high (curtailment_proxy_share_days):")
    print(sol.nlargest(5, "curtailment_proxy_share_days")[["device_id", "area", "curtailment_proxy_share_days", "sunny_first_soc99_hour"]].to_string(index=False))

    # (e) 'should I add more': hybrids with low DoD (always high SOC) & few outages, or UPS with p95 load near rated
    hyb_e = m[(m["system_type"] == "solar_hybrid") & (m["mean_daily_dod"] < 20)].nsmallest(3, "outage_hours_per_year")
    ups_e = m[m["system_type"] == "home_ups"].copy()
    ups_e["load_p95_ratio"] = ups_e["load_p95_w"] / ups_e["rated_w"]
    ups_e = ups_e.nlargest(3, "load_p95_ratio")
    print("\n(e) 'Should I add more' (top 3 oversized hybrids + top 3 near-rated UPS):")
    print(hyb_e[["device_id", "system_type", "mean_daily_dod", "outage_hours_per_year"]].to_string(index=False))
    print(ups_e[["device_id", "system_type", "load_p95_w", "rated_w", "load_p95_ratio"]].to_string(index=False))


def main() -> None:
    df = pd.read_parquet(CLEAN_DIR / "telemetry_clean.parquet")
    dev = pd.read_csv(CLEAN_DIR / "devices_clean.csv")
    uf = pd.read_csv(CLEAN_DIR / "unit_features.csv")
    outages = pd.read_csv(CLEAN_DIR / "outage_events.csv")

    uf = part1_stuck_vs_swaps(df, uf)
    part2_soh_drivers(df, uf)
    part3_ran_out(outages, dev)
    part4_rohan(uf, dev)

    text = ASSUMPTIONS_PATH.read_text(encoding="utf-8") if ASSUMPTIONS_PATH.exists() else ""
    block = (
        "\n## Stage 4A assumptions\n"
        "- `stuck_soc_hours` added to `unit_features.csv`; flagged rows remain excluded from all SOC-based features.\n"
        "- SOH loss driver correlations (n=25 LFP units) use post-swap telemetry for the 4 swapped units (SV-0004, SV-0035, SV-0037, SV-0054).\n"
    )
    if "## Stage 4A assumptions" in text:
        text = text.split("## Stage 4A assumptions")[0].rstrip("\n") + "\n" + block
    else:
        text = text.rstrip("\n") + "\n" + block
    ASSUMPTIONS_PATH.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
