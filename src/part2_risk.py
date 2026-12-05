"""Stage 4B: Part 1 checks & Part 2 Call List (v1) with rules + Isolation Forest."""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

CLEAN_DIR = Path("data/clean")
RAW_DIR = Path("data/raw")
OUT_DIR = Path("outputs/tables")
ASSUMPTIONS_PATH = Path("ASSUMPTIONS.md")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(CLEAN_DIR / "telemetry_clean.parquet")
    dev = pd.read_csv(CLEAN_DIR / "devices_clean.csv")
    uf = pd.read_csv(CLEAN_DIR / "unit_features.csv")
    outages = pd.read_csv(CLEAN_DIR / "outage_events.csv")
    cat = pd.read_csv(RAW_DIR / "catalogue.csv")

    # Merge needed device metadata
    uf = uf.merge(
        dev[["device_id", "sku", "system_voltage_v", "battery_capacity_ah", "output_priority", "charger_priority", "load_vs_rated"]],
        on="device_id",
        how="left",
    )

    # --- PART 1a: Battery size & LFP daily discharge ---
    mult = np.where(uf["battery_chemistry"] == "lfp", 1.01, np.where(uf["battery_chemistry"] == "lead_acid", 0.80, np.nan))
    uf["usable_kwh"] = uf["battery_capacity_ah"] * uf["system_voltage_v"] * mult / 1000.0

    # Daily discharge kWh & load kWh per unit
    df["date"] = df["timestamp"].dt.date
    df["hour"] = df["timestamp"].dt.hour
    # Discharge power W: battery_voltage_v * battery_current_a where battery_current_a > 0
    df["dsg_w"] = np.where(df["battery_current_a"] > 0, df["battery_voltage_v"] * df["battery_current_a"], 0.0)
    daily_dsg = df.groupby(["device_id", "date"])["dsg_w"].sum().mul(5.0 / 60.0 / 1000.0).reset_index()
    med_daily_dsg = daily_dsg.groupby("device_id")["dsg_w"].median().rename("median_daily_dsg_kwh")

    load_kwh = df.groupby("device_id")["load_power_w"].sum().mul(5.0 / 60.0 / 1000.0).rename("load_kwh_total")
    load_p99 = df.groupby("device_id")["load_power_w"].quantile(0.99).rename("load_p99_w")
    grid_imp_kwh = df.groupby("device_id")["grid_power_w"].apply(lambda s: s.clip(lower=0).sum() * 5.0 / 60.0 / 1000.0).rename("grid_import_kwh_total")

    # Share of days full before noon (SOC >= 99 before 12:00)
    df["soc_valid"] = np.where(df["flag_stuck"], np.nan, df["battery_soc_pct"])
    full_noon = df[(df["soc_valid"] >= 99.0) & (df["hour"] < 12)].groupby("device_id")["date"].nunique().rename("days_full_noon")
    total_days = df.groupby("device_id")["date"].nunique().rename("total_days")

    uf = uf.merge(med_daily_dsg, on="device_id", how="left")
    uf = uf.merge(load_kwh, on="device_id", how="left")
    uf = uf.merge(load_p99, on="device_id", how="left")
    uf = uf.merge(grid_imp_kwh, on="device_id", how="left")
    uf = uf.merge(full_noon, on="device_id", how="left")
    uf = uf.merge(total_days, on="device_id", how="left")

    uf["equivalent_daily_cycles"] = uf["median_daily_dsg_kwh"] / uf["usable_kwh"]
    uf["pv_kwp_per_battery_kwh"] = (uf["pv_capacity_wp"] / 1000.0) / uf["usable_kwh"]
    uf["share_days_full_before_noon"] = uf["days_full_noon"].fillna(0) / uf["total_days"]

    print("=== PART 1a: LFP 8 worst vs 8 best SOH slope ===")
    lfp = uf[uf["battery_chemistry"] == "lfp"].sort_values("soh_slope_per_month")
    cols_1a = ["device_id", "soh_slope_per_month", "usable_kwh", "median_daily_dsg_kwh", "equivalent_daily_cycles", "pv_kwp_per_battery_kwh", "share_days_full_before_noon"]
    print("Worst 8:")
    print(lfp.head(8)[cols_1a].round(3).to_string(index=False))
    print("Best 8:")
    print(lfp.tail(8)[cols_1a].round(3).to_string(index=False))

    # --- PART 1b: Solar share for hybrids ---
    uf["solar_share"] = (1.0 - uf["grid_import_kwh_total"] / uf["load_kwh_total"]).clip(0.0, 1.0)
    hyb_1b = uf[uf["system_type"] == "solar_hybrid"].sort_values("solar_share", ascending=False)
    print("\n=== PART 1b: Hybrids sorted by solar_share (top 15 of 25) ===")
    print(hyb_1b[["device_id", "solar_share", "output_priority", "charger_priority", "pv_kwh_per_kwp_per_month"]].head(15).round(3).to_string(index=False))

    # --- PART 1c: Ran-out fairness ---
    out_m = outages.merge(dev[["device_id", "system_type"]], on="device_id", how="left")
    out_m = out_m[out_m["system_type"] != "grid_tie_solar"].copy()
    out_m["dur_bucket"] = pd.cut(out_m["duration_min"], bins=[0, 15, 45, 1e9], labels=["<15m", "15-45m", ">45m"], right=False)
    fair = out_m.groupby(["system_type", "area", "dur_bucket"], observed=True).agg(
        events=("soc_start", "size"),
        med_soc_start=("soc_start", "median"),
    ).reset_index().sort_values("events", ascending=False)
    print("\n=== PART 1c: Ran-out fairness (top 15 cells) ===")
    print(fair.head(15).round(1).to_string(index=False))

    # --- PART 1d: Overload (load_vs_rated > 1.2) ---
    over = uf[uf["load_vs_rated"] > 1.2].copy()
    over["p95_load_vs_rated"] = over["load_p95_w"] / over["rated_w"]
    print("\n=== PART 1d: Units with load_vs_rated > 1.2 (grouped by sku) ===")
    print(over.groupby("sku", as_index=False).agg(
        units=("device_id", "size"),
        p95_load_vs_rated_mean=("p95_load_vs_rated", "mean"),
        e01_total=("fault_E01", "sum"),
    ).round(3).to_string(index=False))

    # --- PART 2: Risk flags & Call List (v1, post-swap for swapped units) ---
    for u_sw in ["SV-0004", "SV-0035", "SV-0037", "SV-0054"]:
        sw_val = uf.loc[uf["device_id"] == u_sw, "swap_date"].iloc[0]
        if pd.notna(sw_val) and str(sw_val) != "":
            g_post = df[(df["device_id"] == u_sw) & (df["timestamp"] >= pd.Timestamp(sw_val))].copy()
            v_soh = g_post["battery_soh_pct"].dropna()
            if len(v_soh) >= 2:
                x = (g_post.loc[v_soh.index, "timestamp"] - g_post.loc[v_soh.index, "timestamp"].iloc[0]).dt.total_seconds().to_numpy() / (30.4375 * 86400.0)
                if x[-1] > 0:
                    uf.loc[uf["device_id"] == u_sw, "soh_slope_per_month"] = float(np.polyfit(x, v_soh.to_numpy(float), 1)[0])
            v_dv = g_post["cell_imbalance_mv"].dropna()
            if len(v_dv) > 0:
                uf.loc[uf["device_id"] == u_sw, "cell_imbalance_p95_mv"] = float(np.percentile(v_dv, 95))
            post_dsg = g_post.groupby("date")["dsg_w"].sum().mul(5.0 / 60.0 / 1000.0).median()
            u_kwh = uf.loc[uf["device_id"] == u_sw, "usable_kwh"].iloc[0]
            if pd.notna(u_kwh) and u_kwh > 0:
                uf.loc[uf["device_id"] == u_sw, "equivalent_daily_cycles"] = float(post_dsg / u_kwh)

    wifi_p90 = uf["device_offline_gaps"].quantile(0.90)
    uf["flag_wifi_check"] = uf["device_offline_gaps"] > wifi_p90

    # Thresholds within system_type
    hyb_m = uf["system_type"] == "solar_hybrid"
    ups_m = uf["system_type"] == "home_ups"

    hyb_soh_p25 = uf.loc[hyb_m, "soh_slope_per_month"].quantile(0.25)
    hyb_dv_med = uf.loc[hyb_m, "cell_imbalance_p95_mv"].median()
    hyb_cyc_p75 = uf.loc[hyb_m, "equivalent_daily_cycles"].quantile(0.75)
    hyb_err_p75 = (uf.loc[hyb_m, "fault_E03"] + uf.loc[hyb_m, "fault_E04"]).quantile(0.75)
    hyb_ro_p75 = uf.loc[hyb_m, "outage_ran_out_count"].quantile(0.75)

    ups_dod_p75 = uf.loc[ups_m, "mean_daily_dod"].quantile(0.75)
    ups_lt20_p75 = uf.loc[ups_m, "share_time_soc_lt20"].quantile(0.75)
    ups_ov_p75 = uf.loc[ups_m, "overload_events"].quantile(0.75)
    ups_ro_p75 = uf.loc[ups_m, "outage_ran_out_count"].quantile(0.75)
    ups_tmp_p75 = uf.loc[ups_m, "temp_p95_c"].quantile(0.75)

    flags_fired = []
    scores = []
    for r in uf.itertuples(index=False):
        f = []
        if r.system_type == "solar_hybrid":
            if pd.notna(r.soh_slope_per_month) and r.soh_slope_per_month <= hyb_soh_p25:
                f.append("soh_worst_q")
            if pd.notna(r.cell_imbalance_p95_mv) and r.cell_imbalance_p95_mv > hyb_dv_med:
                f.append("dv_above_med")
            if pd.notna(r.equivalent_daily_cycles) and r.equivalent_daily_cycles >= hyb_cyc_p75:
                f.append("eq_cycles_p75")
            if r.stuck_soc_hours > 24:
                f.append("stuck_gt24h")
            if (r.fault_E03 + r.fault_E04) >= hyb_err_p75:
                f.append("e03_e04_p75")
            if r.outage_ran_out_count >= hyb_ro_p75:
                f.append("ranout_p75")
        elif r.system_type == "home_ups":
            if pd.notna(r.mean_daily_dod) and r.mean_daily_dod >= ups_dod_p75:
                f.append("dod_p75")
            if pd.notna(r.share_time_soc_lt20) and r.share_time_soc_lt20 >= ups_lt20_p75:
                f.append("soc_lt20_p75")
            if pd.notna(r.overload_events) and r.overload_events >= ups_ov_p75:
                f.append("overload_p75")
            if r.outage_ran_out_count >= ups_ro_p75:
                f.append("ranout_p75")
            if pd.notna(r.temp_p95_c) and r.temp_p95_c >= ups_tmp_p75:
                f.append("temp_p75")
        flags_fired.append(",".join(f))
        scores.append(len(f))

    uf["flags_fired"] = flags_fired
    uf["risk_score"] = scores

    # Isolation Forest per system_type
    uf["iforest_anomaly"] = False
    for stype, cols in [
        ("solar_hybrid", ["soh_slope_per_month", "cell_imbalance_p95_mv", "equivalent_daily_cycles", "mean_daily_dod", "temp_p95_c", "outage_ran_out_count"]),
        ("home_ups", ["mean_daily_dod", "share_time_soc_lt20", "overload_events", "outage_ran_out_count", "temp_p95_c"]),
    ]:
        sub = uf[uf["system_type"] == stype]
        X = StandardScaler().fit_transform(sub[cols].fillna(sub[cols].median()))
        preds = IsolationForest(contamination=0.15, random_state=42).fit_predict(X)
        uf.loc[sub.index, "iforest_anomaly"] = preds == -1
        top10_rule = set(sub.nlargest(10, "risk_score")["device_id"])
        anom_ids = set(sub.loc[preds == -1, "device_id"])
        print(f"\nIsolation Forest ({stype}): {len(anom_ids)} anomalies | overlap with rule top 10: {len(top10_rule & anom_ids)} ({sorted(top10_rule & anom_ids)})")

    # Build Call List (top 20 non-WIFI_CHECK units)
    batt_candidates = uf[~uf["flag_wifi_check"]].sort_values(["risk_score", "outage_ran_out_count"], ascending=False).head(20)
    cat_ups = cat[cat["category"] == "home_ups"].sort_values("rated_w")

    cat_skus = set(cat["sku"])
    lfp_row = cat[cat["sku"].str.contains("LFP", case=False, na=False)].iloc[-1]
    la_row = cat[cat["sku"].str.contains("TUB", case=False, na=False)].iloc[-1]

    call_rows = []
    for prio, r in enumerate(batt_candidates.itertuples(index=False), start=1):
        if r.system_type == "solar_hybrid":
            if r.device_id in ("SV-0004", "SV-0035", "SV-0037", "SV-0054"):
                ctype = "SETTINGS_AUDIT"
                ev = f"battery already replaced, {int(r.outage_ran_out_count)} ran-out events"
                rec = "call about daily usage + Rs 600 SVC-CONFIG audit"
                script = (
                    f"Your {r.device_id} unit in {r.area} already had its battery replaced, yet still sees {int(r.outage_ran_out_count)} ran-out events. "
                    f"We recommend a quick call about daily usage plus a Rs 600 settings audit."
                )
            elif r.outage_ran_out_count >= hyb_ro_p75 and r.outage_ran_out_count > 10:
                ctype = "RAN_OUT"
                ev = f"{int(r.outage_ran_out_count)} ran-out events, {r.mean_daily_dod:.1f}% daily depth of discharge"
                rec = "Rs 600 SVC-CONFIG audit"
                script = (
                    f"Your {r.device_id} unit in {r.area} ran out of backup {int(r.outage_ran_out_count)} times during grid outages. "
                    f"We recommend a Rs 600 settings audit first to check charging and priority settings."
                )
            elif pd.notna(r.soh_slope_per_month) and r.soh_slope_per_month <= hyb_soh_p25:
                ctype = "BATTERY_HEALTH"
                ev = f"{r.soh_slope_per_month:.2f}%/mo battery wear, {int(r.outage_ran_out_count)} ran-out events"
                rec = "Rs 600 SVC-CONFIG audit + battery health check"
                script = (
                    f"Your {r.device_id} unit in {r.area} is showing faster-than-normal battery wear. "
                    f"We recommend a Rs 600 settings audit and battery health check."
                )
            else:
                ctype = "SETTINGS_AUDIT"
                ev = f"{r.mean_daily_dod:.1f}% daily depth of discharge, {int(r.outage_ran_out_count)} ran-out events"
                rec = "Rs 600 SVC-CONFIG audit"
                script = (
                    f"Your {r.device_id} unit in {r.area} has {int(r.outage_ran_out_count)} ran-out events. "
                    f"We recommend a Rs 600 settings audit to optimise backup readiness."
                )
        else:
            if pd.notna(r.overload_events) and r.overload_events >= ups_ov_p75:
                ctype = "WRONG_SIZE"
                req_rated = r.load_p99_w / 0.8
                nxt = cat_ups[cat_ups["rated_w"] >= req_rated].head(1)
                pick = nxt.iloc[0] if len(nxt) else cat_ups.iloc[-1]
                rec_sku = pick["sku"]
                assert rec_sku in cat_skus
                rec = f"{pick['product_name']} ({rec_sku}, INR {int(pick['price_inr']):,})"
            else:
                ctype = "BATTERY_HEALTH"
                rec_sku = la_row["sku"]
                assert rec_sku in cat_skus
                rec = f"{la_row['product_name']} ({rec_sku}, INR {int(la_row['price_inr']):,})"
            ev = f"DoD={r.mean_daily_dod:.1f}%, overloads={int(r.overload_events)}, ran_out={int(r.outage_ran_out_count)}"
            script = (
                f"Hi, your {r.device_id} in {r.area} shows {ev}. "
                f"We recommend {ctype.replace('_', ' ').lower()} support with {rec}."
            )
        call_rows.append({
            "priority": prio, "device_id": r.device_id, "area": r.area,
            "system_type": r.system_type, "call_type": ctype,
            "evidence": ev, "recommended_action": rec, "script": script,
        })

    call_df = pd.DataFrame(call_rows)
    call_df.to_csv(OUT_DIR / "call_list.csv", index=False)

    # Watch list: stuck_soc_hours > 24 and not swapped
    watch = uf[(uf["stuck_soc_hours"] > 24) & (uf["swap_date"].isna() | (uf["swap_date"] == ""))].copy()
    watch_rows = []
    for r in watch.sort_values("stuck_soc_hours", ascending=False).itertuples(index=False):
        hrs = round(float(r.stuck_soc_hours), 1)
        watch_rows.append({
            "device_id": r.device_id,
            "area": r.area,
            "system_type": r.system_type,
            "call_type": "BATTERY_WATCH",
            "stuck_soc_hours": hrs,
            "script": (
                f"Hi, your {r.device_id} in {r.area} had its SOC reading freeze for {hrs} hours. "
                f"This is the same signature seen before 3 of the 4 batteries in our fleet that were later replaced, so we are monitoring it closely."
            ),
        })
    watch_df = pd.DataFrame(watch_rows)
    watch_df.to_csv(OUT_DIR / "watch_list.csv", index=False)
    print(f"\n=== Watch List ({len(watch_df)} units saved to outputs/tables/watch_list.csv) ===")
    print(watch_df[["device_id", "area", "call_type", "stuck_soc_hours"]].to_string(index=False))
    print("\n=== PART 2: Top 15 of Call List (saved 20 to outputs/tables/call_list.csv) ===")
    print(call_df.head(15)[["priority", "device_id", "area", "system_type", "call_type", "evidence"]].to_string(index=False))

    print("\n=== Check specific units in Call List ===")
    for u_chk in ["SV-0015", "SV-0025", "SV-0045", "SV-0007", "SV-0012", "SV-0014", "SV-0023", "SV-0030"]:
        hit = call_df[call_df["device_id"] == u_chk]
        if len(hit):
            print(f"{u_chk}: rank {int(hit['priority'].iloc[0])} ({hit['call_type'].iloc[0]})")
        else:
            u_row = uf[uf["device_id"] == u_chk].iloc[0]
            why = "flag_wifi_check=True" if u_row["flag_wifi_check"] else f"risk_score={u_row['risk_score']} (below top 20)"
            print(f"{u_chk}: absent ({why})")

    print("\n=== 3 Complete Sample Rows ===")
    for ct in ["BATTERY_HEALTH", "WRONG_SIZE", "SETTINGS_AUDIT"]:
        sub_ct = call_df[call_df["call_type"] == ct].head(1)
        if len(sub_ct):
            print(sub_ct.to_dict(orient="records")[0])

    # Log to ASSUMPTIONS.md
    text = ASSUMPTIONS_PATH.read_text(encoding="utf-8") if ASSUMPTIONS_PATH.exists() else ""
    block = (
        "\n## Stage 4B assumptions\n"
        "- `usable_kwh = Ah * system_voltage_v * 1.01 / 1000` (lfp) and `* 0.80 / 1000` (lead_acid).\n"
        f"- Wi-Fi check threshold: `device_offline_gaps > {wifi_p90:.1f}` (fleet p90); excluded from battery call list.\n"
        f"- Hybrid risk thresholds: `soh_slope <= {hyb_soh_p25:.3f}`, `dv_p95 > {hyb_dv_med:.1f}`, `eq_cyc >= {hyb_cyc_p75:.2f}`, `stuck > 24h`, `E03+E04 >= {hyb_err_p75:.0f}`, `ran_out >= {hyb_ro_p75:.0f}`.\n"
        f"- UPS risk thresholds: `DoD >= {ups_dod_p75:.1f}%`, `soc<20 >= {ups_lt20_p75:.3f}`, `overloads >= {ups_ov_p75:.0f}`, `ran_out >= {ups_ro_p75:.0f}`, `temp_p95 >= {ups_tmp_p75:.1f}C`.\n"
    )
    if "## Stage 4B assumptions" in text:
        text = text.split("## Stage 4B assumptions")[0].rstrip("\n") + "\n" + block
    else:
        text = text.rstrip("\n") + "\n" + block
    ASSUMPTIONS_PATH.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
