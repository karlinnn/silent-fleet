"""Part 1: Field guide for telemetry columns + all_units_status.csv."""

from pathlib import Path
import numpy as np
import pandas as pd

CLEAN_DIR = Path("data/clean")
OUT_DIR = Path("outputs/tables")
ASSUMPTIONS_PATH = Path("ASSUMPTIONS.md")

COL_META = [
    ("grid_voltage_v", "V", "AC grid input voltage", "Detect grid outages (<100V) and sags (100-200V)", "210-245V normal; <100V outage", "data-derived"),
    ("grid_power_w", "W", "Power drawn from (+) or exported to (-) grid", "Measure grid import/export and solar self-consumption", "0-rated_w; negative = export", "general knowledge"),
    ("pv_power_w", "W", "Solar PV array DC/AC power output", "Track solar generation and curtailment", "0 at night; >0 daytime up to pv_capacity_wp", "data-derived"),
    ("load_power_w", "W", "AC load power drawn by connected appliances", "Size inverters and detect overloads (>rated_w)", "<= rated_w; >rated_w triggers E01", "data-derived"),
    ("battery_voltage_v", "V", "DC battery bank terminal voltage", "Monitor charge state and under/over-voltage", "11.5-14.4V (12V), 23-28.8V (24V), 46-57.6V (48V)", "general knowledge"),
    ("battery_current_a", "A", "Battery current (+ discharging, - charging in 2.x)", "Track charge/discharge rates and energy throughput", "Within C-rate limits; <0 charging", "data-derived"),
    ("battery_soc_pct", "%", "Battery State of Charge", "Track reserve capacity, DoD, and ran-out risk", "20-100% healthy; <20% deep discharge", "data-derived"),
    ("battery_soh_pct", "%", "Battery State of Health (LFP only)", "Track capacity fade and warranty/swap timing", ">=90% healthy; <-0.5%/mo worrying", "data-derived"),
    ("battery_temp_c", "C", "Battery temperature", "Detect thermal stress accelerating degradation", "20-35C normal; >fleet p90 worrying", "data-derived"),
    ("cell_imbalance_mv", "mV", "Max cell voltage spread (LFP only)", "Early indicator of cell degradation/BMS imbalance", "<30mV healthy; >50mV worrying", "data-derived"),
    ("battery_status", "cat", "Battery state (charging, discharging, idle)", "Segment charge/discharge cycles", "Matches grid/PV/load state", "general knowledge"),
    ("fault_code", "cat", "Inverter/BMS fault code (E00-E06, UNKNOWN)", "Diagnose overloads (E01), ran-out (E03), sags (E05)", "None/E00 normal; E01/E03/E04/E05 actionable", "data-derived"),
    ("cycle_count", "count", "Cumulative battery charge/discharge cycles", "Track battery age and detect swaps (negative jump)", "Monotonic increasing; drop = swap", "data-derived"),
]


def build_field_guide(df: pd.DataFrame, dev: pd.DataFrame) -> None:
    df = df.merge(dev[["device_id", "system_type"]], on="device_id", how="left")
    rows = []
    for col, unit, meaning, why, rule, source in COL_META:
        row = {
            "column": col, "unit": unit, "meaning": meaning, "why_recorded": why,
            "healthy_vs_worrying_rule": rule, "rule_source": source,
        }
        if col in ("battery_status", "fault_code"):
            for st in ["home_ups", "solar_hybrid", "grid_tie_solar"]:
                sub = df.loc[df["system_type"] == st, col].dropna()
                row[f"{st}_p5_p50_p95"] = f"top={sub.mode().iloc[0]}" if len(sub) else "N/A"
        else:
            for st in ["home_ups", "solar_hybrid", "grid_tie_solar"]:
                mask = df["system_type"] == st
                if col == "battery_soc_pct":
                    mask &= ~df["flag_stuck"]
                sub = pd.to_numeric(df.loc[mask, col], errors="coerce").dropna()
                if len(sub):
                    p5, p50, p95 = np.percentile(sub, [5, 50, 95])
                    row[f"{st}_p5_p50_p95"] = f"{p5:.1f} / {p50:.1f} / {p95:.1f}"
                else:
                    row[f"{st}_p5_p50_p95"] = "N/A"
        rows.append(row)

    extra_rows = [
        {"column": "1x_schema_format", "unit": "meta", "meaning": "1.x CSV uses epoch UTC ts, inverted ibat, F tbat, int err", "why_recorded": "Legacy firmware", "healthy_vs_worrying_rule": "Convert to 2.x IST/C/sign", "rule_source": "data-derived", "home_ups_p5_p50_p95": "12 units", "solar_hybrid_p5_p50_p95": "N/A", "grid_tie_solar_p5_p50_p95": "N/A"},
        {"column": "err_17_33_UNKNOWN", "unit": "cat", "meaning": "1.x error codes 17 and 33 not in E00-E06", "why_recorded": "Undocumented 1.x faults", "healthy_vs_worrying_rule": "235 rows kept as UNKNOWN", "rule_source": "data-derived", "home_ups_p5_p50_p95": "235 rows", "solar_hybrid_p5_p50_p95": "N/A", "grid_tie_solar_p5_p50_p95": "N/A"},
        {"column": "grid_tie_no_load_bat", "unit": "meta", "meaning": "grid_tie_solar units report no load or battery telemetry", "why_recorded": "No battery/backup path", "healthy_vs_worrying_rule": "Expected blanks, not errors", "rule_source": "data-derived", "home_ups_p5_p50_p95": "N/A", "solar_hybrid_p5_p50_p95": "N/A", "grid_tie_solar_p5_p50_p95": "4 units"},
        {"column": "cycle_count_swaps", "unit": "count", "meaning": "Cumulative cycles; negative jump = battery swap", "why_recorded": "Track battery age", "healthy_vs_worrying_rule": "Drop coincides with SOH jump", "rule_source": "data-derived", "home_ups_p5_p50_p95": "0 swaps", "solar_hybrid_p5_p50_p95": "4 swaps", "grid_tie_solar_p5_p50_p95": "N/A"},
        {"column": "stuck_soc_flag", "unit": "bool", "meaning": "SOC frozen >288 readings while not idle-at-100%", "why_recorded": "Sensor/BMS freeze", "healthy_vs_worrying_rule": "24,397 rows excluded from SOC", "rule_source": "data-derived", "home_ups_p5_p50_p95": "flagged", "solar_hybrid_p5_p50_p95": "flagged", "grid_tie_solar_p5_p50_p95": "N/A"},
    ]
    fg = pd.DataFrame(rows + extra_rows)
    fg.to_csv(OUT_DIR / "field_guide.csv", index=False)
    print(f"=== 1. Field Guide ({len(fg)} rows saved to outputs/tables/field_guide.csv) ===")


def build_all_units_status(df: pd.DataFrame, uf: pd.DataFrame, dev: pd.DataFrame) -> None:
    call_df = pd.read_csv(OUT_DIR / "call_list.csv")
    call_map = call_df.set_index("device_id").to_dict(orient="index")
    wifi_p90 = uf["device_offline_gaps"].quantile(0.90)

    # Overload E01 jump >= 1000W within 1 reading + median hour
    df_s = df.sort_values(["device_id", "timestamp"]).copy()
    df_s["load_jump"] = df_s.groupby("device_id")["load_power_w"].diff()
    e01_jump = df_s[(df_s["fault_code"] == "E01") & (df_s["load_jump"] >= 1000)]
    jump_cnt = e01_jump.groupby("device_id").size().to_dict()
    jump_hr = e01_jump.groupby("device_id")["timestamp"].apply(lambda s: s.dt.hour.median()).to_dict()

    outages = pd.read_csv(CLEAN_DIR / "outage_events.csv")
    med_out_soc = outages.groupby("device_id")["soc_start"].median().to_dict()
    prio_map = dev.set_index("device_id")["output_priority"].to_dict()
    swap_units = {"SV-0004", "SV-0035", "SV-0037", "SV-0054"}

    rows = []
    for r in uf.itertuples(index=False):
        u = r.device_id
        b_watch = bool(pd.notna(r.stuck_soc_hours) and r.stuck_soc_hours > 24 and u not in swap_units)
        out_soc = med_out_soc.get(u, np.nan)
        is_blank_prio_low_soc = (r.system_type == "solar_hybrid") and pd.isna(prio_map.get(u)) and pd.notna(out_soc) and (out_soc < 30)

        if r.device_offline_gaps > wifi_p90:
            status = "WIFI_CHECK"
            reason = f"{int(r.device_offline_gaps)} offline gaps, {r.outage_hours_per_year:.1f} outage hrs/yr, {r.mean_daily_dod:.1f}% daily depth of discharge"
            script = f"Your {u} unit in {r.area} had {int(r.device_offline_gaps)} offline gaps, consistent with a Wi-Fi or gateway issue. We recommend a quick connectivity check."
        elif u == "SV-0043":
            status = "SETTINGS_FIX"
            reason = "enters outages at about 17% charge; cause cannot be determined from telemetry; Rs 600 audit first"
            script = f"Your {u} unit in {r.area} enters outages at about 17% charge, and the cause cannot be determined from telemetry alone. We recommend a Rs 600 settings audit first."
        elif u in ("SV-0018", "SV-0035") or is_blank_prio_low_soc:
            status = "SETTINGS_FIX"
            reason = f"{r.outage_hours_per_year:.1f} outage hrs/yr, {r.mean_daily_dod:.1f}% daily depth of discharge, {int(r.outage_ran_out_count)} ran-out events"
            script = f"Your {u} unit in {r.area} may have a configuration issue affecting backup readiness. We recommend a Rs 600 settings audit before any hardware change."
        elif u in swap_units:
            status = "CALL_NOW"
            reason = f"battery already swapped, {r.mean_daily_dod:.1f}% daily depth of discharge, {int(r.outage_ran_out_count)} ran-out events"
            script = f"Your {u} unit in {r.area} had a battery replacement and still sees heavy daily cycling. We recommend a quick call on daily usage plus a Rs 600 settings audit."
        elif u in call_map:
            cm = call_map[u]
            status = "SETTINGS_FIX" if cm["call_type"] == "SETTINGS_AUDIT" else "CALL_NOW"
            reason = f"{r.mean_daily_dod:.1f}% daily depth of discharge, {int(r.outage_ran_out_count)} ran-out events, {int(r.overload_events)} overload events"
            if pd.notna(r.overload_events) and r.overload_events > 0 and u in jump_cnt:
                reason += f", {jump_cnt[u]} E01s after 1000W+ jump (median hr {jump_hr[u]:.0f})"
            script = f"Your {u} unit in {r.area} shows {int(r.outage_ran_out_count)} ran-out events and {int(r.overload_events)} overloads. We recommend a service review to check sizing and settings."
        elif r.system_type == "solar_hybrid" and pd.notna(r.mean_daily_dod) and r.mean_daily_dod < 5 and r.outage_hours_per_year < 50:
            status = "UPSELL_LEAD"
            reason = f"{r.mean_daily_dod:.1f}% daily depth of discharge, {r.outage_hours_per_year:.1f} outage hrs/yr, {r.pv_kwh_per_kwp_per_month:.1f} kWh/kWp/mo"
            script = f"Your {u} unit in {r.area} uses only {r.mean_daily_dod:.1f}% of its battery daily, consistent with spare capacity. We can review adding solar or shifting more loads."
        else:
            status = "HEALTHY"
            dod_s = f"{r.mean_daily_dod:.1f}%" if pd.notna(r.mean_daily_dod) else "N/A"
            out_s = f"{r.outage_hours_per_year:.1f}" if pd.notna(r.outage_hours_per_year) else "N/A"
            reason = f"{dod_s} daily depth of discharge, {out_s} outage hrs/yr, {int(r.device_offline_gaps)} offline gaps"
            script = f"Your {u} unit in {r.area} is operating within normal fleet ranges. No action is needed."
        rows.append({
            "device_id": u, "area": r.area, "system_type": r.system_type,
            "status": status, "battery_watch": b_watch, "status_reason": reason, "script": script,
        })

    st_df = pd.DataFrame(rows)
    st_df.to_csv(OUT_DIR / "all_units_status.csv", index=False)
    print(f"\n=== 2. All Units Status ({len(st_df)} units) ===")
    print(st_df["status"].value_counts().to_string())


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(CLEAN_DIR / "telemetry_clean.parquet")
    dev = pd.read_csv(CLEAN_DIR / "devices_clean.csv")
    uf = pd.read_csv(CLEAN_DIR / "unit_features.csv")

    build_field_guide(df, dev)
    build_all_units_status(df, uf, dev)

    text = ASSUMPTIONS_PATH.read_text(encoding="utf-8") if ASSUMPTIONS_PATH.exists() else ""
    block = (
        "\n## What the data dictionary leaves out\n"
        "- Firmware 1.x CSV format (epoch UTC timestamps, inverted `ibat` sign, Fahrenheit `tbat`, integer `err`).\n"
        "- Unknown error codes `17` and `33` on 1.x units (235 rows, kept as `UNKNOWN`).\n"
        "- `grid_tie_solar` units have no load or battery telemetry (expected blanks, not errors).\n"
        "- `cycle_count` counts cumulative charge/discharge cycles and resets downward on battery swaps.\n"
        "- Stuck SOC sensor runs (>288 identical non-null readings while not idle-at-100%) flagged as `flag_stuck`.\n"
    )
    if "## What the data dictionary leaves out" in text:
        text = text.split("## What the data dictionary leaves out")[0].rstrip("\n") + "\n" + block
    else:
        text = text.rstrip("\n") + "\n" + block
    ASSUMPTIONS_PATH.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
