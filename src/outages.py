"""Stage 2B: Identify grid outage events and classify missing-data gaps."""

from pathlib import Path
import numpy as np
import pandas as pd

CLEAN_DIR = Path("data/clean")
ASSUMPTIONS_PATH = Path("ASSUMPTIONS.md")

GRID_START = pd.Timestamp("2025-05-01 00:00:00")
GRID_END = pd.Timestamp("2026-04-30 23:55:00")


def compute_outage_events(df: pd.DataFrame, devices: pd.DataFrame) -> pd.DataFrame:
    """Merge consecutive grid_voltage_v < 100V readings (allowing 1 missing step <=10m)."""
    area_map = devices.set_index("device_id")["area"].to_dict()
    out_df = df.loc[df["grid_voltage_v"] < 100, [
        "device_id", "timestamp", "load_power_w", "battery_soc_pct",
        "battery_status", "fault_code",
    ]].copy()

    if out_df.empty:
        return pd.DataFrame(columns=[
            "device_id", "area", "start", "end", "duration_min",
            "hour_of_day_start", "mean_load_w", "soc_start", "soc_end",
            "battery_status_ratio", "fault_codes",
        ])

    out_df = out_df.sort_values(["device_id", "timestamp"]).reset_index(drop=True)
    dt = out_df.groupby("device_id")["timestamp"].diff()
    new_event = (out_df["device_id"] != out_df["device_id"].shift(1)) | (dt > pd.Timedelta(minutes=10))
    out_df["event_id"] = new_event.cumsum()
    out_df["is_dsg"] = (out_df["battery_status"] == "discharging").astype(float)

    events = out_df.groupby("event_id", as_index=False).agg(
        device_id=("device_id", "first"),
        start=("timestamp", "min"),
        end=("timestamp", "max"),
        mean_load_w=("load_power_w", "mean"),
        soc_start=("battery_soc_pct", "first"),
        soc_end=("battery_soc_pct", "last"),
        battery_status_ratio=("is_dsg", "mean"),
        fault_codes=("fault_code", lambda s: ",".join(sorted(set(s.dropna().astype(str))))),
    )
    events["area"] = events["device_id"].map(area_map)
    events["duration_min"] = (events["end"] - events["start"]).dt.total_seconds() / 60.0 + 5.0
    events["hour_of_day_start"] = events["start"].dt.hour
    return events[[
        "device_id", "area", "start", "end", "duration_min",
        "hour_of_day_start", "mean_load_w", "soc_start", "soc_end",
        "battery_status_ratio", "fault_codes",
    ]]


def compute_and_classify_gaps(df: pd.DataFrame, devices: pd.DataFrame) -> pd.DataFrame:
    """Reindex each unit to 5-min grid, find >=2-step gaps, and classify via area neighbours."""
    full_idx = pd.date_range(GRID_START, GRID_END, freq="5min")
    n_steps = len(full_idx)
    unit_list = sorted(devices["device_id"].unique())
    area_map = devices.set_index("device_id")["area"].to_dict()

    # Build boolean matrix: True if unit is missing OR grid_voltage_v < 100 at that 5-min step
    # First, map timestamps to integer index 0..n_steps-1
    ts_to_pos = pd.Series(np.arange(n_steps), index=full_idx)
    df_pos = df["timestamp"].map(ts_to_pos).to_numpy()
    unit_to_col = {u: i for i, u in enumerate(unit_list)}
    col_idx = df["device_id"].map(unit_to_col).to_numpy()

    present = np.zeros((n_steps, len(unit_list)), dtype=bool)
    present[df_pos, col_idx] = True

    outage_pt = np.zeros((n_steps, len(unit_list)), dtype=bool)
    is_out = (df["grid_voltage_v"] < 100).fillna(False).to_numpy()
    outage_pt[df_pos[is_out], col_idx[is_out]] = True

    affected = (~present) | outage_pt

    # Find gaps (>= 2 consecutive missing steps) per unit
    gap_rows = []
    for j, u in enumerate(unit_list):
        miss = ~present[:, j]
        if not miss.any():
            continue
        # Run-length encoding on miss
        padded = np.concatenate(([False], miss, [False]))
        diffs = np.diff(padded.astype(np.int8))
        starts = np.where(diffs == 1)[0]
        ends = np.where(diffs == -1)[0] - 1
        lengths = ends - starts + 1
        keep = lengths >= 2
        for s_pos, e_pos in zip(starts[keep], ends[keep]):
            gap_rows.append({
                "device_id": u,
                "area": area_map[u],
                "s_pos": int(s_pos),
                "e_pos": int(e_pos),
                "start": full_idx[s_pos],
                "end": full_idx[e_pos],
                "duration_min": float((e_pos - s_pos + 1) * 5),
            })

    gaps = pd.DataFrame(gap_rows)
    if gaps.empty:
        return pd.DataFrame(columns=["device_id", "area", "start", "end", "duration_min", "neighbour_affected_share", "gap_class"])

    # Group unit indices by area
    area_units: dict[str, list[int]] = {}
    for j, u in enumerate(unit_list):
        area_units.setdefault(area_map[u], []).append(j)

    classes = []
    shares = []
    for row in gaps.itertuples(index=False):
        u_col = unit_to_col[row.device_id]
        others = [c for c in area_units[row.area] if c != u_col]
        if len(others) <= 1:
            shares.append(np.nan)
            classes.append("unclear_few_neighbours")
            continue
        # A neighbour is affected if it was missing or <100V at any point in [s_pos, e_pos]
        window_aff = affected[row.s_pos : row.e_pos + 1, others].any(axis=0)
        share = float(window_aff.mean())
        shares.append(round(share, 4))
        if share >= 0.5:
            classes.append("area_power_cut")
        elif share == 0.0:
            classes.append("device_offline")
        else:
            classes.append("unclear")

    gaps["neighbour_affected_share"] = shares
    gaps["gap_class"] = classes
    return gaps[["device_id", "area", "start", "end", "duration_min", "neighbour_affected_share", "gap_class"]]


def append_assumptions(n_outages: int, n_gaps: int) -> None:
    """Append Stage 2B rules to ASSUMPTIONS.md under Data cleaning rules."""
    text = ASSUMPTIONS_PATH.read_text(encoding="utf-8") if ASSUMPTIONS_PATH.exists() else ""
    addition = (
        f"- Outage readings defined as `grid_voltage_v < 100` V; consecutive readings within <=10 min "
        f"(allowing 1 missing 5-min step) merged into {n_outages:,} outage events.\n"
        f"- Missing-data gaps defined as >=2 consecutive missing 5-min readings on the 2025-05-01..2026-04-30 grid "
        f"({n_gaps:,} gap events); classified via same-area neighbours missing or `<100` V "
        f"(>=50% `area_power_cut`, 0% `device_offline`, else `unclear`; <=1 neighbour `unclear_few_neighbours`).\n"
        f"- Rows with `flag_stuck == True` are excluded from all SOC-based features (Stage 3).\n"
        f"- Firmware 1.x `err` codes 17 and 33 remain mapped to `UNKNOWN`.\n"
    )
    marker = "## Data cleaning rules\n"
    if marker in text:
        parts = text.split(marker, 1)
        # Insert at end of Data cleaning rules section (before next ## or EOF)
        rest = parts[1]
        if "\n## " in rest:
            sec, tail = rest.split("\n## ", 1)
            new_text = parts[0] + marker + sec.rstrip("\n") + "\n" + addition + "\n## " + tail
        else:
            new_text = parts[0] + marker + rest.rstrip("\n") + "\n" + addition
    else:
        new_text = text + "\n" + marker + addition
    ASSUMPTIONS_PATH.write_text(new_text, encoding="utf-8")


def main() -> None:
    df = pd.read_parquet(CLEAN_DIR / "telemetry_clean.parquet")
    devices = pd.read_csv(CLEAN_DIR / "devices_clean.csv")

    # A. Histogram of grid_voltage_v (bins of 20 V)
    vac = df["grid_voltage_v"].dropna()
    bins = np.arange(0, max(300, int(np.ceil(vac.max() / 20) * 20)) + 20, 20)
    hist, edges = np.histogram(vac, bins=bins)
    hist_df = pd.DataFrame({
        "bin": [f"{int(edges[i])}-{int(edges[i+1])}V" for i in range(len(hist))],
        "count": hist,
    })
    print("=== Grid Voltage Histogram (20V bins, non-zero) ===")
    print(hist_df[hist_df["count"] > 0].head(10).to_string(index=False))

    # A. Outage events
    outages = compute_outage_events(df, devices)
    outages.to_csv(CLEAN_DIR / "outage_events.csv", index=False)

    # B & C. Gaps
    gaps = compute_and_classify_gaps(df, devices)
    gaps.to_csv(CLEAN_DIR / "gap_events.csv", index=False)

    append_assumptions(len(outages), len(gaps))

    # D. Summary prints
    print("\n=== Outage Events per Area ===")
    area_stats = outages.groupby("area", as_index=False).agg(
        count=("duration_min", "size"),
        total_hours=("duration_min", lambda s: round(s.sum() / 60.0, 2)),
        median_min=("duration_min", "median"),
        p90_min=("duration_min", lambda s: round(np.percentile(s, 90), 1)),
        median_start_hr=("hour_of_day_start", "median"),
    ).sort_values("count", ascending=False)
    print(area_stats.head(10).to_string(index=False))

    ran_out = outages["fault_codes"].fillna("").str.contains("E03") | (outages["soc_end"] < 5)
    print(f"\nOutage events total: {len(outages):,} | Ran out of battery (E03 or soc_end < 5): {int(ran_out.sum()):,}")

    print("\n=== Gap Class Counts ===")
    print(gaps["gap_class"].value_counts().to_string())

    print("\n=== UNKNOWN-error rows with load_power_w > rated_w ===")
    rated_map = devices.set_index("device_id")["rated_w"].to_dict()
    for u in ["SV-0016", "SV-0023", "SV-0032"]:
        sub = df[(df["device_id"] == u) & (df["fault_code"] == "UNKNOWN")]
        share = (sub["load_power_w"] > rated_map[u]).mean() if len(sub) else np.nan
        print(f"{u}: {share:.4f} ({len(sub)} rows)")


if __name__ == "__main__":
    main()
