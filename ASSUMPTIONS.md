# Assumptions & Data Cleaning Log
## Data cleaning rules
- Unknown 1.x `err` codes mapped to `UNKNOWN`: 235
- Dropped out-of-range timestamps (< 2025-05-01 or > 2026-04-30 23:55): 240
- Dropped exact duplicates on `(device_id, timestamp)` (keep first): 7394
- Invalid `battery_soc_pct` (< 0 or > 100) set to NaN (`flag_soc`): 86
- Invalid `battery_temp_c` (== -40 or outside -10..80 C) set to NaN (`flag_temp`): 113
- Stuck sensor runs (> 288 identical non-null readings, not idle-at-100%) flagged (`flag_stuck`): 24397
  - battery_soc_pct: 24397 rows across ['SV-0004', 'SV-0007', 'SV-0012', 'SV-0014', 'SV-0023', 'SV-0030', 'SV-0035', 'SV-0043', 'SV-0054']
- Outage readings defined as `grid_voltage_v < 100` V; consecutive readings within <=10 min (allowing 1 missing 5-min step) merged into 6,628 outage events.
- Missing-data gaps defined as >=2 consecutive missing 5-min readings on the 2025-05-01..2026-04-30 grid (5,944 gap events); classified via same-area neighbours missing or `<100` V (>=50% `area_power_cut`, 0% `device_offline`, else `unclear`; <=1 neighbour `unclear_few_neighbours`).
- Rows with `flag_stuck == True` are excluded from all SOC-based features (Stage 3).
- Firmware 1.x `err` codes 17 and 33 remain mapped to `UNKNOWN`.

## Device metadata mismatches (`flag_mismatch`)
- `SV-0002` (solar_hybrid): rated_w=3000, load_max=3614, pv_cap=3000, pv_max=2050.0, has_pv=True
- `SV-0004` (solar_hybrid): rated_w=3000, load_max=3742, pv_cap=4000, pv_max=2228.0, has_pv=True
- `SV-0007` (solar_hybrid): rated_w=2200, load_max=3597, pv_cap=1500, pv_max=1267.0, has_pv=True
- `SV-0008` (solar_hybrid): rated_w=3000, load_max=3708, pv_cap=3000, pv_max=2466.0, has_pv=True
- `SV-0011` (home_ups): rated_w=800, load_max=1772, pv_cap=0, pv_max=<NA>, has_pv=False
- `SV-0013` (solar_hybrid): rated_w=3000, load_max=3625, pv_cap=4000, pv_max=2513.0, has_pv=True
- `SV-0014` (solar_hybrid): rated_w=3000, load_max=4201, pv_cap=2500, pv_max=2118.0, has_pv=True
- `SV-0015` (home_ups): rated_w=1040, load_max=2121, pv_cap=0, pv_max=<NA>, has_pv=False
- `SV-0016` (solar_hybrid): rated_w=920, load_max=1106, pv_cap=400, pv_max=346.0, has_pv=True
- `SV-0017` (solar_hybrid): rated_w=1440, load_max=1747, pv_cap=1500, pv_max=1022.0, has_pv=True
- `SV-0018` (solar_hybrid): rated_w=3000, load_max=3733, pv_cap=3000, pv_max=1182.0, has_pv=True
- `SV-0019` (solar_hybrid): rated_w=3000, load_max=3651, pv_cap=4000, pv_max=2181.0, has_pv=True
- `SV-0023` (solar_hybrid): rated_w=1440, load_max=3218, pv_cap=1000, pv_max=862.0, has_pv=True
- `SV-0025` (home_ups): rated_w=1040, load_max=2354, pv_cap=0, pv_max=<NA>, has_pv=False
- `SV-0027` (home_ups): rated_w=1800, load_max=2221, pv_cap=0, pv_max=<NA>, has_pv=False
- `SV-0030` (solar_hybrid): rated_w=3000, load_max=7232, pv_cap=2500, pv_max=2222.0, has_pv=True
- `SV-0031` (home_ups): rated_w=3000, load_max=3742, pv_cap=0, pv_max=<NA>, has_pv=False
- `SV-0032` (solar_hybrid): rated_w=1440, load_max=1740, pv_cap=500, pv_max=417.0, has_pv=True
- `SV-0034` (solar_hybrid): rated_w=1440, load_max=1746, pv_cap=600, pv_max=530.0, has_pv=True
- `SV-0036` (home_ups): rated_w=760, load_max=2360, pv_cap=0, pv_max=<NA>, has_pv=False
- `SV-0037` (solar_hybrid): rated_w=3000, load_max=3700, pv_cap=3000, pv_max=2508.0, has_pv=True
- `SV-0038` (solar_hybrid): rated_w=1440, load_max=1766, pv_cap=1500, pv_max=1114.0, has_pv=True
- `SV-0041` (home_ups): rated_w=880, load_max=1564, pv_cap=0, pv_max=<NA>, has_pv=False
- `SV-0043` (solar_hybrid): rated_w=3000, load_max=6642, pv_cap=2000, pv_max=1761.0, has_pv=True
- `SV-0044` (solar_hybrid): rated_w=1440, load_max=3369, pv_cap=1500, pv_max=1284.0, has_pv=True
- `SV-0045` (home_ups): rated_w=1040, load_max=2036, pv_cap=0, pv_max=<NA>, has_pv=False
- `SV-0046` (home_ups): rated_w=760, load_max=1291, pv_cap=0, pv_max=<NA>, has_pv=False
- `SV-0047` (home_ups): rated_w=3000, load_max=3671, pv_cap=0, pv_max=<NA>, has_pv=False
- `SV-0049` (home_ups): rated_w=880, load_max=2269, pv_cap=0, pv_max=<NA>, has_pv=False
- `SV-0050` (home_ups): rated_w=1800, load_max=2171, pv_cap=0, pv_max=<NA>, has_pv=False
- `SV-0051` (home_ups): rated_w=880, load_max=1536, pv_cap=0, pv_max=<NA>, has_pv=False
- `SV-0053` (solar_hybrid): rated_w=3000, load_max=3876, pv_cap=3000, pv_max=2580.0, has_pv=True
- `SV-0054` (solar_hybrid): rated_w=2200, load_max=3723, pv_cap=1500, pv_max=1250.0, has_pv=True

## Part 2 assumptions
- Energy approximated from 5-min power snapshots: `Energy (kWh) = sum(W) * 5/60 / 1000`.
- `flag_stuck == True` rows excluded from all SOC-based features.
- `cycles_per_month` sums positive `diff(cycle_count)` only (negative jumps ignored).
- `hours_above_fleet_p90_temp` counts readings with `battery_temp_c` above the within-`system_type` fleet p90 temperature * 5/60 (replaced `hours_above_40c`); `share_hot_hours_12_18` is share of those hot hours in 12:00-17:55.
- `soh_slope_per_month` and `cell_imbalance_slope_per_month` use OLS slope per 30.4375-day month (LFP only).
- `overload_events` = runs of >= 3 consecutive readings with `load_power_w > rated_w`.
- `sunny_first_soc99_hour` = median hour_frac of first `SOC >= 99` on sunny days (`daily_pv_peak > 0.5 * pv_capacity_wp`).
- `curtailment_proxy_share_days` = share of days where `SOC >= 99` before 12:00 while `pv_power_w > 0.5 * daily_pv_peak`.

## Stage 3B assumptions
- Battery swap detected at `cycle_count.diff() < 0` (coincides with SOH jump > 1%) for SV-0004, SV-0035, SV-0037, SV-0054; `battery_age_months_at_end_real` measured from swap date (or `battery_install_date`) to 2026-04-30.
- Outage `runout_flag` is True if ANY of: `E03` in `fault_codes`, `load_power_w == 0` while `grid_voltage_v < 100` for >=2 readings, or a telemetry gap starts inside `[start, end + 5min]`.

## Stage 4A assumptions
- `stuck_soc_hours` added to `unit_features.csv`; flagged rows remain excluded from all SOC-based features.
- SOH loss driver correlations (n=25 LFP units) use post-swap telemetry for the 4 swapped units (SV-0004, SV-0035, SV-0037, SV-0054).

## Stage 4B assumptions
- `usable_kwh = Ah * system_voltage_v * 1.01 / 1000` (lfp) and `* 0.80 / 1000` (lead_acid).
- Wi-Fi check threshold: `device_offline_gaps > 115.0` (fleet p90); excluded from battery call list.
- Hybrid risk thresholds: `soh_slope <= -0.554`, `dv_p95 > 35.0`, `eq_cyc >= 0.71`, `stuck > 24h`, `E03+E04 >= 137`, `ran_out >= 15`.
- UPS risk thresholds: `DoD >= 6.8%`, `soc<20 >= 0.000`, `overloads >= 244`, `ran_out >= 0`, `temp_p95 >= 33.8C`.

## What the data dictionary leaves out
- Firmware 1.x CSV format (epoch UTC timestamps, inverted `ibat` sign, Fahrenheit `tbat`, integer `err`).
- Unknown error codes `17` and `33` on 1.x units (235 rows, kept as `UNKNOWN`).
- `grid_tie_solar` units have no load or battery telemetry (expected blanks, not errors).
- `cycle_count` counts cumulative charge/discharge cycles and resets downward on battery swaps.
- Stuck SOC sensor runs (>288 identical non-null readings while not idle-at-100%) flagged as `flag_stuck`.

## Part 4 assumptions and sources
- Roof area: 10 sq m per kWp; PV yield: 120 kWh/kWp/month.
- Demo households without `grid_power_w` (`SV-0052`, `SV-0006`) use assumed Rs 900/mo electricity bill.
- BESCOM FY25 true-up: Rs 0.56/kWh from 1 May 2026 (placeholder slab table in `tariffs.py` marked TODO).
- PM Surya Ghar subsidy: Rs 30,000/kW up to 2 kW, Rs 18,000 for 3rd kW, capped at Rs 78,000; applies to PV portion of Hybrid.
- Outage coverage computed by replaying all real outage events in the selected area from `outage_events.csv`.
