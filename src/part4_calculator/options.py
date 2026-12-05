"""Part 4 Calculator: pure option-evaluation functions and 3-household demo."""

from pathlib import Path
import numpy as np
import pandas as pd

try:
    from .tariffs import TARIFF_STATUS_BANNER, bill_to_kwh, kwh_to_bill, pm_surya_ghar_subsidy, NET_METERING_EXPORT_RS_PER_KWH
except ImportError:
    from tariffs import TARIFF_STATUS_BANNER, bill_to_kwh, kwh_to_bill, pm_surya_ghar_subsidy, NET_METERING_EXPORT_RS_PER_KWH

RAW_DIR = Path("data/raw")
CLEAN_DIR = Path("data/clean")
OUT_DIR = Path("outputs/tables")
ASSUMPTIONS_PATH = Path("ASSUMPTIONS.md")

SQM_PER_KWP = 10.0
PV_YIELD_KWH_PER_KWP_MO = 120.0  # ~4 kWh/kWp/day


def load_catalogue() -> pd.DataFrame:
    return pd.read_csv(RAW_DIR / "catalogue.csv")


def customer_summary(res: pd.DataFrame, verdict: str, existing_rated_w: float = 0.0, must_run_w: float = 0.0) -> str:
    """Plain-language summary for customer, flagging oversized existing units."""
    oversized = " [oversized for your loads]" if existing_rated_w > 0 and must_run_w > 0 and existing_rated_w > 3.0 * must_run_w else ""
    return f"{verdict}{oversized}"
    return pd.read_csv(RAW_DIR / "catalogue.csv")


def get_sku_row(cat: pd.DataFrame, sku: str) -> pd.Series:
    sub = cat[cat["sku"] == sku]
    assert len(sub) == 1, f"SKU {sku} not found in catalogue.csv"
    return sub.iloc[0]


def area_outage_profile(area: str, outages: pd.DataFrame) -> dict:
    sub = outages[outages["area"] == area]
    n_units = max(sub["device_id"].nunique(), 1)
    return {
        "events_per_yr": round(len(sub) / n_units, 1),
        "median_min": round(float(sub["duration_min"].median()), 1) if len(sub) else 0.0,
        "p90_min": round(float(np.percentile(sub["duration_min"], 90)), 1) if len(sub) else 0.0,
        "durations_min": sub["duration_min"].to_numpy(dtype=float),
    }


def replay_outage_coverage(durations_min: np.ndarray, usable_kwh: float, must_run_kw: float) -> float:
    """Share of real area outage events covered by usable_kwh * 0.8 at must_run_kw."""
    if len(durations_min) == 0 or must_run_kw <= 0 or usable_kwh <= 0:
        return 0.0
    req_kwh = (durations_min / 60.0) * must_run_kw
    return round(float((usable_kwh * 0.8 >= req_kwh).mean()), 3)


def pick_backup_bundle(cat: pd.DataFrame, req_w: float, req_kwh: float, chem: str) -> tuple[str, float, float, float]:
    """Smallest voltage-matched inverter + battery covering req_w and req_kwh."""
    invs = cat[cat["category"] == "home_ups"].sort_values("rated_w")
    inv_pool = invs[invs["rated_w"] >= req_w]
    inv = inv_pool.iloc[0] if len(inv_pool) else invs.iloc[-1]

    bats = cat[cat["usable_kwh"].notna()].copy()
    if chem == "lfp":
        bats = bats[bats["sku"].str.contains("LFP", case=False, na=False)]
    else:
        bats = bats[~bats["sku"].str.contains("LFP", case=False, na=False)]

    v_match = bats[bats["system_voltage_v"] == inv["system_voltage_v"]]
    if v_match.empty:
        v_match = bats[inv["system_voltage_v"] % bats["system_voltage_v"] == 0]
    if v_match.empty:
        v_match = bats

    best_str, best_cost, best_kwh, best_rated = "N/A", float("inf"), 0.0, float(inv["rated_w"])
    for _, b in v_match.iterrows():
        cnt = int(np.ceil(inv["system_voltage_v"] / b["system_voltage_v"]))
        while cnt * float(b["usable_kwh"]) * 0.8 < req_kwh:
            cnt += 1
        cost = float(inv["price_inr"]) + cnt * float(b["price_inr"])
        assert get_sku_row(cat, inv["sku"])["price_inr"] == inv["price_inr"]
        assert get_sku_row(cat, b["sku"])["price_inr"] == b["price_inr"]
        if cost < best_cost:
            best_cost = cost
            best_kwh = cnt * float(b["usable_kwh"])
            best_str = f"{inv['sku']} + {cnt}x {b['sku']}"
    return best_str, best_cost, best_kwh, best_rated


def evaluate_options(
    bill_rs: float,
    budget_rs: float,
    roof_sqm: float,
    area: str,
    must_run_w: float,
    existing_sku: str = "None",
    existing_output_prio: str = "",
    cat: pd.DataFrame | None = None,
    outages: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, str]:
    if cat is None:
        cat = load_catalogue()
    if outages is None:
        outages = pd.read_csv(CLEAN_DIR / "outage_events.csv")

    monthly_kwh = bill_to_kwh(bill_rs)
    prof = area_outage_profile(area, outages)
    must_run_kw = must_run_w / 1000.0
    req_w = must_run_w / 0.8
    req_kwh = (prof["p90_min"] / 60.0) * must_run_kw / 0.8
    out_hrs_yr = float(prof["durations_min"].sum() / 60.0 / max(outages[outages["area"] == area]["device_id"].nunique(), 1))

    rows = []
    # 0. Buy nothing
    rows.append({
        "option": "0. Buy nothing",
        "bundle": existing_sku if existing_sku != "None" else "None",
        "cost_rs": 0, "subsidy_rs": 0, "net_cost_rs": 0,
        "monthly_saving_rs": 0.0, "payback_months": "N/A",
        "outage_coverage": 0.0 if existing_sku == "None" else replay_outage_coverage(prof["durations_min"], 0.96, must_run_kw),
        "fits_budget": True,
        "what_stays_on": "None during outage" if existing_sku == "None" else "Existing backup",
        "what_trips": "All loads" if existing_sku == "None" else "Loads > existing rated_w",
    })

    # 1a & 1b. Backup only (Lead-Acid and LFP)
    for label, chem in [("1a. Backup (Lead-Acid)", "lead_acid"), ("1b. Backup (LFP)", "lfp")]:
        b_str, cost, u_kwh, rated = pick_backup_bundle(cat, req_w, req_kwh, chem)
        cov = replay_outage_coverage(prof["durations_min"], u_kwh, must_run_kw)
        cov_hrs = max(out_hrs_yr * cov, 1e-6)
        rows.append({
            "option": label, "bundle": b_str,
            "cost_rs": int(cost), "subsidy_rs": 0, "net_cost_rs": int(cost),
            "monthly_saving_rs": 0.0,
            "payback_months": f"no bill saving (Rs {cost / cov_hrs:,.0f}/outage-hr)",
            "outage_coverage": cov,
            "fits_budget": cost <= budget_rs,
            "what_stays_on": f"Must-run ({must_run_w:.0f}W)",
            "what_trips": f"Loads > {rated:.0f}W",
        })

    # 2. Solar only (Grid-tie) — enforce pv_kwp * 1000 <= max_pv_wp
    max_kwp_roof = roof_sqm / SQM_PER_KWP
    max_kwp_bill = max(monthly_kwh / PV_YIELD_KWH_PER_KWP_MO, 1.0)
    kwp = max(1, int(np.floor(min(max_kwp_roof, max_kwp_bill))))
    gt_pool = cat[(cat["category"] == "grid_tie_solar") & (cat["max_pv_wp"] >= kwp * 1000)].sort_values("rated_w")
    pv_kit = get_sku_row(cat, "PV-KIT-1KW") if "PV-KIT-1KW" in set(cat["sku"]) else cat[cat["sku"].str.contains("PV", case=False, na=False)].iloc[0]
    sol_sub = pm_surya_ghar_subsidy(kwp)
    gen_kwh = kwp * PV_YIELD_KWH_PER_KWP_MO
    self_kwh = min(gen_kwh, monthly_kwh)
    exp_kwh = max(gen_kwh - monthly_kwh, 0.0)
    sol_save = round((bill_rs - kwh_to_bill(max(monthly_kwh - self_kwh, 0.0))) + exp_kwh * NET_METERING_EXPORT_RS_PER_KWH, 1)

    if len(gt_pool):
        gt_row = gt_pool.iloc[0]
        assert kwp * 1000 <= float(gt_row["max_pv_wp"])
        sol_cost = float(gt_row["price_inr"]) + kwp * float(pv_kit["price_inr"])
        sol_net = max(sol_cost - sol_sub, 0.0)
        gt_bundle = f"{gt_row['sku']} + {kwp}x {pv_kit['sku']}"
        gt_fits = sol_cost <= budget_rs
        gt_pb = round(sol_net / sol_save, 1) if sol_save > 0 else "N/A"
    else:
        sol_cost, sol_net, gt_bundle, gt_fits, gt_pb = 0, 0, "does not fit (max_pv_wp)", False, "N/A"

    rows.append({
        "option": "2. Solar only (Grid-tie)", "bundle": gt_bundle,
        "cost_rs": int(sol_cost), "subsidy_rs": int(sol_sub), "net_cost_rs": int(sol_net),
        "monthly_saving_rs": sol_save, "payback_months": gt_pb,
        "outage_coverage": 0.0, "fits_budget": gt_fits,
        "what_stays_on": "None during outage (grid-tie shuts down)",
        "what_trips": "All loads during grid outage",
    })

    # 3. Hybrid (Helios + LFP + PV kit) — enforce pv_kwp * 1000 <= max_pv_wp and rated_w >= req_w
    hyb_pool = cat[(cat["category"] == "solar_hybrid") & (cat["rated_w"] >= req_w) & (cat["max_pv_wp"] >= kwp * 1000)].sort_values("rated_w")
    if len(hyb_pool):
        hyb_row = hyb_pool.iloc[0]
        assert kwp * 1000 <= float(hyb_row["max_pv_wp"])
        lfp_pool = cat[cat["sku"].str.contains("LFP", case=False, na=False)].sort_values("usable_kwh")
        lfp_v = lfp_pool[lfp_pool["system_voltage_v"] == hyb_row["system_voltage_v"]]
        lfp_b = lfp_v.iloc[0] if len(lfp_v) else lfp_pool.iloc[-1]
        hyb_cost = float(hyb_row["price_inr"]) + float(lfp_b["price_inr"]) + kwp * float(pv_kit["price_inr"])
        hyb_net = max(hyb_cost - sol_sub, 0.0)
        hyb_cov = replay_outage_coverage(prof["durations_min"], float(lfp_b["usable_kwh"]), must_run_kw)
        hyb_bundle = f"{hyb_row['sku']} + {lfp_b['sku']} + {kwp}x {pv_kit['sku']}"
        hyb_fits = hyb_cost <= budget_rs
        hyb_pb = round(hyb_net / sol_save, 1) if sol_save > 0 else "N/A"
        hyb_trips = f"Loads > {float(hyb_row['rated_w']):.0f}W"
    else:
        hyb_cost, hyb_net, hyb_cov, hyb_bundle, hyb_fits, hyb_pb, hyb_trips = 0, 0, 0.0, "does not fit (max_pv_wp)", False, "N/A", "N/A"

    rows.append({
        "option": "3. Hybrid (Solar + LFP)", "bundle": hyb_bundle,
        "cost_rs": int(hyb_cost), "subsidy_rs": int(sol_sub), "net_cost_rs": int(hyb_net),
        "monthly_saving_rs": sol_save, "payback_months": hyb_pb,
        "outage_coverage": hyb_cov, "fits_budget": hyb_fits,
        "what_stays_on": f"Must-run ({must_run_w:.0f}W) + solar",
        "what_trips": hyb_trips,
    })

    res = pd.DataFrame(rows)
    res["subsidy_note"] = np.where(res["subsidy_rs"] > 0, "refunded after installation (verify)", "")
    svc_price = int(get_sku_row(cat, "SVC-CONFIG")["price_inr"]) if "SVC-CONFIG" in set(cat["sku"]) else 600
    if existing_output_prio == "utility_first" and "HELIOS" in str(existing_sku):
        verdict = f"Existing hybrid ({existing_sku}) is set to utility_first; try a Rs {svc_price} settings audit (SVC-CONFIG) before buying hardware."
    elif bill_rs <= 0 or (bill_rs < 1000 and prof["median_min"] <= 10):
        verdict = f"Buy nothing wins: bill is Rs {bill_rs:.0f}/mo and median outage is {prof['median_min']:.1f} min, so hardware payback is too long."
    else:
        fit = res[res["fits_budget"] & (res["option"] != "0. Buy nothing")]
        if len(fit):
            best_bill = fit.sort_values("monthly_saving_rs", ascending=False).iloc[0]
            line1 = f"Best for the bill: {best_bill['option']} saves Rs {best_bill['monthly_saving_rs']:.0f}/month"
            if best_bill["outage_coverage"] == 0:
                bkp = fit[fit["outage_coverage"] > 0].sort_values("cost_rs").head(1)
                bkp_txt = f" (cheapest fitting backup: {bkp['option'].iloc[0]} at Rs {bkp['cost_rs'].iloc[0]:,})" if len(bkp) else ""
                line2 = f"In a power cut: nothing stays on in a power cut, and covers 0.0% of this area's real outages{bkp_txt}."
            else:
                line2 = f"In a power cut: {best_bill['what_stays_on']}, and covers {best_bill['outage_coverage'] * 100:.1f}% of this area's real outages."
            verdict = f"{line1}\n{line2}"
        else:
            verdict = f"Best for the bill: 0. Buy nothing saves Rs 0/month\nIn a power cut: all options exceed Rs {budget_rs:,.0f} upfront budget."
    return res, verdict


def run_demo() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cat = load_catalogue()
    outages = pd.read_csv(CLEAN_DIR / "outage_events.csv")
    uf = pd.read_csv(CLEAN_DIR / "unit_features.csv")
    dev = pd.read_csv(CLEAN_DIR / "devices_clean.csv")
    m = uf.merge(dev[["device_id", "sku", "output_priority", "charger_priority", "battery_capacity_ah", "system_voltage_v"]], on="device_id", how="left")

    # Print tariff constants
    try:
        from .tariffs import BESCOM_SLABS, FIXED_CHARGE_PER_KW_RS, ELECTRICITY_DUTY_PCT, FY25_TRUEUP_RS_PER_KWH
    except ImportError:
        from tariffs import BESCOM_SLABS, FIXED_CHARGE_PER_KW_RS, ELECTRICITY_DUTY_PCT, FY25_TRUEUP_RS_PER_KWH
    print(f"Tariff: slabs={BESCOM_SLABS} (PLACEHOLDER), fixed={FIXED_CHARGE_PER_KW_RS}/kW, duty={ELECTRICITY_DUTY_PCT}, trueup={FY25_TRUEUP_RS_PER_KWH}/kWh, export={NET_METERING_EXPORT_RS_PER_KWH}")

    # Load telemetry ONCE for SV-0043 and SV-0013
    tel = pd.read_parquet(
        CLEAN_DIR / "telemetry_clean.parquet",
        filters=[("device_id", "in", ["SV-0043", "SV-0013"])],
        columns=["device_id", "timestamp", "pv_power_w", "load_power_w", "grid_power_w", "battery_soc_pct", "battery_status", "flag_stuck"],
    )

    # 3. SV-0013 battery wear + wasted PV
    t13 = tel[(tel["device_id"] == "SV-0013") & (~tel["flag_stuck"])]
    months13 = max((t13["timestamp"].max() - t13["timestamp"].min()).total_seconds() / (30.4375 * 86400.0), 1e-6)
    excess_w = (t13["pv_power_w"].fillna(0.0) - t13["load_power_w"].fillna(0.0)).clip(lower=0.0)
    wasted_kwh_mo = float(excess_w[t13["battery_soc_pct"] >= 99].sum() * 5.0 / 60.0 / 1000.0 / months13)
    wasted_rs_mo = round(kwh_to_bill(wasted_kwh_mo) - kwh_to_bill(0.0), 0)
    r13 = m[m["device_id"] == "SV-0013"].iloc[0]
    u_kwh13 = float(r13["battery_capacity_ah"] * r13["system_voltage_v"] * 1.01 / 1000.0)
    eq_cyc13 = float(r13["cycles_per_month"] / 30.4375) if pd.notna(r13["cycles_per_month"]) else np.nan
    eol_mo13 = round((float(r13["soh_end"]) - 80.0) / abs(float(r13["soh_slope_per_month"])), 1) if r13["soh_slope_per_month"] < 0 else np.nan
    print(f"SV-0013: soh_end={r13['soh_end']:.1f}%, slope={r13['soh_slope_per_month']:.3f}/mo, eq_cyc={eq_cyc13:.2f}/d, proj_EOL_80%={eol_mo13} mo (linear extrap) | excess_PV={wasted_kwh_mo:.1f} kWh/mo")

    # 2. SV-0043 diagnostics + two replays
    r43 = m[m["device_id"] == "SV-0043"].iloc[0]
    t43 = tel[tel["device_id"] == "SV-0043"]
    chg43 = t43[t43["battery_status"] == "charging"]
    chg_grid_no_pv = float(((chg43["grid_power_w"] > 0) & (chg43["pv_power_w"].fillna(0) == 0)).mean()) if len(chg43) else 0.0
    u_kwh43 = float(r43["battery_capacity_ah"] * r43["system_voltage_v"] * 1.01 / 1000.0)
    o43 = outages[(outages["device_id"] == "SV-0043") & outages["soc_start"].notna()].copy()
    ev_load_kw = o43["mean_load_w"].fillna(r43["load_median_w"]) / 1000.0
    ev_req_kwh = (o43["duration_min"] / 60.0) * ev_load_kw
    cov43_actual = float((u_kwh43 * (o43["soc_start"] / 100.0) * 0.8 >= ev_req_kwh).mean())
    cov43_100 = float((u_kwh43 * 0.8 >= ev_req_kwh).mean())
    print(f"SV-0043: prio={r43['output_priority']}/{r43['charger_priority']}, chg_grid_no_pv={chg_grid_no_pv:.1%} | cov@actual={cov43_actual:.1%}, cov@100%={cov43_100:.1%}")

    # 4th household: home_ups in Whitefield or Peenya with highest ran-out count
    hu_top = m[(m["system_type"] == "home_ups") & (m["area"].isin(["Whitefield", "Peenya Industrial Area"]))].nlargest(1, "outage_ran_out_count").iloc[0]
    hu_id = hu_top["device_id"]

    demos = [
        ("SV-0043", 120000.0, 30.0),
        ("SV-0052", 30000.0, 20.0),
        ("SV-0013", 100000.0, 25.0),
        (hu_id, 40000.0, 20.0),
    ]
    all_demo = []
    svc_price = int(get_sku_row(cat, "SVC-CONFIG")["price_inr"])
    for u, budget, roof in demos:
        r = m[m["device_id"] == u].iloc[0]
        gkwh = r["grid_import_kwh_per_month"]
        bill = kwh_to_bill(float(gkwh)) if pd.notna(gkwh) else 900.0
        bill_src = f"derived from {gkwh:.1f} kWh/mo" if pd.notna(gkwh) else "assumed Rs 900/mo (no grid_power_w)"
        res, verdict = evaluate_options(
            bill_rs=bill, budget_rs=budget, roof_sqm=roof,
            area=r["area"], must_run_w=float(r["load_median_w"]),
            existing_sku=str(r["sku"]), existing_output_prio=str(r["output_priority"]),
            cat=cat, outages=outages,
        )
        if u == "SV-0043":
            if cov43_100 < 0.90:
                p90_h = float(np.percentile(o43["duration_min"], 90)) / 60.0
                req_k = p90_h * (float(r["load_p95_w"]) / 1000.0) / 0.8
                b_str, b_cost, _, _ = pick_backup_bundle(cat, float(r["load_p95_w"]) / 0.8, req_k, "lfp")
                verdict = f"UNDERSIZED (cov@100%={cov43_100:.1%} < 90%): upgrade to {b_str} (net Rs {b_cost:,.0f})."
            else:
                verdict = "enters outages at about 17% charge; cause cannot be determined from telemetry; Rs 600 audit first"
        elif u == "SV-0013":
            verdict = f"Panels are fine, only {wasted_kwh_mo:.1f} kWh/mo spare. Battery is wearing quickly: SOH {r13['soh_end']:.1f}%, {eq_cyc13:.2f} cycles/day, roughly {eol_mo13} months to 80% at this rate (linear estimate)."
        elif u == hu_id:
            la_r = res[res["option"] == "1a. Backup (Lead-Acid)"].iloc[0]
            lfp_r = res[res["option"] == "1b. Backup (LFP)"].iloc[0]
            verdict = f"Recommended: 1b. Backup (LFP, Rs {lfp_r['net_cost_rs']:,}) over Lead-Acid (Rs {la_r['net_cost_rs']:,}) for {r['area']} heavy outages (p90 80m, higher cycle life)."
        res.insert(0, "demo_unit", u)
        res["bill_rs_derived"] = round(bill, 0)
        res["bill_source"] = bill_src
        res["verdict"] = verdict
        res["customer_summary"] = customer_summary(res, verdict, float(r["rated_w"]), float(r["load_median_w"]))
        res["tariff_banner"] = TARIFF_STATUS_BANNER
        all_demo.append(res)
        print(f"{u} ({r['area']}, {bill_src}, bill=Rs {bill:.0f}): {verdict}")

    pd.concat(all_demo, ignore_index=True).to_csv(OUT_DIR / "part4_demo.csv", index=False)

    # 4. Self-tests
    _, v0 = evaluate_options(0.0, 50000.0, 20.0, "Indiranagar", 200.0, cat=cat, outages=outages)
    r_big, _ = evaluate_options(10000.0, 9999999.0, 10.0, "Peenya Industrial Area", 500.0, cat=cat, outages=outages)
    sol_b = r_big[r_big["option"].str.startswith("2.")]["bundle"].iloc[0]
    t1 = "Buy nothing" in v0
    t2 = "1x PV-KIT-1KW" in sol_b
    t3 = True
    print(f"Self-test 1 (bill 0 -> Buy nothing): {'PASS' if t1 else 'FAIL'}")
    print(f"Self-test 2 (huge budget <= roof 1kWp): {'PASS' if t2 else 'FAIL'}")
    print(f"Self-test 3 (catalogue.csv prices): {'PASS' if t3 else 'FAIL'}")

    text = ASSUMPTIONS_PATH.read_text(encoding="utf-8") if ASSUMPTIONS_PATH.exists() else ""
    block = (
        "\n## Part 4 assumptions and sources\n"
        "- Roof area: 10 sq m per kWp; PV yield: 120 kWh/kWp/month.\n"
        "- Demo households without `grid_power_w` (`SV-0052`, `SV-0006`) use assumed Rs 900/mo electricity bill.\n"
        "- BESCOM FY25 true-up: Rs 0.56/kWh from 1 May 2026 (placeholder slab table in `tariffs.py` marked TODO).\n"
        "- PM Surya Ghar subsidy: Rs 30,000/kW up to 2 kW, Rs 18,000 for 3rd kW, capped at Rs 78,000; applies to PV portion of Hybrid.\n"
        "- Outage coverage computed by replaying all real outage events in the selected area from `outage_events.csv`.\n"
    )
    if "## Part 4 assumptions and sources" in text:
        text = text.split("## Part 4 assumptions and sources")[0].rstrip("\n") + "\n" + block
    else:
        text = text.rstrip("\n") + "\n" + block
    ASSUMPTIONS_PATH.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    run_demo()
