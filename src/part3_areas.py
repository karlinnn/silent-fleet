"""Stage 5B / Part 3: Area-level demand scoring, K-Means clustering, and right-sizing."""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

CLEAN_DIR = Path("data/clean")
RAW_DIR = Path("data/raw")
OUT_DIR = Path("outputs/tables")
ASSUMPTIONS_PATH = Path("ASSUMPTIONS.md")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(CLEAN_DIR / "telemetry_clean.parquet", columns=["device_id", "grid_voltage_v", "fault_code"])
    dev = pd.read_csv(CLEAN_DIR / "devices_clean.csv")
    uf = pd.read_csv(CLEAN_DIR / "unit_features.csv")
    outages = pd.read_csv(CLEAN_DIR / "outage_events.csv")
    cat = pd.read_csv(RAW_DIR / "catalogue.csv")

    # Merge area_type & sku into uf
    uf = uf.merge(dev[["device_id", "sku", "load_vs_rated"]], on="device_id", how="left")

    # Evening share of outage-minutes (17:00 <= hour_of_day_start < 22:00)
    outages["is_evening"] = (outages["hour_of_day_start"] >= 17) & (outages["hour_of_day_start"] < 22)
    outages["ev_min"] = np.where(outages["is_evening"], outages["duration_min"], 0.0)
    outages["lost_kwh"] = outages["mean_load_w"].fillna(0.0) * (outages["duration_min"] / 60.0) / 1000.0

    area_out = outages.groupby("area").agg(
        total_out_min=("duration_min", "sum"),
        ev_out_min=("ev_min", "sum"),
        median_outage_min=("duration_min", "median"),
        p90_outage_min=("duration_min", lambda s: np.percentile(s, 90)),
        median_load_w=("mean_load_w", "median"),
        total_lost_kwh=("lost_kwh", "sum"),
    )
    area_out["evening_share"] = (area_out["ev_out_min"] / area_out["total_out_min"]).round(3)

    # Ran-out rate excluding grid_tie_solar
    out_ng = outages.merge(dev[["device_id", "system_type"]], on="device_id", how="left")
    out_ng = out_ng[out_ng["system_type"] != "grid_tie_solar"]
    ro_area = out_ng.groupby("area")["runout_flag"].mean().rename("ran_out_rate")

    # Sags & E05 per unit by area
    df_a = df.merge(dev[["device_id", "area"]], on="device_id", how="left")
    df_a["is_sag"] = (df_a["grid_voltage_v"] >= 100) & (df_a["grid_voltage_v"] < 200)
    df_a["is_e05"] = df_a["fault_code"] == "E05"
    sag_a = df_a.groupby("area").agg(sags=("is_sag", "sum"), e05=("is_e05", "sum"))

    # Unit-level medians per area
    area_uf = uf.groupby("area").agg(
        n_units=("device_id", "size"),
        area_type=("area_type", "first"),
        outage_hours_per_unit_yr=("outage_hours_per_year", "median"),
        outage_events_per_unit_yr=("outage_events_per_year", "median"),
        share_overloaded=("load_vs_rated", lambda s: (s > 1.2).mean()),
        sku_mix=("sku", lambda s: ", ".join(f"{k}:{v}" for k, v in s.value_counts().items())),
    )

    sol = uf[uf["system_type"].isin(["solar_hybrid", "grid_tie_solar"])].copy()
    sol["pv_yield_yr"] = sol["pv_kwh_per_kwp_per_month"] * 12.0
    pv_area = sol.groupby("area").agg(
        n_solar=("device_id", "size"),
        pv_yield=("pv_yield_yr", "median"),
        grid_kwh_per_month=("grid_import_kwh_per_month", "median"),
    )
    p95_load_area = uf.groupby("area")["load_p95_w"].median().rename("med_unit_p95_load_w")

    ar = area_uf.join(area_out[["median_outage_min", "p90_outage_min", "median_load_w", "evening_share", "total_lost_kwh"]]).join(ro_area).join(sag_a).join(pv_area).join(p95_load_area)
    ar["outage_load_kwh_per_unit_yr"] = (ar["total_lost_kwh"] / ar["n_units"]).round(1)
    ar["sags_per_unit"] = (ar["sags"] / ar["n_units"]).round(1)
    ar["e05_per_unit"] = (ar["e05"] / ar["n_units"]).round(1)

    # Backup score = outage_kwh_per_unit_yr = outage_hours_per_unit_yr * median_load_kw
    ar["outage_kwh_per_unit_yr"] = (ar["outage_hours_per_unit_yr"] * (ar["median_load_w"] / 1000.0)).round(2)
    ar["backup_score"] = ar["outage_kwh_per_unit_yr"]
    ar["backup_rank"] = ar["backup_score"].rank(ascending=False, method="min").astype(int)
    ar["solar_score_est"] = (
        ar["pv_yield"].fillna(ar["pv_yield"].median()).rank(pct=True)
        + ar["grid_kwh_per_month"].fillna(ar["grid_kwh_per_month"].median()).rank(pct=True)
    ).round(4)
    ar["solar_rank"] = ar["solar_score_est"].rank(ascending=False, method="min").astype(int)
    ar["rank"] = ar["backup_rank"]

    # K-Means (k=3)
    km_cols = ["outage_hours_per_unit_yr", "median_outage_min", "median_load_w", "pv_yield", "sags_per_unit"]
    X_km = StandardScaler().fit_transform(ar[km_cols].fillna(ar[km_cols].median()))
    ar["kmeans_cluster"] = KMeans(n_clusters=3, random_state=42, n_init=10).fit_predict(X_km)

    # Right-sizing per household with voltage-matched & chemistry-matched battery_count
    ar["req_power_w"] = (ar["med_unit_p95_load_w"] / 0.8).round(0)
    ar["required_kwh"] = ((ar["p90_outage_min"] / 60.0) * (ar["med_unit_p95_load_w"] / 1000.0) / 0.8).round(2)
    cat_inv = cat[cat["category"].isin(["home_ups", "solar_hybrid"])].sort_values("rated_w")
    cat_bat = cat[cat["usable_kwh"].notna()].sort_values("usable_kwh")

    recs, costs, bat_cnts, bat_kwhs, targets, whys = [], [], [], [], [], []
    la_bundles, lfp_bundles, bundle_whys = [], [], []
    for area_name, r in ar.iterrows():
        inv_pool = cat_inv[cat_inv["rated_w"] >= r["req_power_w"]]
        inv = inv_pool.iloc[0] if len(inv_pool) else cat_inv.iloc[-1]
        is_helios = str(inv["sku"]).startswith("HELIOS")
        bat_pool = cat_bat[cat_bat["sku"].str.contains("LFP", case=False, na=False)] if is_helios else cat_bat
        v_match = bat_pool[inv["system_voltage_v"] % bat_pool["system_voltage_v"] == 0]
        if v_match.empty:
            v_match = bat_pool

        best_bat, best_cnt, best_cost = None, 1, float("inf")
        best_la, best_la_cost = "N/A", float("inf")
        best_lfp, best_lfp_cost = "N/A", float("inf")
        for _, b in v_match.iterrows():
            cnt = int(np.ceil(inv["system_voltage_v"] / b["system_voltage_v"]))
            while cnt * b["usable_kwh"] < r["required_kwh"]:
                cnt += 1
            cost = float(inv["price_inr"] + cnt * b["price_inr"])
            b_str = f"{inv['sku']} + {cnt}x {b['sku']} (INR {int(cost):,})"
            if "LFP" in str(b["sku"]).upper():
                if cost < best_lfp_cost:
                    best_lfp_cost, best_lfp = cost, b_str
            else:
                if cost < best_la_cost:
                    best_la_cost, best_la = b_str, b_str
            if cost < best_cost:
                best_cost, best_bat, best_cnt = cost, b, cnt

        la_bundles.append(best_la)
        lfp_bundles.append(best_lfp)
        cheaper = "lead-acid" if best_la_cost < best_lfp_cost else "LFP"
        bundle_whys.append(f"{cheaper} is cheaper for {r['required_kwh']:.2f} kWh @ {inv['system_voltage_v']:.0f}V")
        recs.append(f"{inv['sku']} + {best_cnt}x {best_bat['sku']}")
        costs.append(int(best_cost))
        bat_cnts.append(best_cnt)
        bat_kwhs.append(round(best_cnt * float(best_bat["usable_kwh"]), 2))
        if r["outage_hours_per_unit_yr"] >= 80:
            tgt = "solar_hybrid + LFP"
        elif r["outage_hours_per_unit_yr"] >= 30:
            tgt = "home_ups / hybrid"
        else:
            tgt = "service_plan / UPS"
        targets.append(tgt)
        whys.append(
            f"{r['outage_hours_per_unit_yr']:.1f}h/yr outages, {r['median_load_w']:.0f}W median load, "
            f"p90={r['p90_outage_min']:.0f}m (req {r['required_kwh']:.2f} kWh), ran_out={r['ran_out_rate']:.1%}."
        )

    ar["recommended_sku"] = recs
    ar["battery_count"] = bat_cnts
    ar["bundle_usable_kwh"] = bat_kwhs
    ar["bundle_cost_inr"] = costs
    ar["bundle_cheapest_leadacid"] = la_bundles
    ar["bundle_lfp"] = lfp_bundles
    ar["why_this_bundle_recommended"] = bundle_whys
    ar["target_segment"] = targets
    ar["why"] = whys

    ar_sorted = ar.sort_values("rank").reset_index()
    ar_sorted.to_csv(OUT_DIR / "area_ranking.csv", index=False)

    print("=== PART 3: Area Ranking (12 areas) ===")
    cols_show = ["backup_rank", "area", "n_units", "bundle_cheapest_leadacid", "bundle_lfp", "why_this_bundle_recommended"]
    print(ar_sorted[cols_show].round(2).to_string(index=False))

    print("\n=== One-line recommendations ===")
    print(ar_sorted[["rank", "area", "recommended_sku", "target_segment", "why"]].to_string(index=False))

    # Log to ASSUMPTIONS.md
    text = ASSUMPTIONS_PATH.read_text(encoding="utf-8") if ASSUMPTIONS_PATH.exists() else ""
    block = (
        "\n## Part 3 assumptions\n"
        "- `backup_score = rank(outage_hours_per_unit_yr) + rank(median_load_w)`; `solar_score = rank(pv_yield) + rank(grid_kwh_per_month)`.\n"
        "- Household right-sizing: `req_power_w = med_unit_p95_load_w / 0.8`, `required_kwh = (p90_outage_min / 60) * (med_unit_p95_load_w / 1000) / 0.8`.\n"
        "- Area sample sizes are small (`n_units` = 3 to 7 per area).\n"
    )
    if "## Part 3 assumptions" in text:
        text = text.split("## Part 3 assumptions")[0].rstrip("\n") + "\n" + block
    else:
        text = text.rstrip("\n") + "\n" + block
    ASSUMPTIONS_PATH.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
