import re, pandas as pd

# ---------- 1. lead-acid bundles for 24V areas ----------
cat = pd.read_csv("data/raw/catalogue.csv").set_index("sku")["price_inr"]
ar = pd.read_csv("outputs/tables/area_ranking.csv")
def fill(row):
    la = row["bundle_cheapest_leadacid"]
    if pd.notna(la) and str(la).strip() not in ("", "None", "N/A", "nan"):
        return la
    lfp = str(row["bundle_lfp"])
    m = re.match(r"\s*([A-Z0-9\-]+)\s*\+", lfp)
    if not m or m.group(1) not in cat.index:
        return la
    inv = m.group(1)
    volt = re.search(r"BAT-LFP-(\d+)", lfp)
    v = int(volt.group(1)) if volt else 12
    n = max(1, v // 12)                       # 12V tubs in series
    price = int(cat[inv] + n * cat["BAT-TUB-100"])
    return f"{inv} + {n}x BAT-TUB-100 (INR {price:,})"
ar["bundle_cheapest_leadacid"] = ar.apply(fill, axis=1)
ar.to_csv("outputs/tables/area_ranking.csv", index=False)
print(ar[["area", "bundle_cheapest_leadacid", "bundle_lfp"]].to_string(index=False))

# ---------- 2. plain-language scripts in call_list.csv ----------
cl = pd.read_csv("outputs/tables/call_list.csv")
SWAPPED = {"SV-0004", "SV-0035", "SV-0037", "SV-0054"}
SAFE = ("a quick call about how the battery is used each day, then a Rs 600 "
        "settings audit (SVC-CONFIG)")
subs = [
    (r"SOH_slope=(-?[\d.]+)/mo", lambda m: f"battery health falling about {abs(float(m.group(1))):.2f} points a month"),
    (r"eq_cyc=([\d.]+)/d", lambda m: f"about {float(m.group(1)):.1f} full charge cycles a day"),
    (r"ran_out=(\d+)", lambda m: f"ran out of power {m.group(1)} times during cuts"),
    (r"prio=solar_first/solar_only", lambda m: "set to use solar first and charge from solar only"),
    (r"prio=(\w+)/(\w+)", lambda m: f"set to {m.group(1).replace('_',' ')} / charge {m.group(2).replace('_',' ')}"),
]
batt = r"(a ran out check and )?(considering )?LithiumCore 48V 100Ah \(LFP\)\s*\(BAT-LFP-48-100,\s*INR 98,000\)"
txt_cols = [c for c in cl.columns if not pd.api.types.is_numeric_dtype(cl[c]) and not pd.api.types.is_bool_dtype(cl[c])]
for i, r in cl.iterrows():
    for c in txt_cols:
        v = r[c]
        if not isinstance(v, str):
            continue
        for pat, fn in subs:
            v = re.sub(pat, fn, v)
        v = re.sub(batt, SAFE, v)
        v = v.replace("BAT-LFP-48-100", "SVC-CONFIG")
        if r["device_id"] in SWAPPED and re.search(r"battery|LFP|LithiumCore", v, re.I) and c.lower() in ("script", "recommended_action", "action"):
            v = SAFE[0].upper() + SAFE[1:] if c.lower() != "script" else \
                f"Hi, your battery was already replaced, so we would like to understand how it is used each day. We suggest {SAFE}."
        cl.at[i, c] = v
cl.to_csv("outputs/tables/call_list.csv", index=False)
print(cl[cl.device_id == "SV-0054"].T.to_string())
