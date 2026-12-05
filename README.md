# Silent Fleet: from silent telemetry to calls, areas and honest advice

Hackathon project (Inferworks, 5 hours). Suryavolt Power Systems is a fictional home power-backup company whose connected units have been sending data nobody uses. The COO asked three questions:

1. Which customers are about to have a bad experience, so we can call them first?
2. Where in Bengaluru should we sell, what should we sell there, and why?
3. What do we say when a customer asks "So what should I buy?" (honest about their money, not ours)?

This repo answers all three with rules, statistics and a transparent calculator. It deliberately avoids black-box prediction (see "What we did not do").

## Key findings

| Question | Finding | Source file |
|---|---|---|
| Who to call | 19 CALL_NOW, 6 SETTINGS_FIX, 5 WIFI_CHECK, 23 HEALTHY, 1 UPSELL_LEAD (54 units) | `outputs/tables/all_units_status.csv` |
| Why batteries age early | Cycles per month vs battery health: Spearman -0.92 (n=25). Outage hours +0.10, overload -0.07. Consistent with daily deep cycling, not outages, driving early wear. | `data/clean/unit_features.csv` |
| Early warning | 4 batteries were replaced during the year; 3 showed high cell imbalance (+13 to +46 mV above fleet) beforehand | `outputs/tables/` |
| Hybrids run low | Hybrids enter outages at a median 20 to 68% charge in Peenya and Whitefield, against 97 to 99% for UPS units | `data/clean/outage_events.csv` |
| Silent units | 5,706 data gaps are Wi-Fi or module problems, not power cuts | `data/clean/gap_events.csv` |
| Where to sell | Bengaluru is three outage markets: heavy (Peenya, Whitefield), middle (5 areas), light (5 areas). Median outage ranges from 5 to 30 minutes. | `outputs/tables/area_ranking.csv` |
| What to buy | Sometimes "buy nothing" or a Rs 600 settings audit. Backup options show cost per outage-hour, not an invented payback. | `outputs/tables/part4_demo.csv` |

Area numbers are estimates: only 3 to 7 units per area.

## Repository structure

```
data/raw/            original files (not committed)
data/clean/          cleaned telemetry, outage events, gap events, unit features
src/
  clean.py           cleaning and 1.x to 2.x conversion
  outages.py         outage and gap detection
  features.py        54 units x 45 features
  stage3b.py, stage4a.py   analysis stages
  part1_fieldguide.py
  part2_risk.py
  part3_areas.py
  part4_calculator/
    tariffs.py       tariff and subsidy constants (with sources)
    options.py       sizing and option evaluation (pure functions)
    app.py           Streamlit app (four tabs)
outputs/tables/      field_guide, call_list, all_units_status, area_ranking, part4_demo
outputs/slides/      the five-slide PDF
ASSUMPTIONS.md       every assumption and rule, with counts
```

## How to run

```bash
pip install -r requirements.txt
# put silent_fleet_data contents in data/raw/ (devices.csv, catalogue.csv, telemetry/)
python src/clean.py
python src/outages.py
python src/features.py
python src/stage3b.py
python src/stage4a.py
python src/part1_fieldguide.py
python src/part2_risk.py
python src/part3_areas.py
python src/part4_calculator/options.py
streamlit run src/part4_calculator/app.py
```

Run the scripts from the repo root; paths are relative.

## Method

**Part 1, data engineering and field guide.** 54 units (25 home UPS, 25 solar hybrid, 4 grid-tie), 12 areas, 12 months of 5-minute readings. 12 units on the older 1.x gateway exist only as CSVs and were converted: epoch UTC to IST, unit id SV0020 to SV-0020, temperature F to C, battery current sign flipped (2.x: positive = discharging), error numbers 0 to 6 mapped to E00 to E06, anything else kept as UNKNOWN. Cleaning removed 240 rows dated 2000-01-01 and 7,394 duplicates (5,650,471 rows remain). Sentinels (SOC 255, temperature -40) were set to missing: 86 SOC and 113 temperature values. 24,397 frozen-SOC rows (9 units) were flagged and excluded from SOC-based features.

**Part 2, call list.** An outage is grid voltage below 100 V (6,628 events). Gaps with no readings are classified as device offline, area power cut or unclear; a missing reading is never treated as an outage. Battery swaps were detected by a cycle-count drop plus a health jump (4 found, post-swap values used). Rules and statistics decide the status of each unit. Isolation Forest is a cross-check only: it flagged 4 units per device type, nearly all inside the rules' top 10. Wording is "consistent with", never "caused by".

**Part 3, areas.** `backup_score` = outage hours per unit per year x median load (kW). K-Means (k=3) cross-checks the three tiers. Area type (Commercial, Residential) does not predict outages. Bundles are voltage-matched and priced from `catalogue.csv`.

**Part 4, "So what should I buy?"** Deterministic arithmetic, no ML. Inverter rated_w >= must-run peak / 0.8; battery usable kWh x 0.8 >= p90 outage hours x must-run kW; solar sized by roof (10 sq m per kWp), the inverter's `max_pv_wp` limit and the bill. Outage coverage is a replay of the area's real outage events, not an average. Backup-only options save nothing on the bill, so they show cost per outage-hour covered instead of a payback. Budget is checked against upfront cost.

Demo households: SV-0052 (Indiranagar UPS: buy nothing), SV-0043 (Peenya hybrid: Rs 600 settings audit first), SV-0013 (Kadugodi hybrid: panels fine, battery ageing), SV-0006 (old 1.x UPS in Peenya).

## Assumptions and sources

- Prices come only from `data/raw/catalogue.csv` and are asserted in code.
- BESCOM FY25 true-up Rs 0.56 per unit from 1 May 2026 (news reports on the KERC order, accessed 5 Dec 2026).
- PM Surya Ghar subsidy: Rs 30,000 per kW up to 2 kW, Rs 18,000 for the 3rd kW, capped at Rs 78,000 (PIB, Business Today 28 Jul 2026). Assumed paid after installation and to apply to panels only. Verify before quoting.
- **Tariff slabs are NOT verified.** The calculator shows a "TARIFF NOT VERIFIED" banner. Monthly kWh figures come from telemetry; rupee bills are indicative only.
- Monthly bills for UPS households (SV-0052, SV-0006) are assumed at Rs 900.
- Existing battery usable kWh = nominal x 0.8 (lead-acid) or x 1.01 (LFP).
- Full list: `ASSUMPTIONS.md`.

## What we did not do, and why

- No supervised failure model: only 4 battery swaps, all hybrids, no verified labels.
- No chemistry comparison: chemistry is confounded with device type.
- No health analysis for UPS units: health data exists only for the 25 LFP units.
- No citywide demand claims: 3 to 7 units per area.
- No heat story: about 1 C separates the best and worst batteries.
- Codes 17 and 33 are unknown and kept as UNKNOWN.
- The link between frozen SOC and battery swaps is a pattern (3 of 4 units), not proof.
- The cause of SV-0043's low starting charge cannot be determined from telemetry.

## Tech stack

Python, pandas, PyArrow, scikit-learn (Isolation Forest, K-Means), SciPy, Plotly, Streamlit.

Suryavolt Power Systems, its staff and its customers are fictional.
'@ | Set-Content -Path README.md -Encoding utf8

@'
data/raw/
*.parquet
__pycache__/
.venv/
