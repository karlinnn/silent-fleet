"""Suryavolt Fleet Intelligence — Enterprise Energy-Intelligence Platform."""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from options import area_outage_profile, customer_summary, evaluate_options, load_catalogue
from tariffs import TARIFF_STATUS_BANNER, bill_to_kwh

st.set_page_config(
    page_title="Suryavolt Fleet Intelligence",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- Enterprise Light Theme CSS ---
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        color: #172B3A;
    }
    .stApp {
        background-color: #F4F6F8;
    }
    [data-testid="stSidebar"] {
        background-color: #FFFFFF;
        border-right: 1px solid #E2E8EE;
    }
    .sv-header {
        background-color: #FFFFFF;
        border: 1px solid #E2E8EE;
        border-radius: 6px;
        padding: 20px 24px;
        margin-bottom: 20px;
    }
    .sv-title {
        font-size: 22px;
        font-weight: 700;
        color: #172B3A;
        margin: 0 0 4px 0;
    }
    .sv-subtitle {
        font-size: 13px;
        color: #64748B;
        margin: 0;
    }
    .sv-kpi {
        background-color: #FFFFFF;
        border: 1px solid #E2E8EE;
        border-radius: 6px;
        padding: 16px 20px;
    }
    .sv-kpi-label {
        font-size: 11px;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #64748B;
        margin-bottom: 6px;
    }
    .sv-kpi-val {
        font-size: 24px;
        font-weight: 700;
        color: #172B3A;
    }
    .sv-card {
        background-color: #FFFFFF;
        border: 1px solid #E2E8EE;
        border-radius: 6px;
        padding: 20px;
        margin-bottom: 16px;
    }
    .sv-badge-crit {
        display: inline-block;
        padding: 2px 8px;
        border-radius: 4px;
        font-size: 11px;
        font-weight: 600;
        background-color: #FDF2F2;
        color: #C65353;
        border: 1px solid #F5D0D0;
    }
    .sv-badge-warn {
        display: inline-block;
        padding: 2px 8px;
        border-radius: 4px;
        font-size: 11px;
        font-weight: 600;
        background-color: #FEF9EC;
        color: #D69A32;
        border: 1px solid #F7E4B4;
    }
    .sv-badge-ok {
        display: inline-block;
        padding: 2px 8px;
        border-radius: 4px;
        font-size: 11px;
        font-weight: 600;
        background-color: #EEF7F5;
        color: #238B78;
        border: 1px solid #C5E4DE;
    }
    .stButton > button {
        background-color: #238B78;
        color: #FFFFFF;
        border: none;
        border-radius: 4px;
        font-weight: 500;
    }
    .stButton > button:hover {
        background-color: #1C7061;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_data():
    cat = load_catalogue()
    outages = pd.read_csv("data/clean/outage_events.csv")
    devices = pd.read_csv("data/clean/devices_clean.csv")
    call_list = pd.read_csv("outputs/tables/call_list.csv")
    watch_list = pd.read_csv("outputs/tables/watch_list.csv")
    all_status = pd.read_csv("outputs/tables/all_units_status.csv")
    area_rank = pd.read_csv("outputs/tables/area_ranking.csv")
    field_guide = pd.read_csv("outputs/tables/field_guide.csv")
    return cat, outages, devices, call_list, watch_list, all_status, area_rank, field_guide


cat, outages, devices, call_list, watch_list, all_status, area_rank, field_guide = load_data()

# --- Sidebar Navigation ---
with st.sidebar:
    st.markdown("### SURYAVOLT")
    st.caption("Fleet Operations & Commercial Intelligence")
    st.divider()
    section = st.radio(
        "Navigation",
        ["Who to call", "Where to go", "What to say", "Field guide"],
        label_visibility="collapsed",
    )
    st.divider()
    st.caption(f"Fleet: {len(devices)} active units | 12 Bengaluru areas")


def kpi_card(label: str, value: str) -> None:
    st.markdown(
        f'<div class="sv-kpi"><div class="sv-kpi-label">{label}</div><div class="sv-kpi-val">{value}</div></div>',
        unsafe_allow_html=True,
    )


# ==============================================================================
# 1. WHO TO CALL
# ==============================================================================
if section == "Who to call":
    st.markdown(
        '<div class="sv-header"><div class="sv-title">Who to call</div>'
        '<div class="sv-subtitle">Prioritised intervention queue, sensor watch list, and unit-level action scripts.</div></div>',
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        kpi_card("Call Now", str((all_status["status"] == "CALL_NOW").sum()))
    with c2:
        kpi_card("Settings Fix", str((all_status["status"] == "SETTINGS_FIX").sum()))
    with c3:
        kpi_card("Wi-Fi Check", str((all_status["status"] == "WIFI_CHECK").sum()))
    with c4:
        kpi_card("Healthy / Upsell", str(((all_status["status"] == "HEALTHY") | (all_status["status"] == "UPSELL_LEAD")).sum()))

    st.markdown("<br>", unsafe_allow_html=True)
    left, right = st.columns([1.4, 1])

    with left:
        st.markdown('<div class="sv-card"><strong>Priority Intervention Queue (Top 20)</strong></div>', unsafe_allow_html=True)
        st.dataframe(
            call_list[["priority", "device_id", "area", "system_type", "call_type", "evidence"]],
            use_container_width=True,
            hide_index=True,
        )

    with right:
        st.markdown('<div class="sv-card"><strong>Customer Detail & Script</strong></div>', unsafe_allow_html=True)
        sel_unit = st.selectbox("Select unit", call_list["device_id"].tolist())
        row = call_list[call_list["device_id"] == sel_unit].iloc[0]
        badge = "sv-badge-crit" if row["call_type"] in ("RAN_OUT", "BATTERY_HEALTH") else "sv-badge-warn"
        st.markdown(f'<span class="{badge}">{row["call_type"]}</span> &nbsp; <strong>{row["device_id"]}</strong> ({row["area"]})', unsafe_allow_html=True)
        st.markdown(f"**System:** `{row['system_type']}`")
        st.markdown(f"**Evidence:** {row['evidence']}")
        st.markdown(f"**Recommended Action:** {row['recommended_action']}")
        st.info(row["script"])

    with st.expander("Battery Watch List (Stuck-SOC > 24h, not swapped)"):
        st.dataframe(watch_list, use_container_width=True, hide_index=True)


# ==============================================================================
# 2. WHERE TO GO
# ==============================================================================
elif section == "Where to go":
    st.markdown(
        '<div class="sv-header"><div class="sv-title">Where to go</div>'
        '<div class="sv-subtitle">Area-level outage demand, solar yield, and voltage-matched hardware bundles.</div></div>',
        unsafe_allow_html=True,
    )

    area_coords = devices.dropna(subset=["lat", "lon"]).groupby("area", as_index=False).agg(lat=("lat", "mean"), lon=("lon", "mean"))
    map_df = area_rank.merge(area_coords, on="area", how="inner")

    col_m, col_c = st.columns([1.3, 1])
    with col_m:
        fig_map = px.scatter_map(
            map_df,
            lat="lat",
            lon="lon",
            size="backup_score",
            color="target_segment",
            hover_name="area",
            hover_data=["n_units", "outage_hours_per_unit_yr", "median_load_w", "recommended_sku"],
            center={"lat": 12.97, "lon": 77.59},
            zoom=10,
            height=430,
            title="Bengaluru Outage Demand by Area",
        )
        fig_map.update_layout(map_style="carto-positron", margin=dict(l=0, r=0, t=36, b=0), paper_bgcolor="#FFFFFF")
        st.plotly_chart(fig_map, use_container_width=True)

    with col_c:
        fig_bar = px.bar(
            area_rank.sort_values("outage_kwh_per_unit_yr", ascending=True),
            x="outage_kwh_per_unit_yr",
            y="area",
            orientation="h",
            color_discrete_sequence=["#238B78"],
            height=430,
            title="Backup Demand (kWh lost / unit / yr)",
            labels={"outage_kwh_per_unit_yr": "Outage kWh / unit / yr", "area": ""},
        )
        fig_bar.update_layout(plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF", xaxis=dict(gridcolor="#E2E8EE"), margin=dict(l=0, r=10, t=36, b=0))
        st.plotly_chart(fig_bar, use_container_width=True)

    st.markdown('<div class="sv-card"><strong>Area Ranking & Voltage-Matched Bundles</strong></div>', unsafe_allow_html=True)
    st.dataframe(
        area_rank[["backup_rank", "area", "n_units", "outage_hours_per_unit_yr", "median_load_w", "bundle_cheapest_leadacid", "bundle_lfp", "why_this_bundle_recommended"]],
        use_container_width=True,
        hide_index=True,
    )


# ==============================================================================
# 3. WHAT TO SAY
# ==============================================================================
elif section == "What to say":
    st.markdown(
        '<div class="sv-header"><div class="sv-title">What to say</div>'
        '<div class="sv-subtitle">Household sizing, real outage-event replay, and transparent financial ROI.</div></div>',
        unsafe_allow_html=True,
    )
    st.warning(TARIFF_STATUS_BANNER)

    default_area = area_rank["area"].iloc[0] if len(area_rank) else sorted(outages["area"].unique().tolist())[0]
    areas = sorted(outages["area"].unique().tolist())
    skus = ["None"] + sorted(cat["sku"].tolist())

    c1, c2, c3 = st.columns(3)
    with c1:
        bill_rs = st.number_input("Monthly electricity bill (Rs)", min_value=0, value=3000, step=100)
        budget_rs = st.number_input("Budget (Rs)", min_value=0, value=80000, step=5000)
    with c2:
        roof_sqm = st.number_input("Roof area (sq m)", min_value=0.0, value=25.0, step=5.0)
        area = st.selectbox("Area", areas, index=areas.index(default_area) if default_area in areas else 0)
    with c3:
        existing_sku = st.selectbox("Existing equipment", skus)

    st.markdown("**Must-run loads**")
    DEFAULT_LOADS = [
        ("Fans", 75, True), ("Lights", 40, True), ("TV", 100, True),
        ("Router", 15, True), ("Fridge", 150, False), ("Laptop", 65, True),
        ("Mixer", 500, False), ("1 AC", 1500, False), ("2 ACs", 3000, False),
    ]
    must_run_w = 0.0
    lcols = st.columns(3)
    for i, (name, w, chk) in enumerate(DEFAULT_LOADS):
        with lcols[i % 3]:
            if st.checkbox(f"{name} ({w}W)", value=chk, key=f"chk_{name}"):
                must_run_w += st.number_input(f"{name} W", min_value=0, value=w, key=f"w_{name}")

    prof = area_outage_profile(area, outages)
    k1, k2, k3 = st.columns(3)
    with k1:
        kpi_card("Est. Monthly Usage", f"{bill_to_kwh(bill_rs):.0f} kWh")
    with k2:
        kpi_card(f"{area} Outages", f"{prof['events_per_yr']} / yr")
    with k3:
        kpi_card("P90 Outage Duration", f"{prof['p90_min']:.0f} min")

    res, verdict = evaluate_options(
        bill_rs=bill_rs, budget_rs=budget_rs, roof_sqm=roof_sqm,
        area=area, must_run_w=must_run_w, existing_sku=existing_sku,
        cat=cat, outages=outages,
    )
    st.markdown("<br>", unsafe_allow_html=True)
    st.success(f"**Recommended Verdict:** {verdict}")
    st.dataframe(res, use_container_width=True, hide_index=True)


# ==============================================================================
# 4. FIELD GUIDE
# ==============================================================================
else:
    st.markdown(
        '<div class="sv-header"><div class="sv-title">Field guide</div>'
        '<div class="sv-subtitle">Telemetry schema, fleet-derived p5/p50/p95 ranges, and undocumented firmware behaviours.</div></div>',
        unsafe_allow_html=True,
    )
    st.dataframe(field_guide, use_container_width=True, hide_index=True)
