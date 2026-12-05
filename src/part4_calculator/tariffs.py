"""BESCOM tariff constants, PM Surya Ghar subsidy, and bill <-> kWh conversion."""

TARIFF_STATUS_BANNER = "TARIFF NOT VERIFIED — placeholder BESCOM slabs in use; update tariffs.py before customer quotes."

# TODO: Paste official BESCOM LT-2(a) slab table values here if different.
# DRAFT_UNVERIFIED | Source: BESCOM / KERC Tariff Order | Date: 2026-05-01
BESCOM_SLABS = [
    (100, 4.75),   # 0-100 units: Rs 4.75/kWh (DRAFT_UNVERIFIED)
    (200, 6.50),   # 101-200 units: Rs 6.50/kWh (DRAFT_UNVERIFIED)
    (float("inf"), 7.80),  # >200 units: Rs 7.80/kWh (DRAFT_UNVERIFIED)
]

# DRAFT_UNVERIFIED | Source: BESCOM / KERC Tariff Order | Date: 2026-05-01
FIXED_CHARGE_PER_KW_RS = 120.0  # Rs/kW/month (DRAFT_UNVERIFIED)
# DRAFT_UNVERIFIED | Source: BESCOM / KERC Tariff Order | Date: 2026-05-01
ELECTRICITY_DUTY_PCT = 0.09     # 9% on energy charges (DRAFT_UNVERIFIED)

# Source: BESCOM FY25 True-Up Order (effective 1 May 2026) | Date: 2026-05-01
FY25_TRUEUP_RS_PER_KWH = 0.56

# DRAFT_UNVERIFIED | Source: BESCOM Net Metering / KERC Solar Rooftop Guidelines | Date: 2026-05-01
NET_METERING_EXPORT_RS_PER_KWH = 0.0

# DRAFT_UNVERIFIED | Source: Karnataka Gruha Jyothi Scheme (default OFF) | Date: 2026-05-01
GRUHA_JYOTHI_ENABLED = False
GRUHA_JYOTHI_FREE_KWH = 200.0

# Source: PM Surya Ghar: Muft Bijli Yojana (MNRE, pmsuryaghar.gov.in) | Date: 2024-02-29
def pm_surya_ghar_subsidy(kwp: float) -> float:
    """Rs 30,000/kW up to 2 kW, Rs 18,000 for 3rd kW, capped at Rs 78,000 at 3 kW."""
    if kwp <= 0:
        return 0.0
    if kwp <= 2.0:
        return 30000.0 * kwp
    if kwp <= 3.0:
        return 60000.0 + 18000.0 * (kwp - 2.0)
    return 78000.0


def kwh_to_bill(kwh: float, sanctioned_kw: float = 2.0) -> float:
    """Compute monthly electricity bill (Rs) from kWh."""
    if kwh <= 0:
        return FIXED_CHARGE_PER_KW_RS * sanctioned_kw
    rem = kwh
    prev = 0.0
    energy_rs = 0.0
    for limit, rate in BESCOM_SLABS:
        span = min(rem, limit - prev)
        if span > 0:
            energy_rs += span * rate
            rem -= span
        prev = limit
        if rem <= 0:
            break
    trueup = kwh * FY25_TRUEUP_RS_PER_KWH
    duty = energy_rs * ELECTRICITY_DUTY_PCT
    fixed = FIXED_CHARGE_PER_KW_RS * sanctioned_kw
    return round(energy_rs + trueup + duty + fixed, 2)


def bill_to_kwh(bill_rs: float, sanctioned_kw: float = 2.0) -> float:
    """Invert kwh_to_bill via binary search."""
    if bill_rs <= FIXED_CHARGE_PER_KW_RS * sanctioned_kw:
        return 0.0
    lo, hi = 0.0, 5000.0
    for _ in range(40):
        mid = (lo + hi) / 2.0
        if kwh_to_bill(mid, sanctioned_kw) < bill_rs:
            lo = mid
        else:
            hi = mid
    return round((lo + hi) / 2.0, 1)
