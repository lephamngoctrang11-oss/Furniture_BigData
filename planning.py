from __future__ import annotations

from datetime import timedelta


def purchase_scenario(forecast, observed_through, lead_days, on_hand, inbound):
    """Estimate demand through the lead time by prorating each weekly total."""
    first_day = observed_through + timedelta(days=1)
    last_day = observed_through + timedelta(days=lead_days)
    demand = 0.0
    covered_days = 0
    for row in forecast.itertuples():
        start = row.week.date()
        end = start + timedelta(days=6)
        overlap = max(0, (min(last_day, end) - max(first_day, start)).days + 1)
        covered_days += overlap
        demand += overlap * row.prediction / 7
    return {
        "covered_days": covered_days,
        "estimated_demand": demand,
        "net_shortfall": max(0.0, demand - on_hand - inbound) if covered_days == lead_days else None,
    }
