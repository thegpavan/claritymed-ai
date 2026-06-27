"""
hospital_recommender.py — Filters and ranks hospitals by module and risk level.
For HIGH/CRITICAL risk, prioritizes larger/specialized hospitals.
"""

from database.db import get_hospitals


def recommend_hospitals(module: str, risk: str = 'LOW', limit: int = 3) -> list:
    """
    Returns ranked list of hospital dicts for the given module.

    For HIGH / CRITICAL risk, hospitals are sorted so specialized centers appear first.
    For LOW / MEDIUM risk, standard ordering from DB is used.

    Args:
        module:  'skin' | 'oral' | 'eye'
        risk:    'LOW' | 'MEDIUM' | 'HIGH' | 'CRITICAL'
        limit:   max number of hospitals to return

    Returns:
        list of dicts: {name, city, state, department, phone}
    """
    hospitals = get_hospitals(module)

    if not hospitals:
        return []

    # For higher risk, prefer hospitals with 'Institute' or 'Nethralaya' or 'Memorial'
    # in their name (more specialized / larger centres)
    high_risk_keywords = ['institute', 'nethralaya', 'memorial', 'cancer', 'narayana']
    risk_upper = risk.upper()

    if risk_upper in ('HIGH', 'CRITICAL'):
        def _priority(h):
            name_lower = h.get('name', '').lower()
            return 0 if any(kw in name_lower for kw in high_risk_keywords) else 1
        hospitals = sorted(hospitals, key=_priority)

    result = []
    for h in hospitals[:limit]:
        result.append({
            'name': h.get('name', ''),
            'city': h.get('city', ''),
            'state': h.get('state', ''),
            'dept': h.get('department', ''),
            'phone': h.get('phone') or 'N/A'
        })
    return result
