"""
cost_estimator.py — Dynamic treatment cost bands per condition & risk level.
Returns min/max cost estimates in INR for Karnataka-based hospitals.
"""

# Cost bands: condition_keyword → (min_inr, max_inr)
_CONDITION_COSTS = {
    # Skin
    'eczema':            (500,   2000),
    'psoriasis':         (1000,  5000),
    'melanoma':          (10000, 50000),
    'acne':              (300,   1500),
    'rosacea':           (800,   3000),
    'vitiligo':          (1500,  6000),
    'ringworm':          (200,   800),
    'basal cell':        (8000,  40000),
    'squamous':          (8000,  45000),
    'dermatitis':        (400,   1800),

    # Oral
    'ulcer':             (200,   800),
    'gingivitis':        (500,   2000),
    'caries':            (600,   3000),
    'oral cancer':       (15000, 80000),
    'thrush':            (300,   1200),
    'periodontitis':     (2000,  8000),
    'herpes':            (500,   2000),

    # Eye
    'conjunctivitis':    (300,   1000),
    'glaucoma':          (5000,  25000),
    'cataract':          (8000,  35000),
    'diabetic retinopathy': (10000, 60000),
    'macular':           (12000, 70000),
    'stye':              (200,   600),
    'uveitis':           (2000,  10000),
    'keratitis':         (1500,  6000),
}

# Risk multipliers
_RISK_MULTIPLIER = {
    'LOW':      1.0,
    'MEDIUM':   1.4,
    'HIGH':     2.0,
    'CRITICAL': 3.0,
}

_DEFAULT_COST = (500, 3000)


def estimate_cost(condition: str, risk: str = 'LOW') -> dict:
    """
    Returns estimated treatment cost band for a given condition and risk level.

    Args:
        condition: Detected condition string (e.g. 'Eczema (Atopic Dermatitis)')
        risk:      Risk level string — LOW / MEDIUM / HIGH / CRITICAL

    Returns:
        dict with keys: cost_min, cost_max, currency
    """
    condition_lower = condition.lower()
    base_min, base_max = _DEFAULT_COST

    for keyword, (cmin, cmax) in _CONDITION_COSTS.items():
        if keyword in condition_lower:
            base_min, base_max = cmin, cmax
            break

    multiplier = _RISK_MULTIPLIER.get(risk.upper(), 1.0)
    return {
        'cost_min': int(base_min * multiplier),
        'cost_max': int(base_max * multiplier),
        'currency': 'INR'
    }
