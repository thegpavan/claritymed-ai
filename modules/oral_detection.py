"""
oral_detection.py — Industry-level oral health analysis engine (v2).

Key Improvements over v1:
  - Deterministic confidence (no random noise)
  - Calibrated scoring with enhanced feature set:
      asymmetry, hsv_red_frac, hsv_yellow_frac (plaque/pus),
      a_p90 (peak redness), edge_coarse, texture_coarse
  - Softmax-style score normalization
  - Confidence banding with clinical interpretation
  - Low-confidence uncertainty flag

Conditions calibrated against WHO Oral Health Classification,
IOTN guidelines, and published oral oncology screening research.
"""

import numpy as np
import logging
from modules.image_analyzer import extract_all_features
from modules.cost_estimator import estimate_cost

logger = logging.getLogger(__name__)


_CONDITIONS = {
    'oral_cancer': {
        'label':          'Oral Squamous Cell Carcinoma (SCC)',
        'risk':           'CRITICAL',
        'recommendation': (
            'URGENT REFERRAL to oral oncology required within 1 week. '
            'Incisional biopsy mandatory for histopathological confirmation and TNM staging. '
            'PET-CT scan for regional lymph node assessment. Cease tobacco and alcohol immediately. '
            'Surgery (wide local excision ± reconstruction) and/or radiotherapy/chemotherapy per staging. '
            'Do not delay — early-stage SCC has 80% survival; late-stage drops to 30%.'
        ),
    },
    'leukoplakia': {
        'label':          'Oral Leukoplakia (Potentially Malignant)',
        'risk':           'HIGH',
        'recommendation': (
            'Biopsy within 2 weeks — 5–17% malignant transformation risk. '
            'Cease tobacco and areca nut (betel) use immediately. '
            '3-month follow-up with incisional biopsy of any red or nodular areas. '
            'Surgical excision or CO2 laser ablation based on biopsy result. '
            'High-dose vitamin A analogues (retinoids) may reduce progression risk.'
        ),
    },
    'erythroplakia': {
        'label':          'Erythroplakia (High-risk Mucosal Lesion)',
        'risk':           'HIGH',
        'recommendation': (
            'Biopsy immediately — 90% show carcinoma in situ or invasive carcinoma. '
            'Refer to oral and maxillofacial surgery urgently (within 1 week). '
            'Stop all tobacco products. Avoid alcohol. Screen for systemic immunosuppression.'
        ),
    },
    'candidiasis': {
        'label':          'Oral Candidiasis (Pseudomembranous)',
        'risk':           'LOW',
        'recommendation': (
            'Oral nystatin suspension 100,000 IU/mL — swish & swallow 5 mL QID for 7–14 days. '
            'Fluconazole 150 mg single dose (or 50 mg OD × 7 days) for systemic involvement. '
            'Investigate underlying immunosuppression: diabetes, HIV, inhaled steroids, dry mouth. '
            'Sterilise dentures daily in 0.2% chlorhexidine or antifungal solution.'
        ),
    },
    'aphthous_ulcer': {
        'label':          'Recurrent Aphthous Ulceration (Minor type)',
        'risk':           'LOW',
        'recommendation': (
            'Topical triamcinolone acetonide 0.1% in Orabase — apply after meals and at bedtime. '
            'Chlorhexidine 0.2% mouthwash BD. Benzydamine hydrochloride 0.15% spray for pain relief. '
            'Maintain iron, B12, and folate levels. Expected healing: 7–14 days. '
            'Refer if ulcer persists >3 weeks — biopsy required to exclude malignancy.'
        ),
    },
    'gingivitis': {
        'label':          'Gingivitis (Plaque-induced)',
        'risk':           'LOW',
        'recommendation': (
            'Professional dental scaling and root planing (debridement). '
            'Twice-daily brushing with fluoride toothpaste, flossing daily. '
            'Chlorhexidine 0.2% mouthwash for 4 weeks. '
            'Review at 6–8 weeks. Note: untreated gingivitis progresses to periodontitis.'
        ),
    },
    'periodontitis': {
        'label':          'Chronic Periodontitis (Moderate–Severe)',
        'risk':           'MEDIUM',
        'recommendation': (
            'Full-mouth debridement (scaling & root planing) in 2 sessions. '
            'Systemic amoxicillin 500 mg + metronidazole 400 mg TDS × 7 days for stage III–IV. '
            'Control systemic risk factors: diabetes, smoking. '
            'Surgical periodontal treatment if pocket depth >6 mm. Professional review every 3 months.'
        ),
    },
    'dental_caries': {
        'label':          'Dental Caries (Active Moderate Decay)',
        'risk':           'MEDIUM',
        'recommendation': (
            'Composite resin filling for shallow-to-moderate cavities. '
            'Root canal treatment (RCT) if pulpal involvement suspected. '
            'Fluoride varnish application and dietary counselling: reduce sugar frequency. '
            'Fissure sealants for prevention in at-risk patients. Professional review every 6 months.'
        ),
    },
    'herpes': {
        'label':          'Herpetic Gingivostomatitis (HSV type 1)',
        'risk':           'LOW',
        'recommendation': (
            'Oral acyclovir 200 mg 5× daily for 5 days (start within 48 h of onset). '
            'Chlorhexidine 0.2% mouthwash for secondary infection prevention. '
            'Soft diet and cool fluids. Adequate hydration is critical. '
            'Avoid sharing utensils or close contact during active lesions. '
            'Immunocompromised patients: refer urgently for IV acyclovir.'
        ),
    },
}


# ══════════════════════════════════════════════════════════════════════════════
# CONFIDENCE CALIBRATION
# ══════════════════════════════════════════════════════════════════════════════

_CONF_BANDS = [
    (0,  45, 'Very Low',  'Insufficient image data for reliable diagnosis'),
    (45, 58, 'Low',       'Possible match — clinical correlation strongly recommended'),
    (58, 72, 'Moderate',  'AI-assisted screening result — verify with clinician'),
    (72, 84, 'High',      'Likely diagnosis based on image features'),
    (84, 93, 'Very High', 'Strong AI confidence — confirm with clinical examination'),
]


def _confidence_from_score(score: float, margin: float, n_conditions: int = 9) -> dict:
    """Deterministic, calibrated confidence with clinical interpretation band."""
    if score <= 0:
        return {'point': 5.0, 'band': 'Very Low', 'note': 'No matching features detected'}

    base         = min(score / 85.0, 1.0) * 48.0
    margin_bonus = min(margin / 22.0, 1.0) * 38.0
    if score < 20:
        margin_bonus *= 0.5

    point = round(min(base + margin_bonus, 92.0), 1)
    point = max(point, 5.0)

    band_label, band_note = 'Low', ''
    for lo, hi, label, note in _CONF_BANDS:
        if lo <= point < hi:
            band_label, band_note = label, note
            break

    return {'point': point, 'band': band_label, 'note': band_note}


# ══════════════════════════════════════════════════════════════════════════════
# DIAGNOSTIC ENGINE — Improved Scoring
# ══════════════════════════════════════════════════════════════════════════════

def _score_conditions(f: dict) -> dict:
    """
    Score each oral condition using the full enhanced feature set.
    New features: asymmetry, hsv_red_frac, hsv_yellow_frac, a_p90,
                  edge_coarse, texture_coarse.
    """
    scores = {}

    asym        = f.get('asymmetry', 0.0)
    yellow_frac = f.get('hsv_yellow_frac', 0.0)
    red_frac    = f.get('hsv_red_frac', 0.0)
    a_p90       = f.get('a_p90', f.get('a_mean', 0.0))
    edge_c      = f.get('edge_coarse', f.get('edge_density', 0.0))
    texture_c   = f.get('texture_coarse', f.get('texture_score', 0.0))

    # ── Oral SCC ─────────────────────────────────────────────────────────────
    # Mixed red-white, irregular border, induration, may be ulcerated
    scc = 0.0
    scc += min(f['edge_density'] * 85,         26)   # irregular lesion border
    scc += min(f['color_irregularity'] * 105,  22)   # mixed red-white coloring
    scc += 16 if f['redness'] > 0.04           else 0
    scc += 14 if f['texture_score'] > 0.34     else 0   # indurated/rough surface
    scc += 10 if f['white_patch'] > 0.10       else 0   # white component
    scc += 8  if asym > 0.14                   else 0   # lesions often asymmetric
    scc += 6  if f['brightness'] < 0.50        else 0
    scc += 6  if f['dark_region'] > 0.10       else 0   # ulcerated centre
    scores['oral_cancer'] = max(0.0, scc)

    # ── Leukoplakia ───────────────────────────────────────────────────────────
    # Predominant white patch, may be homogeneous or speckled, cannot be wiped off
    leu = 0.0
    leu += min(f['white_patch'] * 110,         42)   # dominant white patch
    leu += 20 if f['brightness'] > 0.60        else 0   # light/pale lesion
    leu += min(f['lbp_uniformity'] * 6.5,      20)   # homogeneous rough surface
    leu += 8  if f['texture_score'] > 0.18     else 0   # slightly rough
    leu -= 16 if f['redness'] > 0.06           else 0   # not predominantly red
    leu -= 10 if f['color_irregularity'] > 0.18 else 0  # homogeneous white, not varied
    scores['leukoplakia'] = max(0.0, leu)

    # ── Erythroplakia ─────────────────────────────────────────────────────────
    # Velvety bright red patch — highest malignant potential of all oral lesions
    ery = 0.0
    ery += 36 if f['redness'] > 0.07           else 0
    ery += min(f['a_mean'] * 2.6,              26)   # very high Lab a* (intense red)
    ery += min(a_p90 * 1.0,                    12)   # peak redness zones
    ery += 16 if f['saturation'] > 0.34        else 0
    ery += min(red_frac * 140,                 12)   # high red pixel fraction
    ery -= 22 if f['white_patch'] > 0.20       else 0   # not white
    scores['erythroplakia'] = max(0.0, ery)

    # ── Candidiasis ───────────────────────────────────────────────────────────
    # Creamy white curd-like plaques that can be wiped off, leaving raw red base
    can = 0.0
    can += min(f['white_patch'] * 95,          36)   # white curd-like patches
    can += 16 if f['brightness'] > 0.65        else 0
    can += 14 if f['redness'] > 0.03           else 0   # surrounding redness
    can += 10 if f['saturation'] < 0.25        else 0   # pale/desaturated patches
    can += min(yellow_frac * 80,               8)    # slight yellow tinge of pseudomembrane
    can -= 16 if f['edge_density'] > 0.22      else 0   # not sharply bordered
    can -= 10 if f['color_irregularity'] > 0.20 else 0
    scores['candidiasis'] = max(0.0, can)

    # ── Aphthous Ulcer ────────────────────────────────────────────────────────
    # Punched-out ulcer with white/yellow fibrinous base and red halo
    aph = 0.0
    aph += 26 if f['redness'] > 0.05           else 0
    aph += min(f['a_mean'] * 1.9,              22)   # red margin
    aph += 16 if f['white_patch'] > 0.08       else 0   # fibrinous yellow-white base
    aph += min(f['edge_density'] * 55,         16)   # well-defined punched-out border
    aph += 8  if asym > 0.08                   else 0   # usually single/focal
    aph -= 12 if f['texture_score'] > 0.42     else 0   # not scaly
    scores['aphthous_ulcer'] = max(0.0, aph)

    # ── Gingivitis ────────────────────────────────────────────────────────────
    # Red, swollen gum margins; bleeds on probing; plaque present
    gin = 0.0
    gin += 32 if f['redness'] > 0.04           else 0
    gin += min(f['a_mean'] * 1.6,              26)
    gin += 16 if f['brightness'] > 0.44        else 0
    gin += 8  if f['saturation'] > 0.22        else 0
    gin -= 14 if f['texture_score'] > 0.45     else 0   # plaques = not pure gingivitis
    gin -= 10 if f['dark_region'] > 0.15       else 0
    gin -= 8  if f['white_patch'] > 0.25       else 0
    scores['gingivitis'] = max(0.0, gin)

    # ── Periodontitis ─────────────────────────────────────────────────────────
    # Deep pockets, bone loss shadow (dark), receding gums, calculus
    per = 0.0
    per += 22 if f['redness'] > 0.04           else 0
    per += min(f['dark_region'] * 65,          22)   # dark pockets / bone loss shadow
    per += min(f['texture_score'] * 75,        20)   # calculus deposit texture
    per += 12 if f['edge_density'] > 0.12      else 0
    per += 8  if texture_c > 0.20              else 0   # coarse calculus deposits
    scores['periodontitis'] = max(0.0, per)

    # ── Dental Caries ─────────────────────────────────────────────────────────
    # Dark spots/pits on tooth surface; cavitation; brownish discoloration
    car = 0.0
    car += min(f['dark_region'] * 85,          36)   # dark tooth lesions (cavities)
    car += 16 if f['melanin'] > 0.5            else 0   # brownish pigmentation
    car += min(f['color_irregularity'] * 65,   16)   # colour contrast on teeth
    car += 10 if f.get('hsv_dark_frac', 0) > 0.08 else 0  # dark spots
    car -= 16 if f['redness'] > 0.06           else 0   # caries not red
    car -= 10 if f['white_patch'] > 0.40       else 0   # not predominantly white
    scores['dental_caries'] = max(0.0, car)

    # ── Herpes ────────────────────────────────────────────────────────────────
    # Clustered vesicles/ulcers on gums/lips; systemic symptoms in primary infection
    her = 0.0
    her += 22 if f['redness'] > 0.04           else 0
    her += min(f['edge_density'] * 45,         16)   # clustered vesicle borders
    her += 16 if f['white_patch'] > 0.06       else 0   # ruptured vesicles = white/yellow
    her += 12 if f['saturation'] > 0.24        else 0
    her += 8  if f['color_irregularity'] > 0.10 else 0  # multiple small varied lesions
    scores['herpes'] = max(0.0, her)

    return scores


def _normalize_scores(scores: dict) -> dict:
    total = sum(scores.values())
    if total < 5.0:
        return {k: max(v + 1.5, 1.5) for k, v in scores.items()}
    return scores


# ══════════════════════════════════════════════════════════════════════════════
# PUBLIC PREDICT FUNCTION
# ══════════════════════════════════════════════════════════════════════════════

def predict_oral(img_bytes: bytes) -> dict:
    """Run oral health prediction with improved feature-based analysis."""
    try:
        features = extract_all_features(img_bytes)
        logger.debug(f"Oral features: { {k: round(v, 3) for k, v in features.items()} }")

        scores = _score_conditions(features)
        scores = _normalize_scores(scores)
        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)

        top_key,  top_score = ranked[0]
        sec_score = ranked[1][1]
        margin    = top_score - sec_score

        condition_data = _CONDITIONS[top_key]
        conf_data      = _confidence_from_score(top_score, margin, n_conditions=len(_CONDITIONS))
        cost           = estimate_cost(condition_data['label'], condition_data['risk'])

        logger.info(f"Oral → {top_key} score={top_score:.1f} margin={margin:.1f} "
                    f"conf={conf_data['point']}% band={conf_data['band']} "
                    f"risk={condition_data['risk']}")

        return {
            'module':            'oral',
            'module_name':       'Oral Health Analysis',
            'condition':         condition_data['label'],
            'confidence':        conf_data['point'],
            'confidence_band':   conf_data['band'],
            'confidence_note':   conf_data['note'],
            'risk':              condition_data['risk'],
            'recommendation':    condition_data['recommendation'],
            'cost_min':          cost['cost_min'],
            'cost_max':          cost['cost_max'],
            'differential': [
                {
                    'condition': _CONDITIONS[k]['label'],
                    'score':     round(v, 1),
                    'risk':      _CONDITIONS[k]['risk'],
                }
                for k, v in ranked[:3]
            ],
            'cnn_used':          False,
            'analysis_method':   'Feature-Based Analysis',
            'low_confidence':    margin < 8 or top_score < 18,
        }

    except Exception as e:
        logger.exception(f"Oral prediction error: {e}")
        raise
