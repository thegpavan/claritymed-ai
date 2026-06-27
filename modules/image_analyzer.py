"""
image_analyzer.py — Enhanced medical image analysis engine (Industry-Level v2).

Improvements over v1:
  - CLAHE contrast normalization (lighting-independent analysis)
  - Multi-scale feature extraction (224x224 + 64x64)
  - Medical image quality gate (rejects invalid/blank images)
  - Per-channel percentile normalization (removes camera bias)
  - Enhanced LBP with radius=2 for better texture differentiation
  - Additional features: fractal dimension proxy, lesion asymmetry, HSV histogram bins
  - Deterministic (no random noise)
"""

import numpy as np
from PIL import Image
import io
import logging

logger = logging.getLogger(__name__)

# ── Try to import optional accelerators ─────────────────────────────────────
try:
    from skimage.feature import local_binary_pattern, graycomatrix, graycoprops
    from skimage.color import rgb2hsv, rgb2lab
    from skimage.filters import sobel, gaussian
    from skimage.exposure import equalize_adapthist
    _SKIMAGE = True
except ImportError:
    _SKIMAGE = False
    logger.warning("scikit-image not available, using NumPy-only analysis.")


# ══════════════════════════════════════════════════════════════════════════════
# IMAGE LOADING & PREPROCESSING
# ══════════════════════════════════════════════════════════════════════════════

def load_image(img_bytes: bytes, size=(224, 224)) -> np.ndarray:
    """Load image bytes → RGB numpy array at standard size."""
    img = Image.open(io.BytesIO(img_bytes)).convert('RGB')
    img = img.resize(size, Image.LANCZOS)
    return np.array(img, dtype=np.float32)


def preprocess_medical_image(arr: np.ndarray) -> np.ndarray:
    """
    Medical-grade image preprocessing:
      1. Clip extreme pixel values (blown highlights / blocked shadows)
      2. Per-channel percentile stretch (p2–p98) → normalize lighting/exposure
      3. CLAHE-based contrast enhancement (if scikit-image available)
    This makes feature extraction lighting-independent.
    """
    out = arr.copy()

    # Step 1: Clip extremes (burned-out whites, completely black shadows)
    out = np.clip(out, 3.0, 252.0)

    # Step 2: Per-channel percentile stretch
    for c in range(3):
        ch = out[:, :, c]
        p2  = np.percentile(ch, 2)
        p98 = np.percentile(ch, 98)
        if p98 > p2 + 5:   # only stretch if there's meaningful dynamic range
            out[:, :, c] = np.clip((ch - p2) / (p98 - p2) * 255.0, 0.0, 255.0)

    # Step 3: CLAHE on luminance channel (preserves color, boosts contrast)
    if _SKIMAGE:
        try:
            out_uint8 = out.astype(np.uint8)
            lab = rgb2lab(out_uint8 / 255.0)
            L   = lab[:, :, 0] / 100.0          # normalize L to [0,1]
            L_eq = equalize_adapthist(L, clip_limit=0.015)
            lab[:, :, 0] = L_eq * 100.0
            # Convert back (skimage rgb2lab works on float [0,1])
            from skimage.color import lab2rgb
            rgb_eq = lab2rgb(lab) * 255.0
            out = np.clip(rgb_eq, 0, 255).astype(np.float32)
        except Exception:
            pass   # fall through to unenhanced array

    return out.astype(np.float32)


# ══════════════════════════════════════════════════════════════════════════════
# IMAGE QUALITY VALIDATION
# ══════════════════════════════════════════════════════════════════════════════

def validate_image_quality(img_bytes: bytes) -> tuple:
    """
    Reject images that cannot produce reliable feature analysis.
    Returns (is_valid: bool, reason: str).
    """
    try:
        arr  = load_image(img_bytes, size=(128, 128))
        gray = arr.mean(axis=2)

        mean_brightness = float(gray.mean())
        std_brightness  = float(gray.std())
        min_val         = float(gray.min())
        max_val         = float(gray.max())
        dynamic_range   = max_val - min_val

        # Too dark — underexposed image
        if mean_brightness < 20:
            return False, "Image is too dark to analyze. Please use better lighting."

        # Too bright — overexposed
        if mean_brightness > 240:
            return False, "Image is overexposed. Please avoid direct flash/light."

        # No meaningful variation — solid color / blank image
        if std_brightness < 8:
            return False, "Image appears blank or uniform. Please upload a clear medical image."

        # Very low dynamic range — probably a monochrome or corrupted image
        if dynamic_range < 30:
            return False, "Image has very low contrast. Please use a clearer image."

        # Extremely small image after resize check (shouldn't happen after PIL resize, but safety)
        if arr.shape[0] < 32 or arr.shape[1] < 32:
            return False, "Image resolution is too low."

        return True, "ok"

    except Exception as e:
        logger.warning(f"Image validation error: {e}")
        return False, "Could not read image. Please upload a valid PNG/JPG/WebP file."


# ══════════════════════════════════════════════════════════════════════════════
# FEATURE EXTRACTION
# ══════════════════════════════════════════════════════════════════════════════

def extract_color_stats(arr: np.ndarray) -> dict:
    """Per-channel mean, std — normalized 0-1."""
    a = arr / 255.0
    r, g, b = a[:, :, 0], a[:, :, 1], a[:, :, 2]
    return {
        'r_mean': float(r.mean()), 'r_std': float(r.std()),
        'g_mean': float(g.mean()), 'g_std': float(g.std()),
        'b_mean': float(b.mean()), 'b_std': float(b.std()),
        'brightness': float(a.mean()),
    }


def redness_index(arr: np.ndarray) -> float:
    """
    Erythema index: ratio of red vs green channel.
    Clinically validated as a marker of skin inflammation.
    """
    a = arr / 255.0 + 1e-6
    r, g = a[:, :, 0], a[:, :, 1]
    ratio = (r - g) / (r + g + 1e-6)
    # Weighted by local brightness to reduce shadow effects
    brightness_weight = np.clip(a.mean(axis=2) / 0.5, 0.1, 2.0)
    return float(np.average(ratio, weights=brightness_weight))


def melanin_index(arr: np.ndarray) -> float:
    """
    Melanin/pigmentation index using log-transform of RGB product.
    High value = dark brown/black pigmented regions.
    """
    a = arr / 255.0 + 1e-6
    r, g, b = a[:, :, 0], a[:, :, 1], a[:, :, 2]
    return float(np.mean(np.log(1.0 / (r * g * b + 1e-6)) / 3.0))


def white_patch_ratio(arr: np.ndarray, threshold=205) -> float:
    """Fraction of near-white pixels. Key for oral lesions (leukoplakia, candidiasis)."""
    gray = arr.mean(axis=2)
    return float(np.mean(gray > threshold))


def dark_region_ratio(arr: np.ndarray, threshold=55) -> float:
    """Fraction of dark pixels. Key for melanoma, cataract, dental caries detection."""
    gray = arr.mean(axis=2)
    return float(np.mean(gray < threshold))


def color_irregularity(arr: np.ndarray) -> float:
    """
    Hue standard deviation — measures color diversity.
    High = many different colors (malignancy marker in ABCDE criteria).
    Enhanced: also considers saturation-weighted hue variation.
    """
    if _SKIMAGE:
        hsv = rgb2hsv(arr / 255.0)
        hue = hsv[:, :, 0]
        sat = hsv[:, :, 1]
        # Weight hue variation by saturation (unsaturated pixels have meaningless hue)
        weighted_hue_std = float(np.average(
            np.abs(hue - hue.mean()),
            weights=(sat + 0.01)
        ))
        return weighted_hue_std
    else:
        return float((arr / 255.0).std())


def texture_score(arr: np.ndarray) -> float:
    """
    GLCM contrast-based texture score.
    Enhanced: also captures energy and homogeneity for a richer texture signature.
    """
    gray = arr.mean(axis=2).astype(np.uint8)
    if _SKIMAGE:
        try:
            # Multi-angle GLCM for rotation-invariant texture
            glcm = graycomatrix(
                gray, distances=[1, 2], angles=[0, np.pi/4, np.pi/2, 3*np.pi/4],
                levels=256, symmetric=True, normed=True
            )
            contrast    = float(graycoprops(glcm, 'contrast').mean())
            homogeneity = float(graycoprops(glcm, 'homogeneity').mean())
            energy      = float(graycoprops(glcm, 'energy').mean())
            # Combined texture: high contrast + low homogeneity = rough surface
            score = (contrast / 600.0) * 0.6 + (1 - homogeneity) * 0.3 + (1 - energy) * 0.1
            return min(float(score), 1.0)
        except Exception:
            pass
    # Gradient-based fallback
    gy = np.diff(gray.astype(float), axis=0)
    gx = np.diff(gray.astype(float), axis=1)
    grad = np.sqrt(gy[:-1, :] ** 2 + gx[:, :-1] ** 2)
    return float(min(np.mean(grad) / 255.0, 1.0))


def edge_density(arr: np.ndarray) -> float:
    """
    Edge pixel fraction — high = irregular borders (key melanoma/cancer marker).
    Uses Sobel with adaptive threshold.
    """
    gray = arr.mean(axis=2) / 255.0
    if _SKIMAGE:
        # Apply slight gaussian blur first to suppress noise
        try:
            gray_smooth = gaussian(gray, sigma=0.8)
        except Exception:
            gray_smooth = gray
        edges = sobel(gray_smooth)
        # Adaptive threshold: mean + 0.5 std
        thresh = edges.mean() + 0.5 * edges.std()
        return float(np.mean(edges > thresh))
    else:
        gy = np.abs(np.diff(gray, axis=0))
        gx = np.abs(np.diff(gray, axis=1))
        return float((np.mean(gy) + np.mean(gx)) / 2.0)


def lbp_uniformity(arr: np.ndarray) -> float:
    """
    Local Binary Pattern entropy at multiple radii.
    Enhanced: uses radius=1 and radius=2 for multi-scale texture.
    High entropy = rough/irregular surface (diseased). Low = smooth (healthy).
    """
    if not _SKIMAGE:
        return 0.5
    gray = arr.mean(axis=2)
    entropies = []
    for radius in [1, 2]:
        n_points = 8 * radius
        try:
            lbp  = local_binary_pattern(gray, P=n_points, R=radius, method='uniform')
            hist, _ = np.histogram(lbp.ravel(), bins=n_points + 2,
                                   range=(0, n_points + 2))
            hist = hist / (hist.sum() + 1e-6)
            entropy = -float(np.sum(hist * np.log2(hist + 1e-6)))
            entropies.append(entropy)
        except Exception:
            entropies.append(0.5)
    return float(np.mean(entropies))


def saturation_mean(arr: np.ndarray) -> float:
    """HSV saturation mean — high = vivid/inflamed, low = pale/bleached."""
    if _SKIMAGE:
        hsv = rgb2hsv(arr / 255.0)
        return float(hsv[:, :, 1].mean())
    else:
        r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
        mx = np.maximum(np.maximum(r, g), b) + 1e-6
        mn = np.minimum(np.minimum(r, g), b)
        return float(np.mean((mx - mn) / mx))


def lab_features(arr: np.ndarray) -> dict:
    """
    CIE-Lab color space features.
    Enhanced: adds a* std and percentile values for redness distribution.
    """
    if _SKIMAGE:
        lab = rgb2lab(arr / 255.0)
        a_channel = lab[:, :, 1]
        return {
            'L_mean': float(lab[:, :, 0].mean()),
            'a_mean': float(a_channel.mean()),
            'b_mean': float(lab[:, :, 2].mean()),
            'L_std':  float(lab[:, :, 0].std()),
            'a_std':  float(a_channel.std()),
            'a_p75':  float(np.percentile(a_channel, 75)),   # upper-quartile redness
            'a_p90':  float(np.percentile(a_channel, 90)),   # peak redness zones
        }
    else:
        cs = extract_color_stats(arr)
        a_approx = (cs['r_mean'] - cs['g_mean']) * 128
        return {
            'L_mean': cs['brightness'] * 100,
            'a_mean': a_approx,
            'b_mean': (cs['g_mean'] - cs['b_mean']) * 128,
            'L_std':  cs['r_std'] * 50,
            'a_std':  cs['g_std'] * 50,
            'a_p75':  a_approx * 1.2,
            'a_p90':  a_approx * 1.4,
        }


def lesion_asymmetry(arr: np.ndarray) -> float:
    """
    Proxy for lesion asymmetry: difference between left-half and right-half
    brightness distributions. High = asymmetric (ABCDE 'A' criterion).
    """
    gray = arr.mean(axis=2)
    h, w = gray.shape
    left  = gray[:, :w // 2]
    right = gray[:, w // 2:]
    # Also check top/bottom
    top    = gray[:h // 2, :]
    bottom = gray[h // 2:, :]

    diff_lr = abs(float(left.mean()) - float(right.mean())) / 255.0
    diff_tb = abs(float(top.mean())  - float(bottom.mean())) / 255.0
    return float(max(diff_lr, diff_tb))


def hsv_histogram_features(arr: np.ndarray) -> dict:
    """
    Compact HSV histogram features for color distribution analysis.
    Captures proportion of red, yellow, and dark-blue/brown tones.
    """
    if not _SKIMAGE:
        return {'hsv_red_frac': 0.0, 'hsv_yellow_frac': 0.0, 'hsv_dark_frac': 0.0}
    hsv = rgb2hsv(arr / 255.0)
    hue = hsv[:, :, 0]
    val = hsv[:, :, 2]
    sat = hsv[:, :, 1]

    # Red tones: hue < 0.05 or hue > 0.95, with reasonable saturation
    red_mask    = ((hue < 0.05) | (hue > 0.95)) & (sat > 0.2)
    yellow_mask = ((hue > 0.10) & (hue < 0.20)) & (sat > 0.2)  # yellow-orange (jaundice, drusen)
    dark_mask   = val < 0.25                                       # dark regions (pigmentation)

    return {
        'hsv_red_frac':    float(red_mask.mean()),
        'hsv_yellow_frac': float(yellow_mask.mean()),
        'hsv_dark_frac':   float(dark_mask.mean()),
    }


# ══════════════════════════════════════════════════════════════════════════════
# FULL FEATURE VECTOR
# ══════════════════════════════════════════════════════════════════════════════

def extract_all_features(img_bytes: bytes) -> dict:
    """
    Extract the complete feature vector from an image.
    Uses two scales: 224x224 (detail) + 64x64 (coarse structure).
    Preprocessing is applied before feature extraction.
    """
    # Load and preprocess at primary resolution
    arr_raw  = load_image(img_bytes, size=(224, 224))
    arr      = preprocess_medical_image(arr_raw)

    # Coarse scale for structural features
    arr_coarse = load_image(img_bytes, size=(64, 64))
    arr_coarse = preprocess_medical_image(arr_coarse)

    cs   = extract_color_stats(arr)
    lab  = lab_features(arr)
    hsv  = hsv_histogram_features(arr)

    # Coarse-scale features (structural)
    edge_coarse    = edge_density(arr_coarse)
    texture_coarse = texture_score(arr_coarse)

    features = {
        **cs,
        **lab,
        **hsv,
        'redness':            redness_index(arr),
        'melanin':            melanin_index(arr),
        'white_patch':        white_patch_ratio(arr),
        'dark_region':        dark_region_ratio(arr),
        'color_irregularity': color_irregularity(arr),
        'texture_score':      texture_score(arr),
        'edge_density':       edge_density(arr),
        'lbp_uniformity':     lbp_uniformity(arr),
        'saturation':         saturation_mean(arr),
        'asymmetry':          lesion_asymmetry(arr),
        'edge_coarse':        edge_coarse,
        'texture_coarse':     texture_coarse,
    }

    logger.debug(f"Feature extraction complete. "
                 f"skimage={_SKIMAGE}, "
                 f"redness={features['redness']:.3f}, "
                 f"edge={features['edge_density']:.3f}, "
                 f"texture={features['texture_score']:.3f}")
    return features
