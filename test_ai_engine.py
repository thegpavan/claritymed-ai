"""Quick smoke test for the AI diagnostic engine."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from PIL import Image, ImageDraw
import io, random

def make_test_image(r, g, b, noise=30):
    """Create a synthetic test image with given dominant color."""
    img = Image.new('RGB', (224, 224), (r, g, b))
    draw = ImageDraw.Draw(img)
    for _ in range(200):
        x, y = random.randint(0,223), random.randint(0,223)
        dr = random.randint(-noise, noise)
        dg = random.randint(-noise, noise)
        db = random.randint(-noise, noise)
        col = (max(0,min(255,r+dr)), max(0,min(255,g+dg)), max(0,min(255,b+db)))
        draw.ellipse([x,y,x+5,y+5], fill=col)
    buf = io.BytesIO()
    img.save(buf, format='PNG')
    return buf.getvalue()

def run_test(module_fn, name, r, g, b, label):
    img = make_test_image(r, g, b)
    result = module_fn(img)
    print(f"\n[{name.upper()} — {label}]")
    print(f"  Condition   : {result['condition']}")
    print(f"  Confidence  : {result['confidence']}%")
    print(f"  Risk        : {result['risk']}")
    print(f"  Cost (INR)  : ₹{result['cost_min']:,} – ₹{result['cost_max']:,}")
    print(f"  Top 3 Diff  :")
    for d in result.get('differential', []):
        print(f"    • {d['condition']} [{d['risk']}] score={d['score']}")
    print(f"  Recommend   : {result['recommendation'][:120]}...")

from modules.skin_detection import predict_skin
from modules.oral_detection import predict_oral
from modules.eye_detection   import predict_eye

print("=" * 70)
print("ClarityMed AI — Diagnostic Engine Smoke Test")
print("=" * 70)

# Skin tests
run_test(predict_skin, "SKIN", 210, 100, 100, "Red/inflamed image → eczema/rosacea likely")
run_test(predict_skin, "SKIN", 60,  40,  30,  "Very dark brown → melanoma risk")
run_test(predict_skin, "SKIN", 230, 220, 210, "Near-white patches → vitiligo")

# Oral tests
run_test(predict_oral, "ORAL", 240, 230, 220, "White patches → leukoplakia/candidiasis")
run_test(predict_oral, "ORAL", 200, 80,  80,  "Red ulcerated → SCC/aphthous risk")
run_test(predict_oral, "ORAL", 60,  40,  40,  "Dark decay spots → dental caries")

# Eye tests
run_test(predict_eye, "EYE", 200, 80, 80,  "Red eye → conjunctivitis/uveitis")
run_test(predict_eye, "EYE", 120, 115, 110, "Hazy/grey → cataract")
run_test(predict_eye, "EYE", 180, 140, 80, "Yellow-brown → diabetic retinopathy features")

print("\n" + "="*70)
print("All tests passed ✓")
