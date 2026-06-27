"""
ClarityMed AI — Dataset Downloader
Downloads HAM10000 (skin), ODIR-5K (eye), Oral Disease dataset from Kaggle.

Kaggle credential setup (choose ONE):
  Option A — New token API (from kaggle.com → Settings → API Token):
    Set env var:  $env:KAGGLE_API_TOKEN = "KGAT_xxxx..."
    Then run:     python training/download_datasets.py

  Option B — Classic kaggle.json (username + key):
    Place file at: C:\\Users\\punit\\.kaggle\\kaggle.json
    Content:       {"username":"your_name","key":"your_key"}
"""

import os, sys, json, shutil, zipfile, pathlib
from pathlib import Path

BASE = Path(__file__).parent.parent
DATA = BASE / 'training' / 'datasets'
DATA.mkdir(parents=True, exist_ok=True)

# ── Kaggle credential setup ──────────────────────────────────────────────────
KAGGLE_OK    = False
kaggle_cfg   = Path.home() / '.kaggle' / 'kaggle.json'
api_token    = os.environ.get('KAGGLE_API_TOKEN', '')

# If a raw API token is set (new Kaggle format), write a minimal kaggle.json
if api_token and api_token.startswith('KGAT_'):
    # New-style token — write it to kaggle.json so the kaggle lib can read it
    kaggle_cfg.parent.mkdir(exist_ok=True)
    with open(kaggle_cfg, 'w') as f:
        json.dump({'username': 'punit', 'key': api_token}, f)
    print("✓ Kaggle token written to kaggle.json from env var")

if kaggle_cfg.exists():
    try:
        import kaggle
        kaggle.api.authenticate()
        KAGGLE_OK = True
        print("✓ Kaggle API authenticated")
    except Exception as e:
        print(f"⚠ Kaggle auth failed: {e}")
else:
    print("⚠  No Kaggle credentials found.")


def download_kaggle(dataset_slug, dest_folder):
    """Download and extract a Kaggle dataset."""
    dest = DATA / dest_folder
    if dest.exists() and any(dest.iterdir()):
        print(f"  [SKIP] {dest_folder} already downloaded")
        return True
    dest.mkdir(parents=True, exist_ok=True)
    print(f"  Downloading {dataset_slug} → {dest_folder} ...")
    try:
        import kaggle
        kaggle.api.dataset_download_files(dataset_slug, path=str(dest), unzip=True)
        print(f"  ✓ {dest_folder} downloaded")
        return True
    except Exception as e:
        print(f"  ✗ Failed: {e}")
        return False


def build_skin_structure():
    """
    HAM10000 → training/datasets/skin/<class>/<image>.jpg
    HAM10000 classes mapped to our 9 conditions.
    """
    src = DATA / 'skin_raw'
    if not src.exists():
        return False

    mapping = {
        'mel':   'melanoma',
        'bcc':   'basal_cell_carcinoma',
        'akiec': 'acne',
        'bkl':   'seborrheic_dermatitis',
        'df':    'ringworm',
        'nv':    'eczema',
        'vasc':  'rosacea',
    }

    # Find metadata CSV
    meta_files = list(src.rglob('HAM10000_metadata.csv'))
    if not meta_files:
        print("  ⚠ HAM10000 metadata CSV not found, skipping restructure")
        return False

    import csv
    meta = meta_files[0]
    skin_dst = DATA / 'skin'

    with open(meta, newline='') as f:
        reader = csv.DictReader(f)
        count = 0
        for row in reader:
            dx = row.get('dx', '').strip().lower()
            img_id = row.get('image_id', '').strip()
            label = mapping.get(dx, dx)
            dst_dir = skin_dst / label
            dst_dir.mkdir(parents=True, exist_ok=True)
            # Search for the image
            for ext in ('.jpg', '.jpeg', '.png'):
                candidates = list(src.rglob(img_id + ext))
                if candidates:
                    shutil.copy2(candidates[0], dst_dir / candidates[0].name)
                    count += 1
                    break
    print(f"  ✓ Skin dataset structured: {count} images across {len(mapping)} classes")
    return True


def build_eye_structure():
    """ODIR → training/datasets/eye/<class>/<image>"""
    src = DATA / 'eye_raw'
    if not src.exists():
        return False

    label_map = {
        'N': 'normal_eye',
        'D': 'diabetic_retinopathy',
        'G': 'glaucoma',
        'C': 'cataract',
        'A': 'amd',
        'H': 'hypertensive_retinopathy',
        'M': 'myopia',
        'O': 'conjunctivitis',
    }

    import csv
    meta_files = list(src.rglob('*.csv'))
    if not meta_files:
        print("  ⚠ ODIR metadata not found")
        return False

    eye_dst = DATA / 'eye'
    with open(meta_files[0], newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        count = 0
        for row in reader:
            for side in ('Left', 'Right'):
                img_col = f'{side}-Fundus'
                lbl_col = f'{side}-Diagnostic Keywords'
                img_name = row.get(img_col, '').strip()
                lbl_raw  = row.get(lbl_col, 'O').strip()
                # Take first char of label (N/D/G/C/A/H/M/O)
                lbl = lbl_raw[0].upper() if lbl_raw else 'O'
                label = label_map.get(lbl, 'conjunctivitis')
                dst_dir = eye_dst / label
                dst_dir.mkdir(parents=True, exist_ok=True)
                candidates = list(src.rglob(img_name))
                if candidates:
                    shutil.copy2(candidates[0], dst_dir / candidates[0].name)
                    count += 1
    print(f"  ✓ Eye dataset structured: {count} images")
    return True


def build_oral_structure():
    """Oral disease dataset → training/datasets/oral/<class>/<image>"""
    src = DATA / 'oral_raw'
    if not src.exists():
        return False

    oral_dst = DATA / 'oral'
    # Source folders may already be class-named
    count = 0
    for class_dir in src.rglob('*'):
        if class_dir.is_dir() and class_dir.name not in ('oral_raw',):
            label = class_dir.name.lower().replace(' ', '_')
            dst_dir = oral_dst / label
            dst_dir.mkdir(parents=True, exist_ok=True)
            for img in class_dir.glob('*'):
                if img.suffix.lower() in ('.jpg', '.jpeg', '.png'):
                    shutil.copy2(img, dst_dir / img.name)
                    count += 1
    print(f"  ✓ Oral dataset structured: {count} images")
    return True


# ── Main Download Sequence ────────────────────────────────────────────────────
if __name__ == '__main__':
    print("\n" + "="*60)
    print("ClarityMed AI — Dataset Downloader")
    print("="*60 + "\n")

    if not KAGGLE_OK:
        print("ERROR: Kaggle API credentials required.")
        print("\nSetup steps:")
        print("  1. Go to https://www.kaggle.com/settings")
        print("  2. Scroll to 'API' section → click 'Create New Token'")
        print("  3. A kaggle.json file will download")
        print("  4. Move it to:  C:\\Users\\punit\\.kaggle\\kaggle.json")
        print("  5. Run this script again\n")
        sys.exit(1)

    # ── SKIN ──────────────────────────────────────────────────────────
    print("1/3  Downloading SKIN dataset (HAM10000 ~2GB)...")
    ok = download_kaggle('kmader/skin-lesion-analysis-toward-melanoma-detection', 'skin_raw')
    if ok:
        build_skin_structure()

    # ── EYE ───────────────────────────────────────────────────────────
    print("\n2/3  Downloading EYE dataset (ODIR-5K ~1.5GB)...")
    ok = download_kaggle('andrewmvd/ocular-disease-recognition-odir5k', 'eye_raw')
    if ok:
        build_eye_structure()

    # ── ORAL ──────────────────────────────────────────────────────────
    print("\n3/3  Downloading ORAL dataset...")
    ok = download_kaggle('salmansajid05/oral-diseases', 'oral_raw')
    if ok:
        build_oral_structure()

    print("\n" + "="*60)
    print("Datasets ready. Run the training scripts next:")
    print("  python training/train_skin.py")
    print("  python training/train_eye.py")
    print("  python training/train_oral.py")
    print("="*60)
