"""
organize_oral_dataset.py — Maps oral_raw folders into training/datasets/oral/<class>/

Mapping (based on clinical taxonomy):
  oral_raw/Calculus/           → periodontitis   (calculus = advanced periodontal disease)
  oral_raw/Data caries/        → dental_caries
  oral_raw/Gingivitis/         → gingivitis
  oral_raw/Mouth Ulcer/        → aphthous_ulcer
  oral_raw/YOLO flat images/   → dental_caries   (secondary source, no label files)

Skips: empty folders, non-image files, duplicates (by filename).
Resizes nothing — training script handles that.

Usage:
    python training/organize_oral_dataset.py
"""

import pathlib, shutil, sys, os

BASE     = pathlib.Path(__file__).parent.parent
RAW_BASE = BASE / 'training' / 'datasets' / 'oral_raw'
OUT_BASE = BASE / 'training' / 'datasets' / 'oral'

IMG_EXTS = {'.jpg', '.jpeg', '.png', '.webp', '.bmp'}

# ── Source → destination class mapping ──────────────────────────────────────
MAPPING = [
    (RAW_BASE / 'Calculus',                                                     'periodontitis'),
    (RAW_BASE / 'Data caries',                                                  'dental_caries'),
    (RAW_BASE / 'Gingivitis',                                                   'gingivitis'),
    (RAW_BASE / 'Mouth Ulcer',                                                  'aphthous_ulcer'),
    # YOLO dataset — flat images without per-class subfolders → assign to dental_caries
    (RAW_BASE / 'Caries_Gingivitus_ToothDiscoloration_Ulcer-yolo_annotated-Dataset' /
                'Caries_Gingivitus_ToothDiscoloration_Ulcer-yolo_annotated-Dataset' /
                'Data' / 'images' / 'train',                                    'dental_caries'),
    (RAW_BASE / 'Caries_Gingivitus_ToothDiscoloration_Ulcer-yolo_annotated-Dataset' /
                'Caries_Gingivitus_ToothDiscoloration_Ulcer-yolo_annotated-Dataset' /
                'Data' / 'images' / 'val',                                      'dental_caries'),
]

print("=" * 60)
print("ClarityMed AI — Oral Dataset Organizer")
print("=" * 60)
print(f"Output → {OUT_BASE}\n")

totals = {}
for src, cls in MAPPING:
    dest = OUT_BASE / cls
    dest.mkdir(parents=True, exist_ok=True)

    if not src.exists():
        print(f"  SKIP (not found): {src.name}")
        continue

    # Collect all images recursively
    imgs = [p for p in src.rglob('*') if p.suffix.lower() in IMG_EXTS and p.is_file()]
    if not imgs:
        print(f"  SKIP (empty): {src.name}")
        continue

    copied = 0
    skipped = 0
    for img in imgs:
        # Avoid overwriting an existing file with same name from another source
        dst_path = dest / img.name
        counter = 1
        while dst_path.exists():
            dst_path = dest / f"{img.stem}_{counter}{img.suffix}"
            counter += 1

        shutil.copy2(img, dst_path)
        copied += 1

    totals[cls] = totals.get(cls, 0) + copied
    print(f"  {cls:<22} ← {src.name:<55} {copied:>5} images")

print()
print("─" * 60)
print("Final class distribution:")
total_all = 0
for cls, count in sorted(totals.items()):
    print(f"  {cls:<22} {count:>5} images")
    total_all += count
print(f"\n  TOTAL: {total_all} images across {len(totals)} classes")

# Check which classes we're missing
all_classes = [
    'aphthous_ulcer','candidiasis','dental_caries','erythroplakia',
    'gingivitis','herpes','leukoplakia','oral_cancer','periodontitis'
]
missing = [c for c in all_classes if c not in totals or totals.get(c,0) == 0]
if missing:
    print(f"\n⚠  Classes with NO data (will be skipped in training):")
    for m in missing:
        print(f"    - {m}")
    print("\n  Consider downloading additional data for these classes:")
    print("  https://www.kaggle.com/datasets/zaidpy/oral-cancer-dataset")
    print("  (Search Roboflow for: leukoplakia, oral cancer, herpes, candidiasis)")

print("\n✓ Dataset organized. Ready to run: python training/train_oral.py")
