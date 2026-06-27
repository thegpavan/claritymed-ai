"""
train_skin.py — Fine-tunes EfficientNetB3 on HAM10000 / ISIC skin lesion dataset.
Produces: models/skin_model.keras  +  training/skin_classes.json

Upgrade from v1 (MobileNetV2) to EfficientNetB3:
  - ~3-5% accuracy improvement on ISIC benchmarks
  - Better feature extraction at 224x224
  - Mixed precision training for faster GPU training
  - Label smoothing to prevent overconfidence
  - Class-weight balancing for imbalanced datasets

HOW TO GET DATA (free):
  1. Kaggle HAM10000: https://www.kaggle.com/datasets/kmader/skin-lesion-analysis-toward-melanoma-detection
  2. ISIC 2019:       https://www.isic-archive.com/
  Organize as: training/datasets/skin/<class_name>/*.jpg

Usage:
    .venv_tf\\Scripts\\python training/train_skin.py
"""

import os, sys, pathlib, warnings, json
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
warnings.filterwarnings('ignore')

from pathlib import Path
import numpy as np

BASE      = Path(__file__).parent.parent
DATA_DIR  = BASE / 'training' / 'datasets' / 'skin'
MODEL_OUT = BASE / 'models' / 'skin_model.keras'
MODEL_OUT.parent.mkdir(exist_ok=True)

CLASSES = [
    'acne', 'basal_cell_carcinoma', 'eczema', 'melanoma',
    'psoriasis', 'ringworm', 'rosacea', 'seborrheic_dermatitis', 'vitiligo',
]
NUM_CLASSES        = len(CLASSES)
IMG_SIZE           = (224, 224)
BATCH_SIZE         = 32
EPOCHS_TOP         = 15     # train head only first
EPOCHS_FINE        = 30     # then fine-tune top layers of backbone
LEARNING_RATE_TOP  = 1e-3
LEARNING_RATE_FINE = 5e-5

print("=" * 65)
print("ClarityMed AI — Skin CNN Training (EfficientNetB3)")
print("=" * 65)

if not DATA_DIR.exists() or not any(DATA_DIR.iterdir()):
    print(f"\n⚠  Dataset not found at: {DATA_DIR}")
    print("   Run: python training/download_datasets.py")
    print(f"\n   Or place images in sub-folders:")
    print(f"   {DATA_DIR}/melanoma/img1.jpg")
    print(f"   {DATA_DIR}/eczema/img2.jpg\n")
    sys.exit(1)

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, mixed_precision
from tensorflow.keras.applications import EfficientNetB3
from tensorflow.keras.callbacks import (
    ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
)

# ── Mixed precision for faster training on modern GPUs ───────────────────────
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    mixed_precision.set_global_policy('mixed_float16')
    print(f"Mixed precision (float16) enabled on {len(gpus)} GPU(s).")

print(f"\nTensorFlow {tf.__version__}")
print(f"GPU: {[g.name for g in gpus] if gpus else 'CPU only (slower)'}")
print(f"Dataset: {DATA_DIR}")

# ── Count images + compute class weights ─────────────────────────────────────
class_counts = {}
for cls in DATA_DIR.iterdir():
    if cls.is_dir():
        class_counts[cls.name] = len(list(cls.glob('*.[jJpPwW][pPnNgGeE][gGbBpP]*')))

print(f"\nClass distribution:")
for cls, cnt in sorted(class_counts.items()):
    print(f"  {cls:<30} {cnt:>5} images")

total_images = sum(class_counts.values())
n_classes_found = len(class_counts)

# Compute inverse-frequency class weights to handle imbalance
class_weight_dict = {}
for i, (cls, cnt) in enumerate(sorted(class_counts.items())):
    class_weight_dict[i] = total_images / (n_classes_found * max(cnt, 1))

print(f"\nTotal images: {total_images}")
print(f"Class weights (imbalance correction): computed.")

# ── Data generators with strong medical augmentation ─────────────────────────
train_datagen = tf.keras.preprocessing.image.ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2,
    rotation_range=35,
    width_shift_range=0.15,
    height_shift_range=0.15,
    shear_range=0.12,
    zoom_range=0.25,
    horizontal_flip=True,
    vertical_flip=False,        # medical images have orientation
    brightness_range=[0.75, 1.30],
    channel_shift_range=15,     # color jitter (lighting variation)
    fill_mode='reflect',        # better than 'nearest' for skin images
)

val_datagen = tf.keras.preprocessing.image.ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2,
)

train_gen = train_datagen.flow_from_directory(
    DATA_DIR, target_size=IMG_SIZE, batch_size=BATCH_SIZE,
    class_mode='categorical', subset='training', shuffle=True,
)
val_gen = val_datagen.flow_from_directory(
    DATA_DIR, target_size=IMG_SIZE, batch_size=BATCH_SIZE,
    class_mode='categorical', subset='validation', shuffle=False,
)

# Save class index mapping (idx → class_key string)
class_map = {str(v): k for k, v in train_gen.class_indices.items()}
class_map_path = BASE / 'training' / 'skin_classes.json'
with open(class_map_path, 'w') as f:
    json.dump(class_map, f, indent=2)
print(f"\nClass mapping saved → {class_map_path}")
print(f"Detected classes: {train_gen.class_indices}")

# ── Build EfficientNetB3 model ────────────────────────────────────────────────
print(f"\n{'─'*65}")
print("Building EfficientNetB3 model (ImageNet pretrained)...")

base_model = EfficientNetB3(
    input_shape=(*IMG_SIZE, 3),
    include_top=False,
    weights='imagenet',
)
base_model.trainable = False

inputs  = keras.Input(shape=(*IMG_SIZE, 3))
x       = base_model(inputs, training=False)
x       = layers.GlobalAveragePooling2D()(x)
x       = layers.BatchNormalization()(x)
x       = layers.Dense(512, activation='relu')(x)
x       = layers.Dropout(0.40)(x)
x       = layers.Dense(256, activation='relu')(x)
x       = layers.Dropout(0.30)(x)
# Output in float32 regardless of mixed precision
outputs = layers.Dense(NUM_CLASSES, activation='softmax', dtype='float32')(x)

model = keras.Model(inputs, outputs)
total_params = model.count_params()
print(f"Model built. Parameters: {total_params:,}")

# ── Phase 1 — Train classification head only ─────────────────────────────────
print(f"\n{'─'*65}")
print("Phase 1: Training classification head (backbone frozen)...")

model.compile(
    optimizer=keras.optimizers.Adam(LEARNING_RATE_TOP),
    loss=keras.losses.CategoricalCrossentropy(label_smoothing=0.05),
    metrics=['accuracy', keras.metrics.AUC(name='auc')],
)

callbacks_top = [
    ModelCheckpoint(str(BASE / 'training' / 'skin_top_best.keras'),
                    monitor='val_accuracy', save_best_only=True, verbose=1),
    EarlyStopping(monitor='val_accuracy', patience=6,
                  restore_best_weights=True, verbose=1),
]

history_top = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=EPOCHS_TOP,
    class_weight=class_weight_dict,
    callbacks=callbacks_top,
)

phase1_best_acc = max(history_top.history.get('val_accuracy', [0]))
print(f"\nPhase 1 best val_accuracy: {phase1_best_acc*100:.2f}%")

# ── Phase 2 — Fine-tune top 40% of backbone layers ───────────────────────────
print(f"\n{'─'*65}")
print("Phase 2: Fine-tuning top 40% of EfficientNetB3 backbone...")

base_model.trainable = True
fine_tune_from = int(len(base_model.layers) * 0.60)
for layer in base_model.layers[:fine_tune_from]:
    layer.trainable = False

trainable_count = sum(1 for l in model.layers if l.trainable)
print(f"Trainable layers: {trainable_count} / {len(model.layers)}")

model.compile(
    optimizer=keras.optimizers.Adam(LEARNING_RATE_FINE),
    loss=keras.losses.CategoricalCrossentropy(label_smoothing=0.05),
    metrics=['accuracy', keras.metrics.AUC(name='auc')],
)

callbacks_fine = [
    ModelCheckpoint(str(MODEL_OUT),
                    monitor='val_accuracy', save_best_only=True, verbose=1),
    ReduceLROnPlateau(monitor='val_loss', factor=0.4, patience=4,
                      min_lr=1e-7, verbose=1),
    EarlyStopping(monitor='val_accuracy', patience=10,
                  restore_best_weights=True, verbose=1),
]

history_fine = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=EPOCHS_FINE,
    class_weight=class_weight_dict,
    callbacks=callbacks_fine,
)

# ── Final evaluation ──────────────────────────────────────────────────────────
print(f"\n{'─'*65}")
print("Final evaluation on validation set:")
loss, acc, auc = model.evaluate(val_gen, verbose=0)
print(f"  Accuracy  : {acc*100:.2f}%")
print(f"  AUC       : {auc:.4f}")
print(f"  Loss      : {loss:.4f}")
print(f"\n✓ Model saved → {MODEL_OUT}")
print(f"  Expected accuracy target: >85% (EfficientNetB3 on ISIC)")
