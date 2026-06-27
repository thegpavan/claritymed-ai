"""
train_oral.py — Fine-tunes EfficientNetB3 on oral disease datasets.
Produces: models/oral_model.keras  +  training/oral_classes.json

Free datasets:
  - Oral Cancer:    https://www.kaggle.com/datasets/zaidpy/oral-cancer-dataset
  - Dental AI:      https://www.kaggle.com/datasets/salmansajid05/oral-diseases
  - Gingivitis:     https://www.kaggle.com/datasets/saurabhshahane/oral-disease-classification
  - Dental Caries:  https://www.kaggle.com/datasets/yasserhessein/teeth-dataset
  - Roboflow:       https://roboflow.com (search "oral disease", "gingivitis", "leukoplakia")

Organize as: training/datasets/oral/<class_name>/*.jpg

Usage:
    .venv_tf\\Scripts\\python training/train_oral.py
"""

import os, sys, pathlib, warnings, json
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
warnings.filterwarnings('ignore')

from pathlib import Path
import numpy as np

BASE      = Path(__file__).parent.parent
DATA_DIR  = BASE / 'training' / 'datasets' / 'oral'
MODEL_OUT = BASE / 'models' / 'oral_model.keras'
MODEL_OUT.parent.mkdir(exist_ok=True)

# Classes auto-discovered at runtime from dataset folders
# (Populated after DATA_DIR check below)
NUM_CLASSES        = None   # set dynamically
IMG_SIZE           = (224, 224)
BATCH_SIZE         = 32
EPOCHS_TOP         = 15
EPOCHS_FINE        = 30
LEARNING_RATE_TOP  = 1e-3
LEARNING_RATE_FINE = 5e-5

print("=" * 65)
print("ClarityMed AI — Oral CNN Training (EfficientNetB3)")
print("=" * 65)

if not DATA_DIR.exists() or not any(DATA_DIR.iterdir()):
    print(f"\n!  Dataset not found at: {DATA_DIR}")
    print("   Organize images as: training/datasets/oral/<class_name>/*.jpg")
    print(f"\n   Free sources:")
    print("   kaggle.com/datasets/salmansajid05/oral-diseases")
    print("   kaggle.com/datasets/zaidpy/oral-cancer-dataset")
    print("   roboflow.com (search: oral disease, gingivitis)\n")
    sys.exit(1)

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, mixed_precision
from tensorflow.keras.applications import EfficientNetB3
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau

gpus = tf.config.list_physical_devices('GPU')
if gpus:
    mixed_precision.set_global_policy('mixed_float16')
    print(f"Mixed precision enabled on {len(gpus)} GPU(s).")

print(f"TensorFlow {tf.__version__}")
print(f"GPU: {[g.name for g in gpus] if gpus else 'CPU only'}")

# -- Class distribution & weights ---------------------------------------------
class_counts = {}
for cls in sorted(DATA_DIR.iterdir()):
    if cls.is_dir():
        imgs = len(list(cls.glob('*.[jJpPwW][pPnNgGeE][gGbBpP]*')))
        if imgs > 0:
            class_counts[cls.name] = imgs

if not class_counts:
    print("No class folders with images found in", DATA_DIR)
    sys.exit(1)

CLASSES     = sorted(class_counts.keys())
NUM_CLASSES = len(CLASSES)

print(f"\nClass distribution ({NUM_CLASSES} classes):")
for cls, cnt in class_counts.items():
    print(f"  {cls:<28} {cnt:>5} images")

total = sum(class_counts.values())
class_weight_dict = {
    i: total / (NUM_CLASSES * max(cnt, 1))
    for i, (cls, cnt) in enumerate(class_counts.items())
}

# -- Data generators -----------------------------------------------------------
# Oral images: both flips OK (mouth can be photographed from various angles)
train_datagen = tf.keras.preprocessing.image.ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2,
    rotation_range=30,
    width_shift_range=0.15,
    height_shift_range=0.15,
    zoom_range=0.22,
    horizontal_flip=True,
    vertical_flip=False,
    brightness_range=[0.75, 1.30],
    channel_shift_range=12,
    fill_mode='reflect',
)
val_datagen = tf.keras.preprocessing.image.ImageDataGenerator(
    rescale=1./255, validation_split=0.2,
)

train_gen = train_datagen.flow_from_directory(
    DATA_DIR, target_size=IMG_SIZE, batch_size=BATCH_SIZE,
    class_mode='categorical', subset='training', shuffle=True,
)
val_gen = val_datagen.flow_from_directory(
    DATA_DIR, target_size=IMG_SIZE, batch_size=BATCH_SIZE,
    class_mode='categorical', subset='validation', shuffle=False,
)

class_map = {str(v): k for k, v in train_gen.class_indices.items()}
class_map_path = BASE / 'training' / 'oral_classes.json'
with open(class_map_path, 'w') as f:
    json.dump(class_map, f, indent=2)
print(f"\nClass mapping saved -> {class_map_path}")

# -- Model --------------------------------------------------------------------
base_model = EfficientNetB3(input_shape=(*IMG_SIZE, 3), include_top=False, weights='imagenet')
base_model.trainable = False

inputs  = keras.Input(shape=(*IMG_SIZE, 3))
x       = base_model(inputs, training=False)
x       = layers.GlobalAveragePooling2D()(x)
x       = layers.BatchNormalization()(x)
x       = layers.Dense(512, activation='relu')(x)
x       = layers.Dropout(0.40)(x)
x       = layers.Dense(256, activation='relu')(x)
x       = layers.Dropout(0.30)(x)
outputs = layers.Dense(NUM_CLASSES, activation='softmax', dtype='float32')(x)
model   = keras.Model(inputs, outputs)
print(f"Model: EfficientNetB3 | Params: {model.count_params():,}")

# -- Phase 1 ------------------------------------------------------------------
print(f"\n{'-'*65}\nPhase 1: Training head (backbone frozen)...")
model.compile(
    optimizer=keras.optimizers.Adam(LEARNING_RATE_TOP),
    loss=keras.losses.CategoricalCrossentropy(label_smoothing=0.05),
    metrics=['accuracy', keras.metrics.AUC(name='auc')],
)
model.fit(
    train_gen, validation_data=val_gen, epochs=EPOCHS_TOP,
    class_weight=class_weight_dict,
    callbacks=[
        ModelCheckpoint(str(BASE / 'training' / 'oral_top_best.keras'),
                        monitor='val_accuracy', save_best_only=True, verbose=1),
        EarlyStopping(monitor='val_accuracy', patience=6,
                      restore_best_weights=True, verbose=1),
    ],
)

# -- Phase 2: Fine-tune top 40% -----------------------------------------------
print(f"\n{'-'*65}\nPhase 2: Fine-tuning top 40% of backbone...")
base_model.trainable = True
fine_from = int(len(base_model.layers) * 0.60)
for layer in base_model.layers[:fine_from]:
    layer.trainable = False

model.compile(
    optimizer=keras.optimizers.Adam(LEARNING_RATE_FINE),
    loss=keras.losses.CategoricalCrossentropy(label_smoothing=0.05),
    metrics=['accuracy', keras.metrics.AUC(name='auc')],
)
model.fit(
    train_gen, validation_data=val_gen, epochs=EPOCHS_FINE,
    class_weight=class_weight_dict,
    callbacks=[
        ModelCheckpoint(str(MODEL_OUT), monitor='val_accuracy',
                        save_best_only=True, verbose=1),
        ReduceLROnPlateau(monitor='val_loss', factor=0.4, patience=4,
                          min_lr=1e-7, verbose=1),
        EarlyStopping(monitor='val_accuracy', patience=10,
                      restore_best_weights=True, verbose=1),
    ],
)

# -- Evaluate ------------------------------------------------------------------
loss, acc, auc = model.evaluate(val_gen, verbose=0)
print(f"\n{'-'*65}")
print(f"Final Accuracy : {acc*100:.2f}%")
print(f"Final AUC      : {auc:.4f}")
print(f"\n✓ Model saved -> {MODEL_OUT}")
