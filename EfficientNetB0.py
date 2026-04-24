# ============================================================
# 🚀 EfficientNet + tf.data + Clean + Ignore Error + TensorBoard
# ============================================================

import os, gc
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import cv2

# ============================================================
# ⚙️ CONFIG
# ============================================================
DATA_ROOT = "/mnt/c/imagemango/CrossValidation_Result"
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 5
MIN_WIDTH, MIN_HEIGHT = 120, 120

# ============================================================
# 🚀 GPU + Mixed Precision
# ============================================================
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    for g in gpus:
        tf.config.experimental.set_memory_growth(g, True)

from tensorflow.keras import mixed_precision
mixed_precision.set_global_policy('mixed_float16')

# ============================================================
# 📁 OUTPUT
# ============================================================
OUTPUT_DIR = "/mnt/c/Users/Nano/Desktop/MangoDB_FINAL"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ============================================================
# 🧠 CLEAN DATA (โหดจริง ใช้ OpenCV)
# ============================================================
def clean_fold(path):
    bad = []
    for root, _, files in os.walk(path):
        for f in files:
            p = os.path.join(root, f)
            try:
                img = cv2.imread(p)
                if img is None:
                    bad.append(p)
                    continue

                h, w = img.shape[:2]
                if w < MIN_WIDTH or h < MIN_HEIGHT:
                    bad.append(p)
            except:
                bad.append(p)

    if bad:
        print(f"⚠️ พบ {len(bad)} ไฟล์เสีย/เล็ก")
        for x in bad[:5]:
            print(" -", x)

        if input("👉 ลบไหม? y/n: ") == 'y':
            for p in bad:
                try: os.remove(p)
                except: pass
            print("🧹 ลบเรียบร้อย")

# ============================================================
# 🧠 MODEL
# ============================================================
def build_model(num_classes):
    base = tf.keras.applications.EfficientNetB0(
        include_top=False,
        weights='imagenet',
        input_shape=(224,224,3)
    )

    for layer in base.layers[:-20]:
        layer.trainable = False

    x = tf.keras.layers.GlobalAveragePooling2D()(base.output)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Dense(256, activation='relu')(x)
    x = tf.keras.layers.Dropout(0.5)(x)
    out = tf.keras.layers.Dense(num_classes, activation='softmax', dtype='float32')(x)

    model = tf.keras.Model(base.input, out)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-4),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    return model

# ============================================================
# 🔁 TRAIN LOOP
# ============================================================
results = []

for fold in range(1,6):
    print(f"\n🚀 FOLD {fold}")

    fold_path = os.path.join(DATA_ROOT, f"fold_{fold}")
    train_dir = os.path.join(fold_path, "train")
    test_dir  = os.path.join(fold_path, "test")

    if not os.path.exists(train_dir):
        print("❌ ไม่มีข้อมูล")
        continue

    # 🧠 CLEAN DATA
    clean_fold(fold_path)

    # ========================================================
    # ⚡ tf.data
    # ========================================================
    train_ds = tf.keras.utils.image_dataset_from_directory(
        train_dir,
        validation_split=0.2,
        subset="training",
        seed=123,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE
    )

    val_ds = tf.keras.utils.image_dataset_from_directory(
        train_dir,
        validation_split=0.2,
        subset="validation",
        seed=123,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE
    )

    test_ds = tf.keras.utils.image_dataset_from_directory(
        test_dir,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    class_names = train_ds.class_names
    num_classes = len(class_names)

    AUTOTUNE = tf.data.AUTOTUNE

    # 🔥 กันรูปเสีย runtime
    train_ds = train_ds.apply(tf.data.experimental.ignore_errors()).prefetch(AUTOTUNE)
    val_ds   = val_ds.apply(tf.data.experimental.ignore_errors()).prefetch(AUTOTUNE)
    test_ds  = test_ds.apply(tf.data.experimental.ignore_errors()).prefetch(AUTOTUNE)

    # ========================================================
    # 🧠 MODEL
    # ========================================================
    model = build_model(num_classes)

    # ========================================================
    # 📊 CALLBACK
    # ========================================================
    callbacks = [
        tf.keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True),
        tf.keras.callbacks.TensorBoard(log_dir=f"{OUTPUT_DIR}/logs/fold_{fold}")
    ]

    # ========================================================
    # 🚀 TRAIN
    # ========================================================
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        callbacks=callbacks,
        verbose=1
    )

    # ========================================================
    # 📊 EVAL
    # ========================================================
    y_true = np.concatenate([y for x, y in test_ds], axis=0)
    y_pred = np.argmax(model.predict(test_ds), axis=1)

    acc = np.mean(y_true == y_pred)
    results.append(acc)

    print(f"✅ Fold {fold}: {acc:.4f}")

    # Confusion Matrix
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8,6))
    sns.heatmap(cm, annot=True, fmt='d')
    plt.savefig(f"{OUTPUT_DIR}/cm_fold{fold}.png")
    plt.close()

    # Report
    report = classification_report(y_true, y_pred, target_names=class_names)
    with open(f"{OUTPUT_DIR}/report_fold{fold}.txt","w") as f:
        f.write(report)

    del model
    gc.collect()

# ============================================================
# 📊 FINAL
# ============================================================
print("\n🔥 FINAL RESULT")
print("Mean Accuracy:", np.mean(results))